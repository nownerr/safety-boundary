"""R3 (reviewer experimental gaps, 2026-11-09): closes three named holes that
three reviewers flagged independently.

(1) GP-UCI at d=3  — run_synth.py:39 skips GP at d=3 ("smoke" leftover); 智p/DS/KI
    call a missing closest-algorithmic-baseline at the main dimension unacceptable.
(2) Calibrated GP-UCI — KI: GP-UCI wins Dice but has no guarantee; give it the SAME
    CRC erosion family (mu >= tau + lam*sd) and SAME calibrator so "guarantee vs
    quality" separation is tested head-to-head, not asserted.
(3) Neutral (non-adversarial) field autoSAFE — DS/智p/qw: the 30/30 & 100/100
    autoSAFE violations run on perforation-designed fields ("为 baseline 挖坑").
    Re-run on n_perf=0 (plain ridge, no planted unsafe pocket) to show whether the
    conclusion is setup-driven or method-driven.

Same harness as run_synth (identical fields/seeds/budgets/K), so numbers are
comparable to the §6.1 batch. CPU, multiprocessing.
"""
import csv, json, os, sys, time
import numpy as np
from multiprocessing import Pool
from scipy.stats import beta as Bt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fields import PerforatedRidgeField, grid_field
from search import run_search, classifier, crc_calibrate
from baselines import uniform_grid, random_search, autosafe
from metrics import dice, hausdorff_from_grid

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.normpath(os.path.join(HERE, "..", "..", "04_结果分析", "synthetic"))
os.makedirs(OUT, exist_ok=True)
ALPHA1 = 0.03
K = 600
LAM = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)


def gpuci_sd(field, B, rng, n_acq_max=150, m_each=4):
    """GP-UCI search whose classifier exposes an sd-based erosion family so CRC can
    calibrate it exactly like Ours-B (mu >= tau + lam*sd). Same acquisition as
    baselines.gpuci (2*sd - |mu-tau|)."""
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, WhiteKernel
    d = field.d
    n_init = int(min(400, max(24, (B // 2) ** 1.0)))
    X = rng.uniform(size=(n_init, d))
    y = rng.binomial(1, field.p(X)).astype(float)
    spent = n_init
    n_acq = int(min(n_acq_max, max(0, (B - spent) // m_each)))
    kern = RBF(length_scale=0.3, length_scale_bounds=(1e-2, 3.0)) + WhiteKernel(1e-2, noise_level_bounds=(1e-6, 1.0))
    gp = GaussianProcessRegressor(kern, normalize_y=True)
    gp.fit(X, y)
    for _ in range(n_acq):
        pool = rng.uniform(size=(1200, d))
        mu, sd = gp.predict(pool, return_std=True)
        acq = 2.0 * sd - np.abs(mu - field.tau)
        f = pool[int(np.argmax(acq))]
        X = np.vstack([X, f]); y = np.append(y, rng.binomial(m_each, field.p(f[None]))[0] / m_each)
        spent += m_each
        if len(X) > 500:
            X, y = X[-500:], y[-500:]
        gp.fit(X, y)

    def fn(G, lam=0.0):
        mu, sd = gp.predict(G, return_std=True)
        mu = np.clip(mu, 0.0, 1.0)
        return mu >= field.tau + lam * np.maximum(sd, 1e-4)
    return fn


def crc_on(field, fn, G, pk, alpha1, K):
    """Route-B CRC selection over an sd-erosion family using oracle p on a fresh
    calibration pool (same calibrator as Ours-B). Returns (lam, certified)."""
    Fk = np.random.default_rng(K * 7 + 1).uniform(size=(K, field.d))
    pkk = field.p(Fk)
    chosen, cert = LAM[-1], False
    for lam in LAM:
        pred = fn(Fk, lam)
        risk = float(np.mean(pred & (pkk < field.tau)))
        bound = (K / (K + 1.0)) * (risk + 1.0 / (K + 1.0))
        if bound <= alpha1:
            chosen, cert = lam, True
            break
    return chosen, cert


def evaluate(name, field, fn, lam, G, pk):
    pred = fn(G, lam)
    true = pk >= field.tau
    return dict(method=name, lam=float(lam), dice=float(dice(pred, true)),
                haus=float(hausdorff_from_grid(pred, true, G)),
                vol_pred=float(np.mean(pred)))


def one(args):
    d, seed, B, kind = args
    rng = np.random.default_rng(100 * d + seed)
    if kind == "neutral":                      # no planted perforation
        field = PerforatedRidgeField(d=d, seed=seed, sharp=True, n_perf=0)
    else:                                       # headline sharp field (as §6.1)
        field = PerforatedRidgeField(d=d, seed=seed, sharp=True)
    nres = 64 if d == 2 else 40
    G = grid_field(d, nres); pk = field.p(G)
    rows = []
    # (1) GP-UCI at ALL d incl d=3, with sd-erosion family
    try:
        fnG = gpuci_sd(field, B, np.random.default_rng(100 * d + seed))
        rows.append(evaluate("GP-UCI", field, fnG, 0.0, G, pk))
        # (2) calibrated GP-UCI: same CRC over its own erosion family
        lamG, certG = crc_on(field, fnG, G, pk, ALPHA1, K)
        rG = evaluate("GP-UCI+CRC", field, fnG, lamG, G, pk)
        rG.update(certified=certG)
        pred = fnG(G, lamG); true = pk >= field.tau
        rG["false_safe"] = float(np.mean(pred & (pk < field.tau)))
        rows.append(rG)
    except Exception as e:
        rows.append(dict(method="GP-UCI", error=str(e)[:120]))
    # Ours route-B for head-to-head at identical budget/calibrator
    try:
        lv, _ = run_search(field, B, rng)
        fnA = classifier(lv, field.tau)
        lam, _ = crc_calibrate(field, lv, ALPHA1, rng, K=K)
        rB = evaluate("Ours-B(CRC)", field, fnA, lam, G, pk)
        pred = fnA(G, lam); true = pk >= field.tau
        rB["false_safe"] = float(np.mean(pred & (pk < field.tau)))
        rB["lam"] = float(lam)
        rows.append(rB)
    except Exception as e:
        rows.append(dict(method="Ours-B(CRC)", error=str(e)[:120]))
    # (3) autoSAFE on this field (neutral vs sharp distinguished by kind)
    try:
        fnAS, _ = autosafe(field, B, np.random.default_rng(seed))
        pred = fnAS(G, 0.0); true = pk >= field.tau
        rows.append(dict(method="autoSAFE", dice=float(dice(pred, true)),
                         haus=float(hausdorff_from_grid(pred, true, G)),
                         false_safe=float(np.mean(pred & (pk < field.tau))),
                         vol_pred=float(np.mean(pred))))
    except Exception as e:
        rows.append(dict(method="autoSAFE", error=str(e)[:120]))
    for r in rows:
        r.update(d=d, seed=seed, B=B, kind=kind)
    return rows


def clopper(x, n, a=0.05):
    lo = 0.0 if x == 0 else Bt.ppf(a / 2, x, n - x + 1)
    hi = 1.0 if x == n else Bt.ppf(1 - a / 2, x + 1, n - x)
    return float(lo), float(hi)


def main():
    jobs = []
    for d in (2, 3):                            # headline sharp fields, both dims
        for seed in range(5):
            jobs.append((d, seed, 2000, "sharp"))
    for seed in range(5):                       # neutral (non-adversarial) fields, d=2
        jobs.append((2, seed, 2000, "neutral"))
    t0 = time.time()
    with Pool(8) as pool:
        res = pool.map(one, jobs)
    rows = [r for chunk in res for r in chunk]
    with open(os.path.join(OUT, "r3_rows.csv"), "w", newline="", encoding="utf-8") as fh:
        keys = sorted({k for r in rows for k in r})
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)

    def agg(filt, key):
        v = [r[key] for r in rows if filt(r) and key in r]
        return (round(float(np.mean(v)), 4), round(float(np.std(v)), 4), len(v)) if v else None

    summ = {"alpha1": ALPHA1, "K": K, "budget": 2000, "elapsed_s": round(time.time() - t0, 1), "n_rows": len(rows)}
    for d in (2, 3):
        summ[f"d{d}_sharp"] = {
            "GP-UCI_dice": agg(lambda r, d=d: r.get("kind") == "sharp" and r["d"] == d and r["method"] == "GP-UCI", "dice"),
            "OursB_dice": agg(lambda r, d=d: r.get("kind") == "sharp" and r["d"] == d and r["method"] == "Ours-B(CRC)", "dice"),
            "GPUCI+CRC_dice": agg(lambda r, d=d: r.get("kind") == "sharp" and r["d"] == d and r["method"] == "GP-UCI+CRC", "dice"),
            "GPUCI+CRC_false_safe": agg(lambda r, d=d: r.get("kind") == "sharp" and r["d"] == d and r["method"] == "GP-UCI+CRC", "false_safe"),
            "OursB_false_safe": agg(lambda r, d=d: r.get("kind") == "sharp" and r["d"] == d and r["method"] == "Ours-B(CRC)", "false_safe"),
        }
    # calibrated GP-UCI compliance (false_safe <= alpha1) vs Ours-B, per dim
    for d in (2, 3):
        for nm in ("GP-UCI+CRC", "Ours-B(CRC)"):
            sub = [r for r in rows if r.get("kind") == "sharp" and r["d"] == d and r["method"] == nm and "false_safe" in r]
            viol = sum(1 for r in sub if r["false_safe"] > ALPHA1)
            summ.setdefault(f"d{d}_compliance", {})[nm] = {
                "n": len(sub), "viol": viol, "viol_rate": round(viol / len(sub), 3) if sub else None,
                "cp95": list(map(lambda x: round(x, 3), clopper(viol, len(sub)))) if sub else None}
    # neutral-field autoSAFE: does the violation survive when no perforation is planted?
    sub = [r for r in rows if r.get("kind") == "neutral" and r["method"] == "autoSAFE" and "false_safe" in r]
    viol = sum(1 for r in sub if r["false_safe"] > ALPHA1)
    summ["neutral_autoSAFE"] = {
        "n": len(sub), "viol_gt_alpha1": viol, "viol_rate": round(viol / len(sub), 3) if sub else None,
        "false_safe_mean": round(float(np.mean([r["false_safe"] for r in sub])), 4) if sub else None,
        "vol_pred_mean": round(float(np.mean([r["vol_pred"] for r in sub])), 4) if sub else None,
        "cp95": list(map(lambda x: round(x, 3), clopper(viol, len(sub)))) if sub else None,
        "note": "n_perf=0 plain ridge field; tests whether autoSAFE failure is setup-driven or intrinsic"}
    sub2 = [r for r in rows if r.get("kind") == "sharp" and r["method"] == "autoSAFE" and "false_safe" in r]
    summ["sharp_autoSAFE_recheck"] = {
        "n": len(sub2), "viol_gt_alpha1": sum(1 for r in sub2 if r["false_safe"] > ALPHA1),
        "false_safe_mean": round(float(np.mean([r["false_safe"] for r in sub2])), 4) if sub2 else None}
    json.dump(summ, open(os.path.join(OUT, "r3_summary.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
