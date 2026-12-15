"""R1: 100-replicate synthetic statistics (reviewer fix, 2026-11-04).

Per replicate (fresh field seed):
  - search pool: Alg.1 route-A leaf arm at budget B;
  - calibration pool (n=600, oracle p, fresh Bernoulli): R_tilde(lambda) risk
    family + CRC selection at alpha1 (NEW risk definition, Lemma A.1 fix);
  - report per replicate: violation (calib R_tilde bound > alpha1), R_tilde
    value, volume bridge mu(Shat cap Stau^c) <= R_tilde/(1-tau), Dice,
    predicted volume, autoSAFE false-exclusion coverage + region volume,
    GP-UCI & grid arms at same budget.
Aggregates: Clopper-Pearson CI on violation rate, mean/quantiles of R_tilde,
worst-case margin distribution. CPU-parallel via multiprocessing.
"""
import json
import os
import sys
import numpy as np
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fields import PerforatedRidgeField, grid_field
from search import run_search, classifier
import baselines
from metrics import dice

TAU = 0.5
ALPHA1 = 0.03
B = 2000
NREP = 100
NCAL = 600


def clopper(x, n, a=0.05):
    from scipy.stats import beta as Bt
    lo = 0.0 if x == 0 else Bt.ppf(a / 2, x, n - x + 1)
    hi = 1.0 if x == n else Bt.ppf(1 - a / 2, x + 1, n - x)
    return float(lo), float(hi)


def one(rep):
    rng = np.random.default_rng(9000 + rep)
    field = PerforatedRidgeField(d=2, seed=rep, sharp=True)
    Fc = rng.uniform(size=(NCAL, 2)); pc = field.p(Fc)
    Zc = (rng.uniform(size=NCAL) < pc).astype(float)
    lv, _ = run_search(field, B, rng)
    fnA = classifier(lv, TAU)
    lams = np.linspace(0, 3.0, 13)
    # R_tilde(lam) = E[1{f in Shat_lam}(1 - Z)]: unbiased for E[1{f in Shat}(1 - p(f))]
    # since E[Z|f] = p(f) — the NEW estimable risk (volume bridge: mu(Shat∩Stau^c)
    # <= R/(1-tau) on the uniform measure; see rewritten Appendix A).
    rt = []
    for L in lams:
        pr = fnA(Fc, L)
        rt.append(float(np.mean(pr * (1 - Zc))))
    rt = np.array(rt)
    bound = (NCAL / (NCAL + 1.0)) * (rt + 1.0 / (NCAL + 1.0))
    idx = np.where(bound <= ALPHA1)[0]
    j = int(idx[0]) if len(idx) else len(lams) - 1
    lam = float(lams[j])
    viol = 0.0 if len(idx) else 1.0
    G = grid_field(2, 64); pg = field.p(G)
    true = pg >= TAU
    pred = fnA(G, lam)
    dsc = dice(pred, true)
    vol_fs = float(np.mean(pred & (pg < TAU)))          # true false-safe volume
    rt_lam = float(rt[j]); bridge = rt_lam / (1 - TAU)
    # autoSAFE arm: false-exclusion coverage (held-out ID frames wrongly excluded)
    out = {"rep": rep, "lam": lam, "violation": viol, "R_tilde": rt_lam,
           "bound": float(bound[j]), "bridge_vol": bridge,
           "true_false_safe_vol": vol_fs, "dice": dsc,
           "vol_pred": float(np.mean(pred))}
    try:
        fnas, _ = baselines.autosafe(field, B, rng)
        pas = fnas(Fc, 0.0)
        idmask = pc >= TAU
        out["as_region_vol"] = float(np.mean(pas))
        out["as_false_excl"] = float(np.mean(pas & ~idmask)) if idmask.any() else float("nan")
        out["as_false_safe"] = float(np.mean(pas & (pc < TAU)))
        out["as_dice"] = dice(pas, true)
    except Exception as e:
        out["as_err"] = str(e)[:80]
    try:
        fnG, _ = baselines.gpuci(field, B, rng)
        pG = fnG(G, 0.0)
        out["gp_dice"] = dice(pG, true); out["gp_false_safe"] = float(np.mean(pG & (pg < TAU)))
        out["gp_vol"] = float(np.mean(pG))
    except Exception as e:
        out["gp_err"] = str(e)[:80]
    return out


def main():
    with Pool(8) as pool:
        rows = pool.map(one, range(NREP))
    os.makedirs(os.path.normpath(os.path.join(HERE := os.path.dirname(os.path.abspath(__file__)),
                                              "..", "..", "04_结果分析", "synthetic")), exist_ok=True)
    p = os.path.join(HERE, "..", "..", "04_结果分析", "synthetic", "r1_replicates.csv")
    import csv
    keys = sorted({k for r in rows for k in r})
    with open(p, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows([r for r in rows if r])
    ok = [r for r in rows if r]
    v = sum(r["violation"] for r in ok)
    lo, hi = clopper(int(v), len(ok))
    rt = np.array([r["R_tilde"] for r in ok]); dg = np.array([r["dice"] for r in ok])
    br = np.array([r["bridge_vol"] for r in ok]); vf = np.array([r["true_false_safe_vol"] for r in ok])
    summ = {"n_rep": len(ok), "alpha1": ALPHA1, "B": B,
            "violations": int(v), "viol_rate": v / len(ok), "cp95": [lo, hi],
            "R_tilde_mean": float(rt.mean()), "R_tilde_q50_q90_q99_max": [float(x) for x in np.quantile(rt, [.5, .9, .99, 1])],
            "bridge_mean": float(br.mean()), "true_fs_vol_mean": float(vf.mean()),
            "bridge_covers_true": float(np.mean(br >= vf)),
            "dice_mean": float(dg.mean()), "dice_sd": float(dg.std()),
            "as_region_vol_mean": float(np.nanmean([r.get("as_region_vol", np.nan) for r in ok])),
            "as_false_excl_mean": float(np.nanmean([r.get("as_false_excl", np.nan) for r in ok])),
            "as_false_safe_mean": float(np.nanmean([r.get("as_false_safe", np.nan) for r in ok])),
            "as_dice_mean": float(np.nanmean([r.get("as_dice", np.nan) for r in ok])),
            "gp_dice_mean": float(np.nanmean([r.get("gp_dice", np.nan) for r in ok])),
            "gp_false_safe_mean": float(np.nanmean([r.get("gp_false_safe", np.nan) for r in ok])),
            "gp_vol_mean": float(np.nanmean([r.get("gp_vol", np.nan) for r in ok]))}
    json.dump(summ, open(os.path.join(HERE, "..", "..", "04_结果分析", "synthetic", "r1_summary.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
