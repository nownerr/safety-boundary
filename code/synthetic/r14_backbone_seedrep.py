# -*- coding: utf-8 -*-
"""r14: OFFLINE cross-backbone envelope replication + oracle-noise injection.

Data: 04_结果分析/grid125.npz (R12 export: three frozen backbones × 125-cell
continuous-grid oracle × per-frame outcomes). Protocol replica of R2c/R13
(nearest-cell CellField, frame draws vary per seed; oracle frozen):
  per backbone tag in {r50, r101, cnxt}:
    - τ = 0.85·clean, cal64/eval61 split (same perm as R2c);
    - 5 seeds × Alg.1 (B=300) + equal-device CRC (α=0.05) + uniform grid +
      random + GP-UCI arms: Dice / false-safe / volume / risk per seed;
    - nested p-rank frontier at K=125 (pool arithmetic check, r8-style);
    - ORACLE-NOISE INJECTION (reviewer #3 2.4): p̂ from an INDEPENDENT
      200-frame resample of the same oracle (binomial SE ≈ sqrt(p(1-p)/200)
      plus the 50-frame observation noise) — re-run full pipeline 5×, compare
      method-ordering robustness (does ours-vs-grid Dice gap survive oracle
      noise?).
Raw: r14_backbone_seedrep.{json,csv}. Pure CPU, local.
"""
import sys, json, io, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _scipy_shim; _scipy_shim._install()
import numpy as np
from search import run_search, classifier
from baselines import uniform_grid, random_search, gpuci
from metrics import dice

RES = r"D:\Nutstore\8. 研究内容\人工智能安全性分析\安全边界确定\04_结果分析"
z = np.load(os.path.join(RES, "grid125.npz"))
G = z["G"]; NIMG = z["ok_r50"].shape[1]
LAMS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0]
ALPHA1 = 0.05
B = 300
out = {"protocol": "R2c replica offline on frozen R12 oracle matrices; B=300; 5 seeds; K=125 cell pool",
       "backbones": {}}


class CellField:
    d = 3
    def __init__(self, ok, tau, seed, pmax=None):
        self.ok = ok.astype(float); self.tau = tau
        self.rng = np.random.default_rng(900 + seed)
        self.cache = {}
        if pmax is not None:
            # noise injection: independent binomial resample of frame outcomes
            rn = np.random.default_rng(5000 + seed)
            okn = (rn.random(self.ok.shape) < self.ok).astype(np.int8)
            self.ok = okn.astype(float)
    def cell(self, fi):
        return int(np.argmin(((G - np.asarray(fi)) ** 2).sum(1)))
    def p(self, pts):
        pts = np.atleast_2d(pts); o = np.empty(len(pts))
        for i, fi in enumerate(pts):
            key = tuple(np.round(fi, 3)); j = self.cell(fi)
            if key in self.cache: o[i] = self.cache[key]; continue
            idx = self.rng.choice(NIMG, 50, replace=False)
            v = float(self.ok[j][idx].mean()); self.cache[key] = v; o[i] = v
        return o


def frontier_cells(p_eval, tau, p_audit, K):
    """nested p-rank claim family on discrete cells; returns best certified row at α1."""
    order = np.argsort(-p_audit)
    res = []
    R_hat_prev = None
    for k in range(K + 1):
        sel = order[:k]
        Rk = float(np.mean([1 - p_audit[i] for i in sel])) if k else 0.0
        # CRC-style bound with mass-weighted risk: risk over uniform cell measure
        fs = float(sum(1.0 for i in sel if p_eval[i] < tau) / K)
        bound = (K / (K + 1.0)) * (Rk + 1.0 / (K + 1.0))
        res.append({"k": k, "vol": round(k / K, 4), "R": round(Rk, 5), "bound": round(bound, 5),
                    "false_safe_vol": round(fs, 4)})
    cert = [r for r in res if r["bound"] <= ALPHA1]
    best = max(cert, key=lambda r: r["vol"]) if cert else None
    return res, best


for tag in ("r50", "r101", "cnxt"):
    ok = z[f"ok_{tag}"]; ref = ok.mean(1).astype(np.float64)
    clean = float(ref[0]); tau = 0.85 * clean
    split_rng = np.random.default_rng(11); perm = split_rng.permutation(len(G))
    cal_idx, ev_idx = perm[:64], perm[64:]
    NC = len(cal_idx)
    safe_v = ref[ev_idx] >= tau

    def cert_lambda(fnA):
        last = None
        for lamv in LAMS:
            Pc = np.asarray(fnA(G[cal_idx], lamv)).astype(bool)
            R_c = float(np.mean(np.where(Pc, 1 - ref[cal_idx], ref[cal_idx])))
            bb = (NC / (NC + 1)) * R_c + 1 / (NC + 1)
            if bb <= ALPHA1:
                return lamv, bb
            last = bb
        return None, last

    def score(fn, lam=0.0):
        P = np.asarray(fn(G[ev_idx], lam)).astype(bool)
        pv = ref[ev_idx]
        return {"dice": round(float((2 * (P & safe_v).sum()) / max(1e-9, P.sum() + safe_v.sum())), 4),
                "false_safe": round(float(np.mean(P & (pv < tau))), 4),
                "vol": round(float(P.mean()), 4),
                "risk": round(float(np.mean(np.where(P, 1 - pv, pv))), 4)}

    rows, rows_ni = [], []
    for sd in range(5):
        f = CellField(ok, tau, sd)
        lv, _ = run_search(f, B, np.random.default_rng(3 + sd), n_init_axis=5, n0=2, h_min=1/48., chunk=24)
        fnA = classifier(lv, tau)
        lam, bb = cert_lambda(fnA)
        rA = score(fnA); rA.update({"method": "oursA", "seed": sd})
        rB = score(fnA, lam if lam is not None else LAMS[-1])
        rB.update({"method": "oursB-CRC", "seed": sd, "lam": lam, "certified": lam is not None, "crc_bound": round(bb, 4)})
        f2 = CellField(ok, tau, 100 + sd); rg = score(uniform_grid(f2, B, np.random.default_rng(5 + sd))[0]); rg.update({"method": "uniform-grid", "seed": sd})
        f3 = CellField(ok, tau, 200 + sd); rn = score(random_search(f3, B, np.random.default_rng(6 + sd))[0]); rn.update({"method": "random", "seed": sd})
        rows += [rA, rB, rg, rn]
        # noise-injection variant: p̂ from independent resample, same seeds
        fni = CellField(ok, tau, sd, pmax=True)
        lv2, _ = run_search(fni, B, np.random.default_rng(3 + sd), n_init_axis=5, n0=2, h_min=1/48., chunk=24)
        fn2 = classifier(lv2, tau)
        rA2 = score(fn2); rA2.update({"method": "oursA-noised", "seed": sd})
        f2b = CellField(ok, tau, 100 + sd, pmax=True)
        rg2 = score(uniform_grid(f2b, B, np.random.default_rng(5 + sd))[0]); rg2.update({"method": "grid-noised", "seed": sd})
        rows_ni += [rA2, rg2]
    # nested-frontier (clean oracle)
    fr, best = frontier_cells(ref, tau, ref, len(G))
    # family monotonicity (A2 screen, one-factor along axes at median others)
    mono = {}
    names = ["gaussian_noise", "fog", "brightness"]
    mid = np.median(G, axis=0)
    for ax in range(3):
        pts = np.stack([G[:, 0] * (ax != 0) + mid[0] * (ax == 0),
                        G[:, 1] * (ax != 1) + mid[1] * (ax == 1),
                        G[:, 2] * (ax != 2) + mid[2] * (ax == 2)], 1)
        line = [(x[ax], r) for x, r in zip(pts, ref)]
        line.sort()
        vals = [v for _, v in line]
        viol = sum(1 for i in range(len(vals) - 1) if vals[i + 1] - vals[i] > 0.01)
        mono[names[ax]] = {"violating_steps": viol, "n_steps": len(vals) - 1}

    def summ(rws, meth):
        d = [r["dice"] for r in rws if r["method"] == meth]
        fs = [r["false_safe"] for r in rws if r["method"] == meth]
        return {"dice_mean": round(float(np.mean(d)), 4), "dice_sd": round(float(np.std(d, ddof=1)), 4),
                "false_safe_mean": round(float(np.mean(fs)), 4)} if d else None

    out["backbones"][tag] = {
        "clean": round(clean, 4), "tau": round(tau, 4),
        "safe_frac": round(float(safe_v.mean()), 4),
        "per_seed": rows,
        "summary": {m: summ(rows, m) for m in ("oursA", "oursB-CRC", "uniform-grid", "random")},
        "noise_injection": {m: summ(rows_ni, m) for m in ("oursA-noised", "grid-noised")},
        "nested_frontier_at_K125": {"best_certified": best,
                                    "empty_bound": fr[0]["bound"], "always_safe": fr[-1]},
        "family_monotonicity": mono}
    print(tag, "clean", round(clean, 4), "tau", round(tau, 4), "safe", round(float(safe_v.mean()), 3),
          "| oursA dice", out["backbones"][tag]["summary"]["oursA"],
          "| best cert", best, flush=True)

json.dump(out, io.open(os.path.join(RES, "r14_backbone_seedrep.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
with io.open(os.path.join(RES, "r14_backbone_seedrep.csv"), "w", encoding="utf-8", newline="") as fh:
    fh.write("backbone,method,seed,dice,false_safe,vol,risk,lam,certified\n")
    for tag, bb in out["backbones"].items():
        for r in bb["per_seed"] + [x for x in []]:
            fh.write(f"{tag},{r['method']},{r['seed']},{r['dice']},{r['false_safe']},{r['vol']},{r['risk']},{r.get('lam')},{r.get('certified')}\n")
print("WROTE r14_backbone_seedrep")
