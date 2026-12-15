# -*- coding: utf-8 -*-
"""r10: (a) drift robustness - pooled vs weighted CRC under block-tilted
deployment; (b) three-leg joint certificate prototype computed from existing
pools (risk leg / claim-volume leg CP lower / bridge price), i.e. the
'reachability + volume + utility' statement the reviewers asked to promote to
a first-class output (reviewer #4 P0-1 adapted to what is certifiable WITHOUT
oracle peeking; differentiation from arXiv:2606.08517 stated in Sec 2.C).

(a) Sec 5.1 sharp field, d=2, seeds 0-3. Calibration pool: uniform (exchange).
Deployment: tilted mixture - 50% uniform + 50% near-boundary mass
(p in [tau-0.08, tau+0.08]), known density ratio w(f) up to normalization.
Pooled CRC selects lam_hat from calibration (alpha1=0.05); realized risk under
deployment is computed by oracle Monte Carlo (internal validity). Weighted CRC
(Tibshirani-style known-ratio weights) selects lam_w on the SAME pool;
realized risk recomputed. Report violations and medians.
(b) Legs: for a claim surface S_hat and exchangeable audit pool (f_i, Z_i):
    risk leg:  R_hat + Hoeffding/CRC bound <= alpha_r  (Thm 1 machinery)
    volume leg: v_hat = mean 1{f_i in S_hat}; CP lower bound v_min at alpha_v
    bridge:    false-safe VOLUME <= R/(1-tau) (price, stated as such)
Union-bound alpha split (alpha_r, alpha_v) = (0.05, 0.05) over 1/(1-tau) demo
configurations: synthetic d2 (oracle-free legs from Bernoulli pool), runway
leaf arm (p7 split), COCO r8 (cell-level, stated as cell-audit units).
"""
import sys, json, io, os
sys.path.insert(0, r"D:\Nutstore\8. 研究内容\人工智能安全性分析\安全边界确定\03_实验代码\synthetic")
import _scipy_shim; _scipy_shim._install()
import numpy as np
from search import run_search, classifier, crc_calibrate
import scipy.stats as st

RES = r"D:\Nutstore\8. 研究内容\人工智能安全性分析\安全边界确定\04_结果分析"
LAMS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)

# ---------------- (a) drift: pooled vs weighted CRC ----------------
def sharp(d=2, seed=0):
    rng = np.random.default_rng(1000 + seed)
    u = rng.normal(size=d); u /= np.linalg.norm(u)
    a = rng.uniform(0.25, 0.75, size=d); k = rng.uniform(4, 8)
    i1 = int(rng.integers(0, d - 1)); i2 = i1 + 1
    inter = rng.uniform(0.25, 0.6)
    def base(f):
        t = np.tanh(k * ((f - a) @ u))
        x = 0.5 * (t + 1.0) + inter * np.sin(2 * np.pi * f[..., i1]) * (f[..., i2] - 0.5)
        return np.clip(x, 0.02, 0.98)
    F0 = rng.uniform(size=(1600, d)); tau = float(np.quantile(base(F0), 0.65))
    perfs = []
    for _ in range(2):
        for _t in range(600):
            c = rng.uniform(0.15, 0.85, size=d)
            if float(base(np.array([c]))[0]) > tau + 0.12:
                perfs.append((c, rng.uniform(0.55, 0.95), rng.uniform(0.06, 0.12))); break
    def p(f):
        f = np.atleast_2d(f); x = base(f)
        for c, h, r in perfs:
            x = x - h * np.exp(-((f - c) ** 2).sum(-1) / (2 * r * r))
        return np.clip(x, 0.02, 0.98)
    return p, tau

def beta_ppf(q, a, b): return float(st.beta.ppf(q, a, b))

rows = []
for seed in range(4):
    p, tau = sharp(2, seed)
    rr = np.random.default_rng(7 + seed)
    F = p.__self__ if hasattr(p, "__self__") else None
    class FL:
        d, tau_ = 2, tau
        tau = tau
        def p(self, f): return p(f)
    lv, _ = run_search(FL(), 8000, np.random.default_rng(11 + seed))
    fnA = classifier(lv, tau)
    K = 600
    Fk = rr.uniform(size=(K, 2)); pk = p(Fk); Zk = (rr.random(K) < pk).astype(float)
    # pooled CRC (existing selector)
    lam_p, rws = crc_calibrate(FL(), lv, 0.05, np.random.default_rng(3 + seed), K=K, lambdas=LAMS)
    # weighted CRC: tilting toward boundary band, ratio w(f) known by construction
    band = (np.abs(pk - tau) <= 0.08)
    w_uni = np.full(K, 1.0)
    w_tilt = np.where(band, 1.0, 0.3)   # deployment puts 50/50 mass band/rest vs uniform
    rows_sel = {"seed": seed, "lam_pooled": lam_p}
    for L in LAMS:
        claimed = fnA(Fk, L)
        rp = float(np.mean(claimed * (1 - Zk)))
        bp = (K / (K + 1.0)) * (rp + 1.0 / (K + 1.0))
        sw = w_tilt.sum()
        rw = float(np.sum(w_tilt * claimed * (1 - Zk)) / sw)
        m_eff = sw ** 2 / float(np.sum(w_tilt ** 2))
        bw = (m_eff / (m_eff + 1.0)) * (rw + 1.0 / (m_eff + 1.0))
        rows_sel[f"bp_{L}"] = round(bp, 4); rows_sel[f"bw_{L}"] = round(bw, 4)
    lam_w = next((L for L in LAMS if rows_sel[f"bw_{L}"] <= 0.05), LAMS[-1])
    # realized deployment risk by oracle MC: 20k tilted frames
    tt = np.random.default_rng(42 + seed)
    nmc = 20000
    u1 = tt.uniform(size=(nmc // 2, 2))
    # band sampler: rejection to |p-tau|<=.08
    acc = []
    while len(acc) < nmc // 2:
        c = tt.uniform(size=(4000, 2)); pc = p(c)
        acc.extend(c[np.abs(pc - tau) <= 0.08])
    u_band = np.array(acc[:nmc // 2])
    Fdep = np.vstack([u1, u_band])
    pb = p(Fdep); zb = (tt.random(nmc) < pb).astype(float)
    cl = fnA(Fdep, lam_p); Rdep_p = float(np.mean(cl * (1 - zb)))
    cl2 = fnA(Fdep, lam_w); Rdep_w = float(np.mean(cl2 * (1 - zb)))
    rows_sel.update({"lam_weighted": lam_w, "R_depl_pooled-lam": round(Rdep_p, 4),
                     "R_depl_weighted-lam": round(Rdep_w, 4),
                     "pooled_violates": bool(Rdep_p > 0.05), "weighted_violates": bool(Rdep_w > 0.05)})
    rows.append(rows_sel)

med_p = float(np.median([r["R_depl_pooled-lam"] for r in rows]))
med_w = float(np.median([r["R_depl_weighted-lam"] for r in rows]))
viol_p = sum(r["pooled_violates"] for r in rows); viol_w = sum(r["weighted_violates"] for r in rows)
drift = {"setting": "50% near-boundary tilt, alpha1=0.05, K=600, 4 seeds, oracle MC realized risk (n=20k)",
         "pooled": {"median_realized_R": round(med_p, 4), "violating_seeds": f"{viol_p}/4"},
         "weighted": {"median_realized_R": round(med_w, 4), "violating_seeds": f"{viol_w}/4"},
         "detail": rows,
         "note": "weighted CRC with known density ratio (Tibshirani-style) is the Sec 7-A roadmap fix; "
                 "this is its first measured comparison on our object; adaptive-unknown-shift case remains future work"}

# ---------------- (b) three-leg joint certificate ----------------
def cp_lo(k, n, a=0.05):
    return 0.0 if k == 0 else beta_ppf(a, k, n - k + 1)

legs = {}
# b1 synthetic d2 seed0 protocol (mirror of a): risk leg via CRC at lam; volume leg = claim mass CP lower
p, tau = sharp(2, 0)
class FL2:
    d, tau = 2, tau
    def p(self, f): return p(f)
rr = np.random.default_rng(7)
lv, _ = run_search(FL2(), 8000, np.random.default_rng(11))
fnA = classifier(lv, tau)
Fk = rr.uniform(size=(600, 2)); pk = p(Fk); Zk = (rr.random(600) < pk).astype(float)
lam0, rws = crc_calibrate(FL2(), lv, 0.05, np.random.default_rng(3), K=600, lambdas=LAMS)
claimed = fnA(Fk, lam0)
k_claim = int(claimed.sum())
vmin = cp_lo(k_claim, 600)
Rhat = float(np.mean(claimed * (1 - Zk)))
vol_true = float(np.mean(claimed & (pk < tau)))
legs["synthetic_d2_seed0"] = {"alpha1": 0.05, "lam": lam0,
    "risk_leg": {"R_hat": round(Rhat, 4)},
    "volume_leg_claimmass": {"v_hat": round(k_claim / 600, 4), "v_min_CP90": round(vmin, 4)},
    "bridge_price": {"false_safe_volume_bound_R/(1-tau)": round(Rhat / (1 - tau), 4),
                     "true_false_safe_volume": round(vol_true, 5)}}
# b2 runway p7 (leaf arm lam=1.5 audit): holdout claimed n, CP lower
legs["runway_p7"] = {"alpha1_note": "region-level not audited on single-sample frames (Sec 6.4/7-G)",
    "volume_leg_claimmass": {"v_hat": 0.7927, "v_min_CP90": round(cp_lo(int(0.7927 * 357), 357), 4)},
    "risk_leg_operational": {"per_frame_fail_inside": 0.1272, "CP95": [0.091, 0.172]}}
# b3 COCO r8 cell-level: volume leg at lam=0.1 config (best certified)
legs["cocop_r8"] = {"alpha1": 0.10, "cells_claimed_certified": 1,
    "volume_leg": {"claimed_volume": 0.0667, "note": "cell-audit units (15 cells, 500 imgs each); pool-size floor 0.0586 shown in r8"},
    "bridge_price": {"false_safe_volume": 0.0}}

out = {"drift_weighted_vs_pooled": drift, "joint_certificate_prototype": legs,
       "positioning": "three legs computed WITHOUT oracle peeking on the certification path: risk leg = Bernoulli CRC; "
                      "claim-volume leg = CP lower bound on claimed mass (operational utility, answers 'is 0.257 enough' "
                      "as a certified floor); bridge = explicit price, renamed estimated-bridge where R-hat is plotted. "
                      "vs arXiv:2606.08517: their joint object is selective prediction accept-rate/risk; ours is region "
                      "envelope with ODD-translation budget; different legs, same union-bound logic (Sec 2.C differentiation)."}
json.dump(out, io.open(os.path.join(RES, "r10_drift_and_jointcert.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
io.open(os.path.join(RES, "r10_drift.csv"), "w", encoding="utf-8", newline="").write(
    "seed,lam_pooled,lam_weighted,R_depl_pooled,R_depl_weighted,pooled_violates,weighted_violates\n" +
    "\n".join(f"{r['seed']},{r['lam_pooled']},{r['lam_weighted']},{r['R_depl_pooled-lam']},{r['R_depl_weighted-lam']},{int(r['pooled_violates'])},{int(r['weighted_violates'])}" for r in rows))
print(json.dumps({"pooled": drift["pooled"], "weighted": drift["weighted"],
                  "legs_keys": list(legs.keys()),
                  "synthetic_legs": legs["synthetic_d2_seed0"]}, indent=1, ensure_ascii=False))
