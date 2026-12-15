# -*- coding: utf-8 -*-
"""r15b: corrected nested-frontier aggregation + performance-ceiling check.

For each backbone (clean oracle) and each of 10 binomial-noise replicates:
nested p-rank frontier best certified volume at α₁ ∈ {0.05, 0.10, 0.15, 0.20}.
CEILING PROP check: R(Ŝ) ≥ μ(Ŝ)·(1 − p_max) ⇒ a NON-EMPTY certified claim
requires α₁ > 1 − p_max; verify the measured frontier matches the predicted
empty/nonempty boundary for all backbone × α cells (clean + noisy p_max).
"""
import sys, json, io, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _scipy_shim; _scipy_shim._install()
import numpy as np

RES = r"D:\Nutstore\8. 研究内容\人工智能安全性分析\安全边界确定\04_结果分析"
z = np.load(os.path.join(RES, "grid125.npz"))
K = len(z["G"]); NIMG = z["ok_r50"].shape[1]
TARGETS = (0.05, 0.10, 0.15, 0.20)


def best_front(ref_p, tau):
    order = np.argsort(-ref_p)
    outp = {}
    cum = 0.0
    rows = []
    for k in range(K + 1):
        if k > 0:
            cum += (1 - ref_p[order[k - 1]])
        Rk = cum / K
        b = (K / (K + 1.0)) * (Rk + 1.0 / (K + 1.0))
        rows.append((k, b))
    for a in TARGETS:
        cand = [(k, b) for k, b in rows if b <= a]
        outp[str(a)] = (cand[-1][0], round(cand[-1][0] / K, 3), round(cand[-1][1], 4)) if cand else None
    return outp


res = {}
for tag in ("r50", "r101", "cnxt"):
    ok = z[f"ok_{tag}"].astype(float)
    ref = ok.mean(1); pmax = float(ref.max()); tau = 0.85 * float(ref[0])
    cleanf = best_front(ref, tau)
    noisef = []
    for rep in range(10):
        rn = np.random.default_rng(31337 + rep)
        idx = rn.integers(0, NIMG, size=(K, NIMG))
        refn = np.take_along_axis(ok, idx, axis=1).mean(1)
        noisef.append(best_front(refn, 0.85 * float(refn[0])))
    pred_empty = {str(a): (a <= 1 - pmax + 1.0 / (K + 1)) for a in TARGETS}  # ≤ margin: forced empty
    def emptyfrac(f):
        return f[0] == 0 if f else True
    obs = {}
    for a in TARGETS:
        e = sum(1 for f in noisef if emptyfrac(f[str(a)]))
        obs[str(a)] = f"{e}/10 empty"
    meanv = {str(a): (round(float(np.mean([f[str(a)][1] for f in noisef if f[str(a)]])), 3)
                      if any(f[str(a)] for f in noisef) else 0.0) for a in TARGETS}
    res[tag] = {"p_max": round(pmax, 4), "ceiling_1_minus_pmax": round(1 - pmax, 4),
                "clean_frontier": cleanf,
                "noised_mean_vol": meanv, "noised_empty_frac": obs,
                "predicted_empty_at_targets": pred_empty}
    print(tag, json.dumps(res[tag], ensure_ascii=False)[:500], flush=True)

json.dump(res, io.open(os.path.join(RES, "r15b_frontier_ceiling.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
# merge corrected fields back into r15 json
p15 = os.path.join(RES, "r15_oracle_noise.json")
t15 = json.load(io.open(p15, encoding="utf-8"))
for tag, bb in t15["backbones"].items():
    bb["frontier_noised_mean_vol"] = res[tag]["noised_mean_vol"]
    bb["frontier_clean_full"] = res[tag]["clean_frontier"]
    bb["p_max"] = res[tag]["p_max"]
json.dump(t15, io.open(p15, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("r15 updated; r15b written")
