"""Item-4 baselines on the REAL instrumented-frame channel (runway, p6/p7/p8
data, same 60/20/20 seed-7 split as p7/p8 for comparability):

 (i) expert-table ODD [§5.4 (i)]: clause bands accepted purely by DATA-COVERAGE
     convention — a band is admitted iff it lies inside the middle quantile
     range of the search-pool metadata distribution (the "expert practice" of
     trimming tails), WITHOUT looking at model behavior at all. Variants:
     middle 50 / 70 / 80%. Evaluated on the holdout: coverage (fraction of
     frames admitted), conditional failure rate inside admitted bands, and the
     count of SAFE bands missed. Contrast: p8's behavior-driven,
     guarantee-carrying admission admitted 8/21 with pooled failure 2.5%.
     This operationalizes 'coverage ≠ safety' on real data — the claim the
     expert-line papers cannot test.

 (ii) OOD-only pseudo-envelope [§5.4 (iv)]: threshold the detector's own max
     confidence (calibrated on the search pool, percentile cut so that claimed
     volume matches our envelope's 0.79), then measure holdout failure rate
     inside claimed-safe vs our envelope. Supports §6.3/§6.4 'measurement beats
     confidence' with an audited number.

Outputs: 04_结果分析/baselines_real_channel.json
"""
import json
import numpy as np


def _sb_data(name):
    """定位输入数据文件：包内 data/（递归）→ 环境变量 SB_DATA_ROOT。"""
    import os as _o
    _h = _o.path.dirname(_o.path.abspath(__file__))
    _pkg = _o.path.dirname(_o.path.dirname(_h))
    for _base in (_o.path.join(_pkg, "data"),):
        if _o.path.isdir(_base):
            for _dp, _dn, _fn in _o.walk(_base):
                if name in _fn:
                    return _o.path.join(_dp, name)
    _root = _o.environ.get("SB_DATA_ROOT")
    if _root:
        _c = _o.path.join(_root, name)
        if _o.path.isfile(_c):
            return _c
    raise FileNotFoundError("Cannot locate %r in package data/; set SB_DATA_ROOT." % name)



r = [x for x in json.load(open(_sb_data("p6_records.json"), encoding="utf-8"))["per_image"]
     if x.get("height_above_runway") is not None and x.get("vertical_path_angle") is not None
     and "iou05" in x and x.get("max_conf") is not None]
vmed = np.median([x["vertical_path_angle"] for x in r])
H = np.array([x["height_above_runway"] for x in r], float)
DV = np.array([abs(x["vertical_path_angle"] - vmed) for x in r], float)
OK = np.array([x["iou05"] >= 0.5 for x in r], bool)          # success (same event as p7/p8)
CONF = np.array([x["max_conf"] for x in r], float)
TAU = 0.68                                                    # operating tau of §6.4/6.5

rng = np.random.default_rng(7)                                 # SAME split as p7/p8
idx = rng.permutation(len(r))
n1, n2 = int(.6 * len(idx)), int(.8 * len(idx))
S_idx, C_idx, HO_idx = idx[:n1], idx[n1:n2], idx[n2:]

def octiles(v):
    return np.quantile(v[S_idx], np.linspace(0, 1, 9))

qh, qd = octiles(H), octiles(DV)
bands = []
for i in range(8):
    for j in range(8):
        m = (H >= qh[i]) & (H <= qh[i + 1]) & (DV >= qd[j]) & (DV <= qd[j + 1]) if j == 7 else \
            (H >= qh[i]) & (H < qh[i + 1]) & ((DV >= qd[j]) & (DV < qd[j + 1]) if j < 7 else (DV >= qd[j]) & (DV <= qd[j + 1]))
        bands.append(m)
out = {"split": "60/20/20 seed7 (=p7/p8)", "tau": TAU, "n_search": len(S_idx),
       "n_calib": len(C_idx), "n_holdout": len(HO_idx)}

# ---------- (i) expert-table coverage convention ----------
res_exp = {}
for mid in (50, 70, 80):
    lo = (100 - mid) / 2 / 100; hi = 1 - lo
    h_lo, h_hi = np.quantile(H[S_idx], [lo, hi])
    d_lo, d_hi = np.quantile(DV[S_idx], [lo, hi])
    adm = (H >= h_lo) & (H <= h_hi) & (DV >= d_lo) & (DV <= d_hi)
    ho = adm[HO_idx]
    cov = float(ho.mean())
    fail = float(1 - OK[HO_idx][ho].mean()) if ho.any() else None
    # safe bands missed: holdout frames with success=1 OUTSIDE admitted box
    missed_succ = float(((~adm) & OK)[HO_idx].mean())
    res_exp[f"middle{mid}%"] = {"box": [round(float(h_lo), 1), round(float(h_hi), 1),
                                         round(float(d_lo), 3), round(float(d_hi), 3)],
                                "holdout_coverage": round(cov, 4),
                                "fail_rate_inside": round(fail, 4),
                                "safe_frames_excluded": round(missed_succ, 4)}
out["expert_table"] = res_exp
out["p8_reference"] = {"admitted_frames_coverage": round(79 / 233, 4), "fail_inside": 0.025}

# ---------- (ii) OOD-only: max-confidence pseudo-envelope ----------
res_ood = {}
vol_target = 0.7927
for cal_name, cal in (("search", S_idx), ("calib", C_idx)):
    thr = float(np.quantile(CONF[cal], 1 - vol_target))
    adm = CONF >= thr
    ho = adm[HO_idx]
    res_ood[cal_name] = {"threshold": round(thr, 4), "holdout_coverage": round(float(ho.mean()), 4),
                         "fail_rate_inside": round(float(1 - OK[HO_idx][ho].mean()), 4)}
out["ood_confidence_envelope"] = res_ood

# per-axis success-vs-confidence correlation (audit stat for §6.3 claim)
from scipy.stats import spearmanr
out["conf_vs_success_spearman"] = round(float(spearmanr(CONF, OK.astype(float)).statistic), 3)

json.dump(out, open(r"D:\Nutstore\8. 研究内容\人工智能安全性分析\安全边界确定\04_结果分析\baselines_real_channel.json", "w"), indent=1)
print(json.dumps(out, indent=1))
