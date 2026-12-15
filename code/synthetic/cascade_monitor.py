
def _sb_data(name):
    """定位包内输入数据（递归搜索 data/），或按 SB_DATA_ROOT 查找。"""
    import os as _o
    _h = _o.path.dirname(_o.path.abspath(__file__))
    _pkg = _o.path.dirname(_o.path.dirname(_h))
    _base = _o.path.join(_pkg, "data")
    if _o.path.isdir(_base):
        for _dp, _dn, _fn in _o.walk(_base):
            if name in _fn:
                return _o.path.join(_dp, name)
    _root = _o.environ.get("SB_DATA_ROOT")
    if _root and _o.path.isfile(_o.path.join(_root, name)):
        return _o.path.join(_root, name)
    raise FileNotFoundError("Cannot locate %r in package data/; set SB_DATA_ROOT." % name)

# -*- coding: utf-8 -*-
"""Cascade monitor experiment (reviewer#4 6/2.6; reviewer#2 B3; reviewer#1 建议).

Question: does per-frame confidence screening CASCADE with the region-level
envelope certificate strictly dominate either single layer, on the SAME honest
60/20/20 seed-7 split as Sec 6.4/6.4c/6.5?

Objects (identical definitions to conf_vs_envelope_regionlevel.py):
  - frame-level deliverable: claimed frames' conditional failure rate (CP95).
  - region-level deliverable: 5x5-bin audit, sub-tau claimed region mass.
Cascade: frame claimed iff max_conf>=thr AND frame in envelope erosion lambda.
Sweep (thr quantile x lambda) to expose the frontier, plus the three headline
configs: confidence-only, envelope-only, cascade.
"""
import sys, json
sys.path.insert(0, r"D:\Nutstore\8. 研究内容\人工智能安全性分析\安全边界确定\03_实验代码\synthetic")
import _scipy_shim; _scipy_shim._install()   # sandbox blocks scipy C-DLLs (AppControl); pure-numpy stand-ins
import numpy as np
from search import run_search, classifier
from scipy.stats import beta as _beta

TAU, B, NB = 0.68, 3000, 5

def cp(k, n):
    if n == 0: return (float("nan"), float("nan"))
    lo = 0.0 if k == 0 else _beta.ppf(0.025, k, n - k + 1)
    hi = 1.0 if k == n else _beta.ppf(0.975, k + 1, n - k)
    return round(float(lo), 4), round(float(hi), 4)

r = [x for x in json.load(open(_sb_data("p6_records.json"), encoding="utf-8"))["per_image"]
     if x.get("height_above_runway") is not None and x.get("vertical_path_angle") is not None
     and "iou05" in x and x.get("max_conf") is not None]
vmed = np.median([x["vertical_path_angle"] for x in r])
H = np.array([x["height_above_runway"] for x in r], float)
DV = np.array([abs(x["vertical_path_angle"] - vmed) for x in r], float)
S = np.array([x["iou05"] for x in r], float)
OK = (S >= 0.5).astype(float)
CONF = np.array([x["max_conf"] for x in r], float)
IOU = np.array([x["iou"] for x in r], float)
Fn = np.stack([(H - H.min()) / (H.max() - H.min() + 1e-12),
               (DV - DV.min()) / (DV.max() - DV.min() + 1e-12)], 1)


rng = np.random.default_rng(7)
idx = rng.permutation(len(Fn)); n1, n2 = int(.6 * len(idx)), int(.8 * len(idx))
S_idx, C_idx, HO = idx[:n1], idx[n1:n2], idx[n2:]

class EF:
    d, tau = 2, TAU
    def __init__(self, X, y, bw=0.08): self.X, self.y, self.bw = X, y, bw
    def p(self, f):
        f = np.atleast_2d(f)
        w = np.exp(-((f[:, None, :] - self.X[None, :, :]) ** 2).sum(-1) / (2 * self.bw ** 2))
        return np.clip((w @ self.y) / (w.sum(1) + 1e-9), .02, .98)

lv, _ = run_search(EF(Fn[S_idx], S[S_idx]), B, np.random.default_rng(11))
fnA = classifier(lv, TAU)

# bin structure + per-bin p from CALIB (identical to 6.4c)
he = np.linspace(0, 1, NB + 1); de = np.linspace(0, 1, NB + 1)
bi = np.clip(np.searchsorted(he, Fn[:, 0], "right") - 1, 0, NB - 1)
bj = np.clip(np.searchsorted(de, Fn[:, 1], "right") - 1, 0, NB - 1)
calmask = np.zeros(len(Fn), bool); calmask[C_idx] = True
homask = np.zeros(len(Fn), bool); homask[HO] = True
nh = int(homask.sum())
bins = {}
for i in range(NB):
    for j in range(NB):
        m = (bi == i) & (bj == j)
        nc = int((m & calmask).sum())
        if nc >= 15:
            bins[(i, j)] = {"p": float(OK[m & calmask].mean()), "mass": float((m & homask).sum()) / nh}

def region_audit(claim_fn):
    fs = sum(b["mass"] for k, b in bins.items() if claim_fn(k) and b["p"] < TAU)
    cm = sum(b["mass"] for k, b in bins.items() if claim_fn(k))
    return round(fs, 4), round(cm, 4)

def frame_stat(claimmask):
    n = int(claimmask[HO].sum())
    if n == 0: return None
    f = int(((OK < 1) & claimmask)[HO].sum())
    lo, hi = cp(f, n)
    return {"claimed_frames": n, "coverage_holdout": round(n / nh, 4), "fail_inside": f,
            "fail_rate": round(f / n, 4), "CP95": [lo, hi]}

def env_claim_bin(k, lam):
    b = bins[k]
    # bin center membership in eroded envelope (same convention as 6.4c lam=1.5 audit)
    return bool(fnA(np.array([[ (he[k[0]]+he[k[0]+1])/2, (de[k[1]]+de[k[1]+1])/2 ]]), lam)[0])

def conf_claim_bin(k, thr):
    m = ((bi == k[0]) & (bj == k[1])) & homask
    hi_idx = np.where(m)[0]
    return float((CONF[hi_idx] >= thr).mean()) > 0.5 if len(hi_idx) else False

thr_ref = float(np.quantile(CONF[S_idx], 1 - 0.79))
envfs, envcm = region_audit(lambda k: env_claim_bin(k, 1.5))
envF = frame_stat(homask & fnA(Fn, 0.0))
conf_claim_full = (CONF >= thr_ref)
cfs, ccm = region_audit(lambda k: conf_claim_bin(k, thr_ref))
conF = frame_stat(homask & conf_claim_full)
cas = homask & conf_claim_full & fnA(Fn, 1.5)
casF = frame_stat(cas)
casR = region_audit(lambda k: env_claim_bin(k, 1.5) and conf_claim_bin(k, thr_ref))
res = {"tau": TAU, "split": "seed7 60/20/20, same as 6.4/6.4c/6.5",
       "confidence_only": {"frame": conF, "region_false_safe_mass": cfs, "claimed_region_mass": ccm},
       "envelope_only_lam1.5": {"frame": envF, "region_false_safe_mass": envfs, "claimed_region_mass": envcm},
       "cascade_conf_and_env_lam1.5": {"frame": casF, "region_false_safe_mass": casR[0], "claimed_region_mass": casR[1]},
       "sweep": []}
# frontier sweep: thr quantile x lam, frame+region jointly
for q in (0.60, 0.70, 0.79, 0.85, 0.90, 0.95):
    thr = float(np.quantile(CONF[S_idx], 1 - q))
    for lam in (0.0, 0.5, 1.0, 1.5, 2.0):
        cm_ = homask & (CONF >= thr) & fnA(Fn, lam)
        fr = frame_stat(cm_)
        rg = region_audit(lambda k, thr=thr, lam=lam: env_claim_bin(k, lam) and conf_claim_bin(k, thr))
        res["sweep"].append({"thr_quantile": q, "lambda": lam,
                             "frame": fr, "region_fs": rg[0], "region_claimed": rg[1]})
out = r"D:\Nutstore\8. 研究内容\人工智能安全性分析\安全边界确定\04_结果分析\cascade_monitor.json"
json.dump(res, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print(json.dumps({k: v for k, v in res.items() if k != "sweep"}, indent=1, ensure_ascii=False))
print("sweep rows:", len(res["sweep"]))
# CSV for editability/manifest
import csv
with open(out[:-5] + ".csv", "w", newline="", encoding="utf-8") as fh:
    wcsv = csv.writer(fh); wcsv.writerow(["thr_quantile", "lambda", "claimed_frames", "coverage_holdout",
                                          "frame_fail_rate", "frame_CP_lo", "frame_CP_hi",
                                          "region_false_safe_mass", "region_claimed_mass"])
    for row in res["sweep"]:
        f = row["frame"] or {}
        wcsv.writerow([row["thr_quantile"], row["lambda"], f.get("claimed_frames"),
                       f.get("coverage_holdout"), f.get("fail_rate"),
                       (f.get("CP95") or ["", ""])[0], (f.get("CP95") or ["", ""])[1],
                       row["region_fs"], row["region_claimed"]])
print("WROTE", out)
