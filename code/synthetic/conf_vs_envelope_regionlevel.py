"""Real-channel comparison: region-level false-safe mass of (a) our searched
envelope vs (b) the confidence-threshold pseudo-envelope — the apples-to-apples
form of the §6.4 guarantee. Both evaluated on 5x5 factor bins with p_hat from
the INDEPENDENT calibration split (>=15 calib frames/bin); a claimed bin with
p_hat < tau contributes its holdout mass to false-safe mass. This is the
honest counterpart of the 'confidence is frame-safer' observation: confidence
thresholds do not know which FACTOR REGIONS are unsafe, they only know which
FRAMES are ambiguous.
"""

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

import sys, json
import numpy as np
sys.path.insert(0, r"D:\Nutstore\8. 研究内容\人工智能安全性分析\安全边界确定\03_实验代码\synthetic")
from search import run_search, classifier

TAU, B = 0.68, 3000
r = [x for x in json.load(open(_sb_data("p6_records.json"), encoding="utf-8"))["per_image"]
     if x.get("height_above_runway") is not None and x.get("vertical_path_angle") is not None
     and "iou05" in x and x.get("max_conf") is not None]
vmed = np.median([x["vertical_path_angle"] for x in r])
H = np.array([x["height_above_runway"] for x in r], float)
DV = np.array([abs(x["vertical_path_angle"] - vmed) for x in r], float)
S = np.array([x["iou05"] for x in r], float)
OK = (S >= 0.5).astype(float)
CONF = np.array([x["max_conf"] for x in r], float)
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

NB = 5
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
            bins[(i, j)] = {"p": float(OK[m & calmask].mean()),
                            "center": [(he[i] + he[i + 1]) / 2, (de[j] + de[j + 1]) / 2],
                            "mass": float((m & homask).sum()) / nh}

ours = {k: bool(fnA(np.array([b["center"]]), 1.5)[0]) for k, b in bins.items()}
thr = float(np.quantile(CONF[S_idx], 1 - 0.79))
ood_claim = {}
for k, b in bins.items():
    m = ((bi == k[0]) & (bj == k[1])) & homask
    ho_idx = np.where(m)[0]
    frac = float((CONF[ho_idx] >= thr).mean()) if len(ho_idx) else 0.0
    ood_claim[k] = frac > 0.5

res = {"tau": TAU, "bins_used": len(bins), "ood_threshold": round(thr, 4)}
for nm, cl in (("ours-envelope-lam1.5", ours), ("confidence-pseudo-envelope", ood_claim)):
    fs = sum(b["mass"] for k, b in bins.items() if cl[k] and b["p"] < TAU)
    cm = sum(b["mass"] for k, b in bins.items() if cl[k])
    bad = [[list(k), round(b["p"], 3), round(b["mass"], 4)] for k, b in bins.items() if cl[k] and b["p"] < TAU]
    res[nm] = {"claimed_region_mass": round(cm, 4), "region_false_safe_mass": round(fs, 4),
               "subtau_bins_claimed": bad}
json.dump(res, open(r"D:\Nutstore\8. 研究内容\人工智能安全性分析\安全边界确定\04_结果分析\conf_vs_envelope_regionlevel.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print(json.dumps(res, indent=1, ensure_ascii=False))
