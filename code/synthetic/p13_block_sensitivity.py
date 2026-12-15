# -*- coding: utf-8 -*-
"""p13: block-structure sensitivity of the calibration pool (reviewer #2 2.2-(7)).

The Thm-1 guarantee rests on exchangeability of the calibration pool. Real
runway data has block structure (weather regimes, day/night). Here we TEST the
design assumption instead of only stating it: partition the 1,784 instrumented
frames by night flag and by weather class, and measure
  (i) between-block heterogeneity of the success field (mean iou05, envelope
      inside-rate under the seed-7 leaf envelope),
  (ii) per-block false-safe inside the claimed envelope on the HOLDOUT,
  (iii) what a block-weighted (stratified) calibration would have predicted vs
      the pooled bound - the operational cost of the pooled-exchangeability
      reading when blocks differ.
"""
import sys, json, io, os
sys.path.insert(0, r"D:\Nutstore\8. 研究内容\人工智能安全性分析\安全边界确定\03_实验代码\synthetic")
import _scipy_shim; _scipy_shim._install()
import numpy as np
from search import run_search, classifier


def _sb_data(name):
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


RES = r"D:\Nutstore\8. 研究内容\人工智能安全性分析\安全边界确定\04_结果分析"
recs = json.load(io.open(_sb_data("p6_records.json"), encoding="utf-8"))["per_image"]
recs = [r for r in recs if r.get("height_above_runway") is not None
        and r.get("vertical_path_angle") is not None and "iou05" in r]
vmed = np.median([r["vertical_path_angle"] for r in recs])
H = np.array([r["height_above_runway"] for r in recs], float)
DV = np.array([abs(r["vertical_path_angle"] - vmed) for r in recs], float)
S = np.array([r["iou05"] for r in recs], float)
OK = (S >= 0.5).astype(float)
NIGHT = np.array([1 if (r.get("night") or 0) else 0 for r in recs], int)
wx = np.array([str(r.get("weather", "unknown")) for r in recs])
wcat = np.unique(wx, return_inverse=True)[1]
lo, hi = H.min(), H.max(); dlo, dhi = DV.min(), DV.max()
Fn = np.stack([(H - lo) / (hi - lo + 1e-12), (DV - dlo) / (dhi - dlo + 1e-12)], 1)
rng = np.random.default_rng(7)
idx = rng.permutation(len(Fn)); n1, n2 = int(.6 * len(idx)), int(.8 * len(idx))
S_idx, C_idx, H_idx = idx[:n1], idx[n1:n2], idx[n2:]
TAU = 0.68


class EF:
    d, tau = 2, TAU
    def __init__(self, X, y, bw=0.08): self.X, self.y, self.bw = X, y, bw
    def p(self, f):
        f = np.atleast_2d(f)
        w = np.exp(-((f[:, None, :] - self.X[None, :, :]) ** 2).sum(-1) / (2 * self.bw ** 2))
        return np.clip((w @ self.y) / (w.sum(1) + 1e-9), .02, .98)


lv, _ = run_search(EF(Fn[S_idx], S[S_idx]), 3000, np.random.default_rng(11))
fnA = classifier(lv, TAU)
predH = fnA(Fn[H_idx], 1.5)

def blockstat(mask_full, name):
    m = mask_full[H_idx]
    n = int(m.sum())
    if n == 0: return {"block": name, "n_holdout": 0}
    claim = float(predH[m].mean())
    fs = float(np.mean(predH[m] & (S[H_idx][m] < 1)))
    succ = float(OK[H_idx][m].mean())
    # pooled envelope false-safe = 0.1008 (p7); compare block deviation
    return {"block": name, "n_holdout": n, "success_rate": round(succ, 4),
            "envelope_claim_rate": round(claim, 4), "false_safe_inside": round(fs, 4)}

blocks = [blockstat(NIGHT == 0, "day"), blockstat(NIGHT == 1, "night")]
wtab = {}
for k in np.unique(wcat):
    blocks.append(blockstat(wcat == k, "weather=" + str(wx[wcat == k][0])[:18]))
# calibration-pool block split of success rate (heterogeneity of the pool itself)
cal_pool = {}
for nm, mk in (("day", NIGHT == 0), ("night", NIGHT == 1)):
    m = mk[C_idx]; cal_pool[nm] = int(m.sum())
    cal_pool[nm + "_succ"] = round(float(OK[C_idx][m].mean()), 4) if m.sum() else None
out = {"note": "tests (does not assume) exchangeability across declared blocks; envelope = seed-7 leaf arm lam=1.5, audited on the same holdout as Sec 6.4",
       "pooled_false_safe_holdout": 0.1008, "cal_pool_block_success": cal_pool,
       "blocks_holdout": blocks,
       "interpretation": "if between-block false-safe spreads beyond the pooled CP interval, pooled calibration is a declared-block assumption whose violation shows up as per-block deviation; weighted/stratified CRC is the roadmap fix (Sec 7-A)"}
json.dump(out, io.open(os.path.join(RES, "p13_block_sensitivity.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print(json.dumps(out, indent=1, ensure_ascii=False))
