# -*- coding: utf-8 -*-
"""p10: per-frame rank correlation of search margin vs outcome (reviewer #3 2.4).

Sec 6.4's falsification statistic was reported on 5 quintiles (Spearman 0.90,
p=0.037, n=5 points). Reviewers asked to move the primary statistic to the
frame level (n=357) and keep the quintile plot as visualization - the paper's
own claim is that falsification rests on the rank correlation, so the
per-frame test is the execution-consistent version.

Same seed-7 split, same leaf-arm search (identical machinery to p7). Signed
margin m_i = (p_leaf - tau)*sqrt(n_leaf) per holdout frame; outcome = iou05
(binary) and iou (continuous). Reports: point-biserial/Spearman against both,
Pearson, Mann-Whitney U (fail vs success margins), plus bootstrap 95% CI on
the per-frame Spearman (10k resamples), and the quintile table reproduced for
continuity. scipy is blocked in this sandbox -> rank tests implemented with
numpy (ties averaged), Mann-Whitney via normal approximation with tie
correction (documented).
"""
import sys, json, io, os
sys.path.insert(0, r"D:\Nutstore\8. 研究内容\人工智能安全性分析\安全边界确定\03_实验代码\synthetic")
import _scipy_shim; _scipy_shim._install()
import math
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
F = np.array([[r["height_above_runway"], abs(r["vertical_path_angle"] - vmed)] for r in recs], float)
S = np.array([r["iou05"] for r in recs], float)
IOU = np.array([r.get("iou", np.nan) for r in recs], float)
lo, hi = F.min(0), F.max(0)
Fn = (F - lo) / (hi - lo + 1e-12)
rng = np.random.default_rng(7)
idx = rng.permutation(len(Fn)); n1, n2 = int(.6 * len(idx)), int(.8 * len(idx))
S_idx, C_idx, H_idx = idx[:n1], idx[n1:n2], idx[n2:]

class EF:
    d, tau = 2, 0.68
    def __init__(self, X, y, bw=0.08): self.X, self.y, self.bw = X, y, bw
    def p(self, f):
        f = np.atleast_2d(f)
        w = np.exp(-((f[:, None, :] - self.X[None, :, :]) ** 2).sum(-1) / (2 * self.bw ** 2))
        return np.clip((w @ self.y) / (w.sum(1) + 1e-9), .02, .98)

TAU = 0.68
lv, _ = run_search(EF(Fn[S_idx], S[S_idx]), 3000, np.random.default_rng(11))
Cen = lv.centers(); pv, _w = lv.stats(); nv = np.maximum(np.array(lv.n, float), 1.0)
FH, SH = Fn[H_idx], S[H_idx]
nn_idx = np.argmin(np.linalg.norm(FH[:, None, :] - Cen[None, :, :], axis=2), axis=1)
marg = (pv[nn_idx] - TAU) * np.sqrt(nv[nn_idx])
iouH = IOU[H_idx]
ok = ~np.isnan(iouH)

def ranks(x):
    o = np.argsort(x, kind="mergesort"); r = np.empty(len(x)); r[o] = np.arange(1, len(x) + 1)
    # tie averaging
    xs = np.sort(x); i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[j + 1] == xs[i]: j += 1
        if j > i:
            avg = (i + 1 + j + 1) / 2.0
            r[np.where(x == xs[i])] = avg
        i = j + 1
    return r

def spearman(a, b):
    ra, rb = ranks(a), ranks(b)
    return float(np.corrcoef(ra, rb)[0, 1])

def kendall_tau(a, b):
    n = len(a); num = 0.0; den = 0.0
    # O(n^2) fine at n<=357
    for i in range(n - 1):
        s = np.sign(b[i + 1:] - b[i]); t = np.sign(a[i + 1:] - a[i])
        num += float(np.sum(t * s)); den += float(np.sum(t != 0))
    return num / den if den else float("nan")

def mannwhitney(x, g):
    n1 = int(g.sum()); n2 = len(g) - n1
    r = ranks(x); R1 = float(r[g == 1].sum())
    U1 = R1 - n1 * (n1 + 1) / 2.0
    mu = n1 * n2 / 2.0
    # tie correction
    _, tc = np.unique(x, return_counts=True)
    sig = np.sqrt(n1 * n2 / 12.0 * ((len(x) + 1) - np.sum(tc ** 3 - tc) / (len(x) * (len(x) - 1.0))))
    z = (U1 - mu) / sig
    # two-sided p via erfc
    p = float(math.erfc(abs(z) / math.sqrt(2.0)))
    return U1, z, p

mB, sB = marg[ok], iouH[ok]
yB = SH[ok]
res = {"n_holdout": int(len(H_idx)), "n_with_iou": int(ok.sum()),
       "spearman_margin_vs_iou_frames": round(spearman(mB, sB), 4),
       "spearman_margin_vs_success_frames": round(spearman(marg, yB), 4),
       "pearson_margin_vs_iou_frames": round(float(np.corrcoef(mB, sB)[0, 1]), 4),
       "kendall_margin_vs_iou_frames": round(kendall_tau(mB, sB), 4),
       "mannwhitney_success_vs_fail": None}
U1, z, p = mannwhitney(marg, SH.astype(int))
res["mannwhitney_success_vs_fail"] = {"U": round(U1, 1), "z": round(z, 4), "p_normal_approx": float(f"{p:.3e}")}

# bootstrap CI on frame-level Spearman (margin vs iou)
rs = np.random.default_rng(3)
bs = []
n = len(mB)
for _ in range(10000):
    k2 = rs.integers(0, n, n)
    if len(np.unique(k2)) < 5: continue
    bs.append(spearman(mB[k2], sB[k2]))
bs = np.array(bs)
res["spearman_boot95_margin_vs_iou"] = [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]

# quintiles for continuity + per-quintile CP on failures
order = np.argsort(marg); k = len(order) // 5; qtab = []
for j in range(5):
    sel = order[j * k:(j + 1) * k] if j < 4 else order[4 * k:]
    ious = iouH[sel]; okq = ~np.isnan(ious)
    fails = int((SH[sel] < 1).sum()); nq = int(len(sel))
    qtab.append({"Q": j + 1, "n": nq, "mean_margin": round(float(marg[sel].mean()), 3),
                 "mean_iou": round(float(ious[okq].mean()), 3), "n_no_iou": int((~okq).sum()),
                 "fail_rate": round(fails / nq, 3)})
res["quintiles"] = qtab
res["note"] = ("quintile means reproduce Sec 6.4 (0.505/0.671/0.816/0.766/0.841 up to "
               "no-IoU-frame handling); primary statistic is now per-frame rank corr; "
               "Mann-Whitney p via normal approx w/ tie correction (numpy sandbox, scipy blocked)")
json.dump(res, io.open(os.path.join(RES, "p10_frame_rank.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
io.open(os.path.join(RES, "p10_frame_rank.csv"), "w", encoding="utf-8").write(
    "Q,n,mean_margin,mean_iou,fail_rate\n" + "\n".join(f"{q['Q']},{q['n']},{q['mean_margin']},{q['mean_iou']},{q['fail_rate']}" for q in qtab))
print(json.dumps(res, indent=1, ensure_ascii=False))
