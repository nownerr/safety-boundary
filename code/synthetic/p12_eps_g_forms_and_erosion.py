# -*- coding: utf-8 -*-
"""p12: (a) epsilon_g functional-form sensitivity; (b) erosion conservatism price.

Reviewer #3 2.3(6): the epsilon_g=0.0000 (linear g) vs 0.24-tail (ECDF g)
extremes must be upgraded from a parenthetical to a measured joint curve
(eps_g x admission rate across g forms). Same seed-7 split & p8 machinery;
g forms: linear polyfit / ECDF (empirical CDF map) / quantile-linear (affine
match of search-pool quantiles, a middle form). Report eps_g(alpha2=0.01),
n_admitted of 21, admitted frames, weighted fail in admitted clauses.

(b) Erosion conservatism (reviewer #3 2.2(5)): on the synthetic d=2 sharp
field (oracle), sweep the erosion level and report claimed volume vs risk
bound vs realized false-safe, i.e. price "volume lost to conservatism"
against "alpha1 gained" - the quantity needed to judge whether multi-axis
clauses collapse to (near-)empty claims.
"""
import sys, json, io, os
sys.path.insert(0, r"D:\Nutstore\8. 研究内容\人工智能安全性分析\安全边界确定\03_实验代码\synthetic")
import _scipy_shim; _scipy_shim._install()
import numpy as np
from search import run_search, classifier
from fields import PerforatedRidgeField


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

# ---------- (a) eps_g form sweep ----------
recs = json.load(io.open(_sb_data("p6_records.json"), encoding="utf-8"))["per_image"]
recs = [r for r in recs if r.get("height_above_runway") is not None
        and r.get("vertical_path_angle") is not None and "iou05" in r]
vmed = np.median([r["vertical_path_angle"] for r in recs])
H = np.array([r["height_above_runway"] for r in recs], float)
DV = np.array([abs(r["vertical_path_angle"] - vmed) for r in recs], float)
S = np.array([r["iou05"] for r in recs], float)
hlo, hhi = H.min(), H.max(); dvlo, dvhi = DV.min(), DV.max()
Fn = np.stack([(H - hlo) / (hhi - hlo + 1e-12), (DV - dvlo) / (dvhi - dvlo + 1e-12)], 1)
rng = np.random.default_rng(7)
idx = rng.permutation(len(Fn)); n1, n2 = int(.6 * len(idx)), int(.8 * len(idx))
S_idx, C_idx, H_idx = idx[:n1], idx[n1:n2], idx[n2:]
TAU, B, ALPHA1, ALPHA2 = 0.68, 3000, 0.10, 0.01


class EF:
    d, tau = 2, 0.68
    def __init__(self, X, y, bw=0.08): self.X, self.y, self.bw = X, y, bw
    def p(self, f):
        f = np.atleast_2d(f)
        w = np.exp(-((f[:, None, :] - self.X[None, :, :]) ** 2).sum(-1) / (2 * self.bw ** 2))
        return np.clip((w @ self.y) / (w.sum(1) + 1e-9), .02, .98)


lv, _ = run_search(EF(Fn[S_idx], S[S_idx]), B, np.random.default_rng(11))
fnA = classifier(lv, TAU)
lam = ALPHA1_LAM = None
for L in (0.0, 0.25, 0.5, 0.75, 1.0, 1.5):
    r_ = float(np.mean(fnA(Fn[C_idx], L) & (S[C_idx] < 1)))
    bnd = (len(C_idx) / (len(C_idx) + 1.0)) * (r_ + 1.0 / (len(C_idx) + 1.0))
    if bnd <= ALPHA1:
        lam = L; break
if lam is None: lam = 1.5
hs, xs = H[S_idx], Fn[S_idx, 0]
xs_sorted = np.sort(xs); Hs_sorted = np.sort(hs)


def g_linear(h):
    sl, ic = np.polyfit(hs, xs, 1); return sl * h + ic
def g_ecdf(h):
    i = np.searchsorted(Hs_sorted, np.atleast_1d(h), "left")
    return np.clip(i / max(1, len(Hs_sorted) - 1), 0, 1)
def g_quantil(h):
    # affine match of (min,max) only - middle-complexity monotone map
    ql, qh = np.quantile(hs, [.1, .9]); vl, vh = np.quantile(xs, [.1, .9])
    sl = (vh - vl) / (qh - ql + 1e-12); return np.clip(sl * (h - ql) + vl, 0, 1)

hq = np.unique(np.quantile(H, np.linspace(0, 1, 9))); dq = np.unique(np.quantile(DV, np.linspace(0, 1, 5)))
ga_rows = []
for nm, gfun in (("linear", g_linear), ("ECDF", g_ecdf), ("quantile-affine", g_quantil)):
    res = np.abs(np.array([float(np.ravel(gfun(h))[0]) for h in []]) ) if False else np.abs(gfun(H[C_idx]) - Fn[C_idx, 0])
    eps_g = float(np.quantile(res, min(1.0, np.ceil((len(res) + 1) * (1 - ALPHA2)) / len(res))))
    adm = cand = th = 0; tf = 0.0; spill = []
    for i in range(len(hq) - 1):
        for j in range(len(dq) - 1):
            C = (hq[i], hq[i + 1], dq[j], dq[j + 1])
            m_in = ((H[C_idx] >= C[0]) & (H[C_idx] < C[1]) & (DV[C_idx] >= C[2]) & (DV[C_idx] < C[3]))
            if int(m_in.sum()) < 10: continue
            cand += 1
            try:
                g1lo = max(0.0, float(np.ravel(gfun(C[0]))[0]) - eps_g); g1hi = min(1.0, float(np.ravel(gfun(C[1]))[0]) + eps_g)
            except Exception:
                continue
            gd1 = (C[2] - dvlo) / (dvhi - dvlo + 1e-12); gd2 = (C[3] - dvlo) / (dvhi - dvlo + 1e-12)
            a1 = np.linspace(g1lo, g1hi, 12); a2 = np.linspace(gd1, gd2, 8)
            pts = np.stack(np.meshgrid(a1, a2, indexing="ij"), -1).reshape(-1, 2)
            if not bool(fnA(pts, lam).all()): continue
            adm += 1
            selH = ((H[H_idx] >= C[0]) & (H[H_idx] < C[1]) & (DV[H_idx] >= C[2]) & (DV[H_idx] < C[3]))
            nH = int(selH.sum()); th += nH
            if nH: tf += float(np.mean(S[H_idx][selH] < 1) * nH)
    ga_rows.append({"g_form": nm, "eps_g(alpha2=0.01)": round(eps_g, 4), "g_range_on_h":
                    [round(float(np.ravel(gfun(hq[0]))[0] if nm != "ECDF" else np.ravel(gfun(hq[0]))[0]), 3),
                     round(float(np.ravel(gfun(hq[-1]))[0]), 3)],
                    "n_candidates": cand, "n_admitted": adm, "admitted_frames": th,
                    "admitted_failrate": round(tf / th, 4) if th else None})
print(json.dumps(ga_rows, indent=1))

# ---------- (b) erosion conservatism price, synthetic d=2 oracle ----------
fld = PerforatedRidgeField(d=2, seed=0, sharp=True)
rr = np.random.default_rng(7)
lv2, _ = run_search(fld, 8000, rr)
fn2 = classifier(lv2, fld.tau)
gq = np.random.default_rng(99).uniform(size=(2000, 2))
pq = fld.p(gq)
Kp = 600
Fk = rr.uniform(size=(Kp, fld.d)); pk = fld.p(Fk)
rows_b = []
for L in (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0):
    claimed = fn2(gq, L)
    vol = float(claimed.mean())
    risk = float(np.mean(claimed * (1 - pq)))
    rhat = float(np.mean(fn2(Fk, L) * (1 - pk)))
    bnd = (Kp / (Kp + 1.0)) * (rhat + 1.0 / (Kp + 1.0))
    fs_vol = float(np.mean(claimed & (pq < fld.tau)))
    rows_b.append({"lambda": L, "claimed_volume": round(vol, 3), "true_false_safe_vol": round(fs_vol, 4),
                   "R_hat": round(rhat, 4), "CRC_bound": round(bnd, 4),
                   "volume_lost_vs_lam0": round(float(fn2(gq, 0.0).mean() - vol), 3)})
print(json.dumps(rows_b, indent=1))
out = {"eps_g_form_sweep": ga_rows,
       "eps_g_note": "same envelope/split as Sec 6.5; the linear-vs-ECDF bracket is now a measured joint curve "
                     "(form x eps_g x admissions); quantile-affine is an intermediate monotone form",
       "erosion_conservatism_d2": rows_b,
       "erosion_note": "price of the nested erosion family on a sharp synthetic oracle field: claimed volume vs "
                       "CRC bound vs realized false-safe volume; K=600 calibration pool (Sec 6.1 protocol)"}
json.dump(out, io.open(os.path.join(RES, "p12_eps_g_forms_and_erosion.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
with io.open(os.path.join(RES, "p12_erosion_frontier.csv"), "w", encoding="utf-8", newline="") as fh:
    fh.write("lambda,claimed_volume,true_false_safe_vol,R_hat,CRC_bound,volume_lost_vs_lam0\n")
    for r in rows_b:
        fh.write("{lambda},{claimed_volume},{true_false_safe_vol},{R_hat},{CRC_bound},{volume_lost_vs_lam0}\n".format(**r))
with io.open(os.path.join(RES, "p12_eps_g_forms.csv"), "w", encoding="utf-8", newline="") as fh:
    fh.write("g_form,eps_g,n_admitted,admitted_frames,admitted_failrate\n")
    for r in ga_rows:
        fh.write(f"{r['g_form']},{r['eps_g(alpha2=0.01)']},{r['n_admitted']},{r['admitted_frames']},{r['admitted_failrate']}\n")
print("WROTE p12")
