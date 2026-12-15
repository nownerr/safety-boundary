# -*- coding: utf-8 -*-
"""p11: clause-admission sensitivity to tau (reviewer #2 2.2-(8), #4 4/2.4).

Sec 5.9 reported VOLUME sensitivity to tau; reviewers asked for the
ADMISSION-side sensitivity: how does the admitted-clause set (and the
per-clause failure inside admitted clauses) move as tau changes? Same seed-7
60/20/20 split and same p8 machinery (leaf envelope -> CRC erosion lam ->
monotone linear g_hat fitted on the search pool -> 12x8 mesh admission of the
g_hat-image of physical octile bands, expanded by the conformal eps_g band).
sweep tau in {0.50, 0.58, 0.68 (operating), 0.762, 0.85}.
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
hlo, hhi = H.min(), H.max(); dvlo, dvhi = DV.min(), DV.max()
Fn = np.stack([(H - hlo) / (hhi - hlo + 1e-12), (DV - dvlo) / (dvhi - dvlo + 1e-12)], 1)
rng = np.random.default_rng(7)
idx = rng.permutation(len(Fn)); n1, n2 = int(.6 * len(idx)), int(.8 * len(idx))
S_idx, C_idx, H_idx = idx[:n1], idx[n1:n2], idx[n2:]


class EF:
    d = 2
    def __init__(self, X, y, bw=0.08, tau=0.68): self.X, self.y, self.bw, self.tau = X, y, bw, tau
    def p(self, f):
        f = np.atleast_2d(f)
        w = np.exp(-((f[:, None, :] - self.X[None, :, :]) ** 2).sum(-1) / (2 * self.bw ** 2))
        return np.clip((w @ self.y) / (w.sum(1) + 1e-9), .02, .98)


def run_tau(TAU, B=3000, ALPHA1=0.10, ALPHA2=0.01):
    field = EF(Fn[S_idx], S[S_idx], tau=TAU)
    lv, _ = run_search(field, B, np.random.default_rng(11))
    fnA = classifier(lv, TAU)
    hs, xs = H[S_idx], Fn[S_idx, 0]
    slope, intercept = np.polyfit(hs, xs, 1)
    res = np.abs(slope * H[C_idx] + intercept - Fn[C_idx, 0])
    eps_g = float(np.quantile(res, min(1.0, np.ceil((len(res) + 1) * (1 - ALPHA2)) / len(res))))
    lam = None; eps_search = None
    for L in (0.0, 0.25, 0.5, 0.75, 1.0, 1.5):
        r_ = float(np.mean(fnA(Fn[C_idx], L) & (S[C_idx] < 1)))
        bnd = (len(C_idx) / (len(C_idx) + 1.0)) * (r_ + 1.0 / (len(C_idx) + 1.0))
        if bnd <= ALPHA1:
            lam = L; eps_search = bnd; break
    if lam is None:
        lam = 1.5
        r_ = float(np.mean(fnA(Fn[C_idx], lam) & (S[C_idx] < 1)))
        eps_search = (len(C_idx) / (len(C_idx) + 1.0)) * (r_ + 1.0 / (len(C_idx) + 1.0))
    hq = np.unique(np.quantile(H, np.linspace(0, 1, 9)))
    dq = np.unique(np.quantile(DV, np.linspace(0, 1, 5)))
    adm = 0; cand = 0; th = 0; tf = 0.0
    for i in range(len(hq) - 1):
        for j in range(len(dq) - 1):
            C = (hq[i], hq[i + 1], dq[j], dq[j + 1])
            m_in = ((H[C_idx] >= C[0]) & (H[C_idx] < C[1]) & (DV[C_idx] >= C[2]) & (DV[C_idx] < C[3]))
            if int(m_in.sum()) < 10: continue
            cand += 1
            g1lo = max(0.0, slope * C[0] + intercept - eps_g)
            g1hi = min(1.0, slope * C[1] + intercept + eps_g)
            gd1, gd2 = (C[2] - dvlo) / (dvhi - dvlo + 1e-12), (C[3] - dvlo) / (dvhi - dvlo + 1e-12)
            a1 = np.linspace(g1lo, g1hi, 12); a2 = np.linspace(gd1, gd2, 8)
            pts = np.stack(np.meshgrid(a1, a2, indexing="ij"), -1).reshape(-1, 2)
            if not bool(fnA(pts, lam).all()): continue
            adm += 1
            selH = ((H[H_idx] >= C[0]) & (H[H_idx] < C[1]) & (DV[H_idx] >= C[2]) & (DV[H_idx] < C[3]))
            nH = int(selH.sum()); th += nH
            tf += float(np.mean(S[H_idx][selH] < 1) * nH) if nH else 0.0
    env_vol = float(fnA(Fn[H_idx], lam).mean())
    return {"tau": TAU, "lam": lam, "eps_search": round(eps_search, 4), "eps_g": round(eps_g, 4),
            "envelope_vol_holdout": round(env_vol, 4), "n_candidates": cand, "n_admitted": adm,
            "admitted_frames": th,
            "admitted_failrate": round(tf / th, 4) if th else None,
            "budget_inflated_total": round(eps_search / (1 - TAU) + eps_g, 4),
            "budget_uninflated_total": round(eps_search + eps_g, 4)}


rows = [run_tau(t) for t in (0.50, 0.58, 0.68, 0.762, 0.85)]
out = {"split": "seed7 60/20/20 (same as 6.4/6.5)", "machinery": "p8 mechanism, tau swept",
       "note": "demonstrates admission count and in-clause failure move with tau; "
               "budget_inflated_total column prices the 1/(1-tau) bridge inflation on eps_search "
               "(reviewer #4 arithmetic point)", "sweep": rows}
json.dump(out, io.open(os.path.join(RES, "p11_tau_admission.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
with io.open(os.path.join(RES, "p11_tau_admission.csv"), "w", encoding="utf-8", newline="") as fh:
    fh.write("tau,lam,eps_search,eps_g,envelope_vol_holdout,n_candidates,n_admitted,admitted_frames,admitted_failrate,budget_inflated_total,budget_uninflated_total\n")
    for r in rows:
        fh.write(",".join(str(r[k]) for k in ["tau", "lam", "eps_search", "eps_g", "envelope_vol_holdout",
                  "n_candidates", "n_admitted", "admitted_frames", "admitted_failrate",
                  "budget_inflated_total", "budget_uninflated_total"]) + "\n")
print(json.dumps(out, indent=1, ensure_ascii=False))
