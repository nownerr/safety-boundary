# -*- coding: utf-8 -*-
"""r15: proper oracle-noise injection (reviewer #3 2.4) + r16 clause-band
expansion to n>=30 (reviewer #4 三.2(4), #3 2.4(3)).

r15 — the v1.9 R14 injection was degenerate (Bernoulli resample of a 0/1 frame
matrix = identity). Correct object: the oracle itself is an estimate — cell
value p̂_j = (1/200)Σ frame outcomes; inject its own sampling noise by
re-drawing 200 frames with replacement per cell (binomial resample), so
p̃_j = Bin(200, p_j)/200, and re-run: (i) the nested-frontier certificate
table (τ recomputed from noisy clean as an operator would), (ii) method
ordering (ours vs grid vs random Dice). 10 noise replicates per backbone.
Robustness metric: rank preservation of ours-vs-grid Dice gap, and certified
volume at α₁ ∈ {0.10, 0.15} ± spread.

r16 — clause audit at n≥30: coarser physical bands (altitude quartiles ×
|vpa| terciles = ≤12 candidates) on the identical seed-7 split and p8 admission
machinery; report per-clause n_holdout and CP interval at the width the
sample-size formula promises (target w ≤ 0.15 absolute), marking
signable / audit-only per Prop. A.5 granularity discipline.
"""
import sys, json, io, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _scipy_shim; _scipy_shim._install()
import numpy as np
import scipy.stats as st
from search import run_search, classifier
from baselines import uniform_grid, random_search
from metrics import dice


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
G = np.load(os.path.join(RES, "grid125.npz"))["G"]
LAMS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0]
NFR = 50


def frontier(ref_p, tau, K):
    order = np.argsort(-ref_p); best = {0.05: None, 0.10: None, 0.15: None}
    rows = []
    for k in range(K + 1):
        sel = order[:k]
        Rk = float(np.mean([1 - ref_p[i] for i in sel])) if k else 0.0
        b = (K / (K + 1.0)) * (Rk + 1.0 / (K + 1.0))
        rows.append((k, b))
        for a in best:
            if b <= a and (best[a] is None or k > best[a][0]):
                best[a] = (k, b)
    return {str(a): (v[0], round(v[0] / K, 3), round(v[1], 4)) if v else None for a, v in best.items()}


# ---------------- r15 ----------------
r15 = {"note": "oracle-noise = binomial resample of the 200-frame cell estimates; tau recomputed from noisy clean (operator practice); 10 replicates", "backbones": {}}
for tag in ("r50", "r101", "cnxt"):
    ok = np.load(os.path.join(RES, "grid125.npz"))[f"ok_{tag}"].astype(float)
    K = len(ok); NIMG = ok.shape[1]
    clean0 = float(ok.mean(1)[0]); tau0 = 0.85 * clean0
    true_safe0 = ok.mean(1) >= tau0
    split_rng = np.random.default_rng(11); perm = split_rng.permutation(K)
    cal_idx, ev_idx = perm[:64], perm[64:]
    NC = len(cal_idx)
    cert_rows, front_rows, ord_gap = [], [], []
    for rep in range(10):
        rn = np.random.default_rng(31337 + rep)
        idx = rn.integers(0, NIMG, size=(K, NIMG))
        okn = np.take_along_axis(ok, idx, axis=1)
        refn = okn.mean(1); taun = 0.85 * float(refn[0])
        safe_v = refn[ev_idx] >= taun
        front_rows.append(frontier(refn, taun, K))

        class CellFieldN:
            d, tau = 3, taun
            def __init__(self, seed):
                self.rng = np.random.default_rng(900 + seed * 97 + rep); self.cache = {}
            def p(self, pts):
                pts = np.atleast_2d(pts); o = np.empty(len(pts))
                for i, fi in enumerate(pts):
                    key = tuple(np.round(fi, 3))
                    j = int(np.argmin(((G - fi) ** 2).sum(1)))
                    if key in self.cache: o[i] = self.cache[key]; continue
                    ii = self.rng.choice(NIMG, NFR, replace=False)
                    v = float(okn[j][ii].mean()); self.cache[key] = v; o[i] = v
                return o

        def cert_lambda(fnA):
            last = None
            for lamv in LAMS:
                Pc = np.asarray(fnA(G[cal_idx], lamv)).astype(bool)
                R_c = float(np.mean(np.where(Pc, 1 - refn[cal_idx], refn[cal_idx])))
                bb = (NC / (NC + 1)) * R_c + 1 / (NC + 1)
                if bb <= 0.05: return lamv, bb
                last = bb
            return None, last

        def score(fn, lam=0.0):
            P = np.asarray(fn(G[ev_idx], lam)).astype(bool)
            return float((2 * (P & safe_v).sum()) / max(1e-9, P.sum() + safe_v.sum())), float(np.mean(P & (refn[ev_idx] < taun)))

        f = CellFieldN(rep)
        lv, _ = run_search(f, 300, np.random.default_rng(3 + rep), n_init_axis=5, n0=2, h_min=1/48., chunk=24)
        fnA = classifier(lv, taun)
        dO, fsO = score(fnA)
        lam, _ = cert_lambda(fnA)
        dO2, fsO2 = score(fnA, lam if lam is not None else 3.0)
        f2 = CellFieldN(rep + 400)
        dG, fsG = score(uniform_grid(f2, 300, np.random.default_rng(5 + rep))[0])
        f3 = CellFieldN(rep + 800)
        dR, fsR = score(random_search(f3, 300, np.random.default_rng(6 + rep))[0])
        cert_rows.append({"rep": rep, "oursA": round(dO, 4), "oursB": round(dO2, 4), "grid": round(dG, 4),
                          "random": round(dR, 4), "certified05": lam is not None,
                          "gap_ours_minus_grid": round(dO - dG, 4)})
        ord_gap.append(dO - dG)
    gg = np.array(ord_gap)
    r15["backbones"][tag] = {
        "frontier_clean": frontier(np.load(os.path.join(RES, "grid125.npz"))[f"ok_{tag}"].mean(1), tau0, K),
        "frontier_noised_mean_vol": {a: round(float(np.mean([f[a][1] for f in front_rows if f.get(a)])), 3) if any(f.get(a) for f in front_rows) else None for a in ("0.05", "0.1", "0.15")} if False else {a: (round(float(np.mean([f[a][1] for f in front_rows if f.get(a)])), 3) if any(f.get(a) for f in front_rows) else None) for a in ("0.05", "0.10", "0.15")},
        "dice_mean_sd": {m: (round(float(np.mean([r[m] for r in cert_rows])), 4), round(float(np.std([r[m] for r in cert_rows], ddof=1)), 4)) for m in ("oursA", "oursB", "grid", "random")},
        "ours_minus_grid": {"mean": round(float(gg.mean()), 4), "sd": round(float(gg.std(ddof=1)), 4),
                            "always_positive": bool((gg > 0).all()), "min": round(float(gg.min()), 4)},
        "cert_rate_0.05": f"{sum(r['certified05'] for r in cert_rows)}/10",
        "per_rep": cert_rows}
    print(tag, "gap", r15["backbones"][tag]["ours_minus_grid"], "cert", r15["backbones"][tag]["cert_rate_0.05"],
          "front-noised", r15["backbones"][tag]["frontier_noised_mean_vol"], flush=True)

json.dump(r15, io.open(os.path.join(RES, "r15_oracle_noise.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)


# ---------------- r16 ----------------
recs = json.load(io.open(_sb_data("p6_records.json"), encoding="utf-8"))["per_image"]
recs = [r for r in recs if r.get("height_above_runway") is not None
        and r.get("vertical_path_angle") is not None and "iou05" in r]
vmed = np.median([r["vertical_path_angle"] for r in recs])
H = np.array([r["height_above_runway"] for r in recs], float)
DV = np.array([abs(r["vertical_path_angle"] - vmed) for r in recs], float)
S = np.array([r["iou05"] for r in recs], float)
hlo, hhi = H.min(), H.max(); dvlo, dvhi = DV.min(), DV.max()
Fn = np.stack([(H - hlo) / (hhi - hlo + 1e-12), (DV - dvlo) / (dvhi - dvlo + 1e-12)], 1)
rng = np.random.default_rng(7); idx = rng.permutation(len(Fn))
n1, n2 = int(.6 * len(idx)), int(.8 * len(idx))
S_idx, C_idx, H_idx = idx[:n1], idx[n1:n2], idx[n2:]
TAU, ALPHA1, ALPHA2 = 0.68, 0.10, 0.01


class EF:
    d, tau = 2, TAU
    def __init__(self, X, y, bw=0.08): self.X, self.y, self.bw = X, y, bw
    def p(self, f):
        f = np.atleast_2d(f)
        w = np.exp(-((f[:, None, :] - self.X[None, :, :]) ** 2).sum(-1) / (2 * self.bw ** 2))
        return np.clip((w @ self.y) / (w.sum(1) + 1e-9), .02, .98)


lv, _ = run_search(EF(Fn[S_idx], S[S_idx]), 3000, np.random.default_rng(11))
fnA = classifier(lv, TAU)
lam = None; eps_search = None
for L in (0.0, 0.25, 0.5, 0.75, 1.0, 1.5):
    r_ = float(np.mean(fnA(Fn[C_idx], L) & (S[C_idx] < 1)))
    bnd = (len(C_idx) / (len(C_idx) + 1.0)) * (r_ + 1.0 / (len(C_idx) + 1.0))
    if bnd <= ALPHA1: lam = L; eps_search = bnd; break
if lam is None:
    lam = 1.5
    r_ = float(np.mean(fnA(Fn[C_idx], lam) & (S[C_idx] < 1)))
    eps_search = (len(C_idx) / (len(C_idx) + 1.0)) * (r_ + 1.0 / (len(C_idx) + 1.0))
hs, xs = H[S_idx], Fn[S_idx, 0]
slope, intercept = np.polyfit(hs, xs, 1)
resg = np.abs(slope * H[C_idx] + intercept - Fn[C_idx, 0])
eps_g = float(np.quantile(resg, min(1.0, np.ceil((len(resg) + 1) * (1 - ALPHA2)) / len(resg))))

hq = np.unique(np.quantile(H, [0, .25, .5, .75, 1.0]))
dq = np.unique(np.quantile(DV, [0, 1/3, 2/3, 1.0]))
def cp(k, n):
    if n == 0: return None
    lo = 0.0 if k == 0 else float(st.beta.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(st.beta.ppf(0.975, k + 1, n - k))
    return [round(lo, 3), round(hi, 3)]

clauses = []
for i in range(len(hq) - 1):
    for j in range(len(dq) - 1):
        C = (hq[i], hq[i + 1], dq[j], dq[j + 1])
        g1lo = max(0.0, slope * C[0] + intercept - eps_g)
        g1hi = min(1.0, slope * C[1] + intercept + eps_g)
        gd1 = (C[2] - dvlo) / (dvhi - dvlo + 1e-12); gd2 = (C[3] - dvlo) / (dvhi - dvlo + 1e-12)
        a1 = np.linspace(g1lo, g1hi, 12); a2 = np.linspace(gd1, gd2, 8)
        pts = np.stack(np.meshgrid(a1, a2, indexing="ij"), -1).reshape(-1, 2)
        adm = bool(fnA(pts, lam).all())
        mH = ((H[H_idx] >= C[0]) & (H[H_idx] < C[1]) & (DV[H_idx] >= C[2]) & (DV[H_idx] < C[3]))
        nH = int(mH.sum())
        kH = int(np.mean(S[H_idx][mH] < 1) * nH) if nH else 0
        q = kH / nH if nH else 0.5
        n_req = int(np.ceil(q * (1 - q) * (1.96 / 0.15) ** 2)) if nH else None
        clauses.append({"band": [round(float(x), 1) for x in C], "admitted": adm, "n_holdout": nH,
                        "fails": kH, "fail_rate": round(kH / nH, 4) if nH else None,
                        "CP95": cp(kH, nH) if nH else None,
                        "width95": round((cp(kH, nH)[1] - cp(kH, nH)[0]), 3) if nH else None,
                        "n_required_w0.15": n_req,
                        "signable_n30": bool(nH >= 30 and adm)})
adm_rows = [c for c in clauses if c["admitted"]]
out16 = {"protocol": "same seed-7 split & p8 machinery; altitude QUARTILES × |vpa| TERCILES (12 bands) — n≥30 target per reviewer #4 三.2(4)",
         "lam": lam, "eps_search": round(eps_search, 4), "eps_g": round(eps_g, 4),
         "n_candidates": len(clauses), "n_admitted": len(adm_rows),
         "admitted_frames_total": sum(c["n_holdout"] for c in adm_rows),
         "pooled": None, "clauses": clauses}
tk = sum(c["fails"] for c in adm_rows); tn = sum(c["n_holdout"] for c in adm_rows)
out16["pooled"] = {"n": tn, "fails": tk, "rate": round(tk / tn, 4), "CP95": cp(tk, tn),
                   "width": round(cp(tk, tn)[1] - cp(tk, tn)[0], 3)}
json.dump(out16, io.open(os.path.join(RES, "p16_clause_expansion.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
with io.open(os.path.join(RES, "p16_clause_expansion.csv"), "w", encoding="utf-8", newline="") as fh:
    fh.write("band_low_h,band_hi_h,band_low_dv,band_hi_dv,admitted,n_holdout,fails,fail_rate,cp_lo,cp_hi,n_required_w0.15\n")
    for c in clauses:
        b = c["band"]; cpv = c["CP95"] or ["", ""]
        fh.write(f"{b[0]},{b[1]},{b[2]},{b[3]},{int(c['admitted'])},{c['n_holdout']},{c['fails']},{c['fail_rate']},{cpv[0]},{cpv[1]},{c['n_required_w0.15']}\n")
print("r16 admitted", len(adm_rows), "pooled", out16["pooled"], "signable n>=30:", sum(c["signable_n30"] for c in adm_rows))
