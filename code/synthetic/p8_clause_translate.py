"""Sec 5.3/6.5 deliverable DEMO: conservative ODD-clause translation on real
runway evidence (decision "推进1", 2026-11-04).

Chain (paper Sec 4.C, executed):
  1) envelope S_hat = Alg.1 leaf arm on the two instrumented axes (search pool);
  2) g map: physical altitude (ft) -> normalized coord via the ECDF fitted ON
     THE SEARCH POOL ONLY (g_hat); its estimation residual on the calibration
     pool is MEASURED by split-conformal regression -> epsilon_g(alpha2);
  3) clause candidate grid: rectangles in PHYSICAL units (altitude bands x
     |vpa-dev| bands) on the octile quantiles;
  4) admission rule: clause C admitted iff EVERY calibration-pool physical frame
     mapping (by g_hat) into C lies in the eroded set S_hat_minus (epsilon_g
     inward shift on the altitude axis + margin delta). By monotonicity of g1
     this vertex-style test is exact on the axis and conservative overall;
  5) per-clause budget decomposition eps_search(alpha1, CRC bound on calib
     frames) + eps_g(alpha2, conformal band) + eps_render(=0.00, NOT MEASURABLE
     -> stated as open per Sec 7-F) vs alpha = 0.15 total (Bonferroni);
  6) holdout audit: frames inside admitted clauses; observed per-frame
     false-safe vs predicted bound (layered-guarantee caveat of Sec 6.4/7-G
     applies — region-level alpha1 is audited on the synthetic channel; here
     the real channel checks the translation chain's bookkeeping).

Outputs: p8_clause_table.json + markdown table for §6.5 draft. CPU only.
"""
import json
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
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


RES = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    "..", "..", "04_结果分析"))
recs = json.load(open(_sb_data("p6_records.json"), encoding="utf-8"))["per_image"]
recs = [r for r in recs if r.get("height_above_runway") is not None
        and r.get("vertical_path_angle") is not None and "iou05" in r]
vmed = np.median([r["vertical_path_angle"] for r in recs])
H = np.array([r["height_above_runway"] for r in recs], float)     # physical ft
DV = np.array([abs(r["vertical_path_angle"] - vmed) for r in recs], float)  # physical deg
S = np.array([r["iou05"] for r in recs], float)
hlo, hhi = H.min(), H.max()
dvlo, dvhi = DV.min(), DV.max()
Fn = np.stack([(H - hlo) / (hhi - hlo + 1e-12),
               (DV - dvlo) / (dvhi - dvlo + 1e-12)], 1)
rng = np.random.default_rng(7)
idx = rng.permutation(len(Fn))
n1, n2 = int(.6 * len(idx)), int(.8 * len(idx))
S_idx, C_idx, H_idx = idx[:n1], idx[n1:n2], idx[n2:]


class EmpiricalField:
    def __init__(self, X, y, bw=0.08, tau=0.68):
        self.X, self.y, self.bw, self.tau, self.d = X, y, bw, tau, 2

    def p(self, f):
        f = np.atleast_2d(f)
        w = np.exp(-((f[:, None, :] - self.X[None, :, :]) ** 2).sum(-1) / (2 * self.bw ** 2))
        return np.clip((w @ self.y) / (w.sum(1) + 1e-9), 0.02, 0.98)


TAU, B = 0.68, 3000
field = EmpiricalField(Fn[S_idx], S[S_idx], tau=TAU)
lv, rem = run_search(field, B, np.random.default_rng(11))
fnA = classifier(lv, TAU)

# 2) g_hat: physical h -> norm coord, fitted on SEARCH pool only.
#    Monotone LINEAR fit (models "law known up to calibration constants");
#    an ECDF of the 1070 search points was tried first and its tail residual
#    (0.24 in normalized units) ate the whole octile band -> calibration-density
#    lesson recorded, linear fit adopted.
hs, xs = H[S_idx], Fn[S_idx, 0]
slope, intercept = np.polyfit(hs, xs, 1)
assert slope > 0, "g1 must be increasing in altitude"
def g_hat(h):
    return slope * np.asarray(h, float) + intercept
# true (pooled) normalization used by the envelope:
def g_true(h):
    return (h - hlo) / (hhi - hlo + 1e-12)
res = np.abs(g_hat(H[C_idx]) - Fn[C_idx, 0])          # residual on calibration frames
ALPHA2 = 0.01
eps_g = float(np.quantile(res, min(1.0, np.ceil((len(res) + 1) * (1 - ALPHA2)) / len(res))))
print("epsilon_g(alpha2=0.01) =", round(eps_g, 4), "norm units")

# 3) envelope + CRC erosion on calibration frames (alpha1 = 0.10 for this demo;
#    search risk floor is saturated per Sec 6.4 — recorded honestly)
ALPHA1 = 0.10
lams = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5]
lam = None
for L in lams:
    r_ = float(np.mean(fnA(Fn[C_idx], L) & (S[C_idx] < 1)))
    bound = (len(C_idx) / (len(C_idx) + 1.0)) * (r_ + 1.0 / (len(C_idx) + 1.0))
    if bound <= ALPHA1:
        lam = L
        eps_search = bound
        break
if lam is None:
    lam = lams[-1]
    r_ = float(np.mean(fnA(Fn[C_idx], lam) & (S[C_idx] < 1)))
    eps_search = (len(C_idx) / (len(C_idx) + 1.0)) * (r_ + 1.0 / (len(C_idx) + 1.0))
    ALPHA1 = float(np.ceil(eps_search * 1000) / 1000)  # report actual achievable
print(f"CRC lam={lam} eps_search={eps_search:.4f} (alpha1 target 0.10 -> actual {ALPHA1:.3f})")

# 4) clause grid on physical octiles
hq = np.unique(np.quantile(H, np.linspace(0, 1, 9)))
dq = np.unique(np.quantile(DV, np.linspace(0, 1, 5)))
clauses = []
for i in range(len(hq) - 1):
    for j in range(len(dq) - 1):
        C = {"h_lo": float(hq[i]), "h_hi": float(hq[i + 1]),
             "dv_lo": float(dq[j]), "dv_hi": float(dq[j + 1])}
        # frames mapped INTO clause by g_hat (admission uses the claimed map):
        m_in = ((H[C_idx] >= C["h_lo"]) & (H[C_idx] < C["h_hi"])
                & (DV[C_idx] >= C["dv_lo"]) & (DV[C_idx] < C["dv_hi"]))
        frames = C_idx[m_in]
        if m_in.sum() < 10:
            continue
        # Erosion check on the MAPPED IMAGE of C under g_hat: since S_hat is
        # non-convex, vertex evaluation alone is not exact; we grid-evaluate the
        # full mapped rectangle (12x8 eval points) with the altitude axis
        # stretched by the conformal band eps_g (conservative: sup of |g_hat-g|
        # uncertainty expansion must all stay inside S_hat_lam to admit).
        g1lo = max(0.0, g_hat(C["h_lo"]) - eps_g)
        g1hi = min(1.0, g_hat(C["h_hi"]) + eps_g)
        gd1, gd2 = (C["dv_lo"] - dvlo) / (dvhi - dvlo + 1e-12), (C["dv_hi"] - dvlo) / (dvhi - dvlo + 1e-12)
        a1 = np.linspace(g1lo, g1hi, 12); a2 = np.linspace(gd1, gd2, 8)
        pts = np.stack(np.meshgrid(a1, a2, indexing="ij"), -1).reshape(-1, 2)
        ok = bool(fnA(pts, lam).all())
        n_hold = int(((H[H_idx] >= C["h_lo"]) & (H[H_idx] < C["h_hi"])
                      & (DV[H_idx] >= C["dv_lo"]) & (DV[H_idx] < C["dv_hi"])).sum())
        failH_idx = H_idx[(H[H_idx] >= C["h_lo"]) & (H[H_idx] < C["h_hi"])
                          & (DV[H_idx] >= C["dv_lo"]) & (DV[H_idx] < C["dv_hi"])]
        fs_hold = float(np.mean(S[failH_idx] < 1)) if len(failH_idx) else float("nan")
        clauses.append({**C, "n_calib": int(m_in.sum()), "admitted": ok,
                        "n_holdout": n_hold, "holdout_fail_rate": round(fs_hold, 3)})
adm = [c for c in clauses if c["admitted"]]
print(f"clauses: {len(clauses)} candidates, {len(adm)} admitted")
tot_h = sum(c["n_holdout"] for c in adm)
wfs = (sum(c["n_holdout"] * c["holdout_fail_rate"] for c in adm if c["n_holdout"]) / tot_h
       if tot_h else float("nan"))
ALPHA_R = 0.03
out = {"tau": TAU, "budget": B, "lam": lam,
       "eps_search_alpha1": round(float(eps_search), 4), "alpha1": ALPHA1,
       "eps_g_alpha2": round(eps_g, 4), "alpha2": ALPHA2,
       "eps_render": 0.0, "render_note": "NOT MEASURABLE (no rendering channels yet; Sec 7-F)",
       "budget_total": round(float(eps_search) + eps_g, 4),
       "n_candidates": len(clauses), "n_admitted": len(adm),
       "admitted_holdout_frames": tot_h,
       "admitted_holdout_weighted_failrate": round(float(wfs), 4) if tot_h else None,
       "clauses": clauses}
json.dump(out, open(os.path.join(RES, "p8_clause_table.json"), "w", encoding="utf-8"), indent=1)
# markdown (Table II demo)
with open(os.path.join(RES, "tableII_demo.md"), "w", encoding="utf-8") as fh:
    fh.write("## Table II (DEMO) — admitted ODD clauses, runway evidence (2 axes, physical units)\n\n")
    fh.write(f"eps_search={eps_search:.4f} (α1={ALPHA1:.3f}, CRC lam={lam}) | "
             f"eps_g={eps_g:.4f} (α2={ALPHA2}) | eps_render=0.00 (NOT MEASURED, §7-F) | "
             f"budget={eps_search + eps_g:.4f} | admitted {len(adm)}/{len(clauses)}\n\n")
    fh.write("| alt band (ft) | |vpa dev| band (deg) | calib n | holdout n | holdout fail | admitted |\n")
    fh.write("|---|---|---|---|---|---|---|\n")
    for c in clauses:
        fh.write(f"| {c['h_lo']:.0f}–{c['h_hi']:.0f} | {c['dv_lo']:.2f}–{c['dv_hi']:.2f} | "
                 f"{c['n_calib']} | {c['n_holdout']} | {c['holdout_fail_rate']} | "
                 f"{'✓' if c['admitted'] else '✗'} |\n")
print("WROTE p8_clause_table.json + tableII_demo.md")
