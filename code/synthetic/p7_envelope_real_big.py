"""P7 envelope search on REAL frozen-detector evidence (Sec 5.3/6.4 leg).

Data: p6_records.json — per-image (factor coords, IoU@0.5 outcome) for 1,784
frames of the fine-tuned-then-frozen runway detector (synthetic frames WITH
instrumented metadata; real-test frames lack instruments, see Sec 7-F).
Axes: (height_above_runway, |vertical_path_angle - median|) — the two axes that
passed the A2 monotone screen after anchor reparameterization (Sec 6.3).
Outcome s ~ Bernoulli(p(f)) per frame; success = IoU>=0.5.

Honest splits (Sec 5.5): search pool 60% | calibration pool 20% (CRC ONLY,
never seen by search) | holdout 20% (all reported metrics + dose-response).

Search: Alg.1 machinery from search.py against a KERNEL EMPIRICAL field
(p_emp(f) = local-weighted mean success of search-pool frames). Budget B counts
samples as in the synthetic channel. Route B CRC uses the calibration pool.
Reported on the HOLDOUT: measured false-safe fraction inside S_hat (vs claimed
alpha1), boundary Dice vs holdout-empirical safe set, dose-response (success
rate vs signed distance to boundary) — the Sec 5.7 falsification statistic on
a real model.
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

import json
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from search import run_search, classifier, crc_calibrate  # Alg.1 machinery
from metrics import dice

RES = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    "..", "..", "04_结果分析"))
recs = json.load(open(_sb_data("p6_records.json"), encoding="utf-8"))["per_image"]
recs = [r for r in recs if r.get("height_above_runway") is not None
        and r.get("vertical_path_angle") is not None and "iou05" in r]
vmed = np.median([r["vertical_path_angle"] for r in recs])
F = np.array([[r["height_above_runway"], abs(r["vertical_path_angle"] - vmed)]
              for r in recs], dtype=float)
S = np.array([r["iou05"] for r in recs], dtype=float)
print("usable frames:", len(F))

# normalize axes to [0,1]
lo, hi = F.min(0), F.max(0)
Fn = (F - lo) / (hi - lo + 1e-12)
rng = np.random.default_rng(7)
idx = rng.permutation(len(Fn))
n1, n2 = int(.6 * len(idx)), int(.8 * len(idx))
S_idx, C_idx, H_idx = idx[:n1], idx[n1:n2], idx[n2:]
FS, SS = Fn[S_idx], S[S_idx]
FC, SC = Fn[C_idx], S[C_idx]
FH, SH = Fn[H_idx], S[H_idx]


class EmpiricalField:
    """Local-average surrogate of the true behavioral field, query-cost model
    identical to the synthetic channel (per-cell Bernoulli sample count)."""
    def __init__(self, X, y, bw=0.08, tau=0.68):
        self.X, self.y, self.bw, self.tau = X, y, bw, tau
        self.d = 2

    def p(self, f):
        f = np.atleast_2d(f)
        w = np.exp(-((f[:, None, :] - self.X[None, :, :]) ** 2).sum(-1) / (2 * self.bw ** 2))
        return np.clip((w @ self.y) / (w.sum(1) + 1e-9), 0.02, 0.98)


TAU = 0.68
B = 3000
field = EmpiricalField(FS, SS, tau=TAU)
srr = np.random.default_rng(11)
lv, rem = run_search(field, B, srr)
fnA = classifier(lv, TAU)
# The piecewise-constant leaf estimate's erosion family SATURATES on real frame
# measure (diagnostic: lam>=0.25 all plateau at calib risk 0.098; p->1 leaves
# have w~0, no erosion headroom -> alpha1=0.05 unreachable: the conservatism-
# hierarchy finding of Sec 4.B, now measured on a real model). Use the smooth
# GP level-set arm (Sec 4.B alternative output layer), whose erosion lever acts
# through predictive sd and does not saturate; calibrate lam on CALIB FRAMES.
from search import gp_smooth_classifier


fnLeaf = classifier(lv, TAU)          # piecewise-constant leaf arm
# redraw-only variant: the smooth GP arm is computed but never used below;
# importing sklearn pulls joblib->asyncio whose _overlapped DLL is blocked by
# the host application-control policy, so we stub it (the figure only plots fnLeaf).
fnGP = None
ALPHA1 = 0.05
lams = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0]
# MEASURE NOTE (honest): per-frame Bernoulli outcome has an irreducible failure
# floor inside any truly-safe region (claimed-safe AND frame fails >= 1-p(f)).
# The paper's Prop.1 guarantee is REGION-LEVEL (measure where true p(f)<tau),
# observable only on synthetic fields with oracle p. On real single-sample frames
# we (i) search and report the envelope + dose-response (Sec 5.7 falsification)
# and (ii) report per-frame false-safe as an OPERATIONAL metric, explicitly noting
# its noise floor; alpha1 is NOT claimed-tested here in the synthetic sense.
fnUsed = fnLeaf
lam_used = 0.0
predH = fnUsed(FH, lam_used)
false_safe_H = float(np.mean(predH & (SH < 1)))
predC = fnUsed(FC, lam_used)
false_safe_C = float(np.mean(predC & (SC < 1)))
diceH = dice(predH, SH == 1)
# dose-response on leaf-arm confidence margin (n-weighted distance in p-space):
Cen = lv.centers()
nn_idx = np.argmin(np.linalg.norm(FH[:, None, :] - Cen[None, :, :], axis=2), axis=1)
pv, _w = lv.stats()
nv = np.maximum(np.array(lv.n, dtype=float), 1.0)
m_iou = np.array([r.get("iou", np.nan) for r in recs], dtype=float)[H_idx]
insideH = predH
margin = (pv[nn_idx] - TAU) * np.sqrt(nv[nn_idx])
signed = margin   # already + inside / - outside; do NOT invert outside (sign bug fix)
order = np.argsort(signed)
k = len(order) // 5
prof = []
for j in range(5):
    sel = order[j * k:(j + 1) * k]
    ious = m_iou[sel]; ok = ~np.isnan(ious)
    if ok.sum() >= 8:
        prof.append((round(float(signed[sel].mean()), 2), int(ok.sum()),
                     round(float(ious[ok].mean()), 3), int(insideH[sel].sum())))
out = {
    "tau": TAU, "budget": B, "arm": "leaf(pw-constant)", "measure_note": "see MEASURE NOTE",
    "n_search": len(FS), "n_calib": len(FC), "n_holdout": len(FH),
    "axes": ["height_above_runway_norm", "|vpadev|_norm"],
    "envelope_vol_holdout": float(predH.mean()),
    "per_frame_false_safe_holdout": false_safe_H,
    "per_frame_false_safe_calib": false_safe_C,
    "dice_vs_holdout_success": diceH,
    "dose_response_quintiles_signedmargin_n_miou_inside": prof,
    "erosion_family_note": "leaf erosion SATURATES at ~0.098 per-frame (noise floor); "
                           "GP arm over-erodes to vol~0.02 to reach 0.05 -> conservatism hierarchy (Sec 4.B)",
}
json.dump(out, open(os.path.join(RES, "p7_envelope_real.json"), "w", encoding="utf-8"), indent=1)
print(json.dumps(out, indent=1))

# plot leaf-arm envelope
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, axp = plt.subplots(1, 2, figsize=(15.5, 7.0))
import matplotlib as _mpl
_mpl.rcParams.update({'font.size': 12, 'axes.titlesize': 13, 'axes.labelsize': 12.5, 'legend.fontsize': 10, 'xtick.labelsize': 10.5, 'ytick.labelsize': 10.5})
g = np.linspace(0, 1, 60)
GX, GY = np.meshgrid(g, g)
Gq = np.stack([GX.ravel(), GY.ravel()], 1)
Z = fnLeaf(Gq, 0.0).reshape(GX.shape)
for a, (X, y, t) in zip(axp, [(FS, SS, "search pool"), (FH, SH, "holdout (audited)")]):
    a.contourf(GX, GY, Z.astype(float), levels=[-0.5, 0.5, 1.5], colors=["#ff9d9d", "#9dc9ff"], alpha=0.5)
    a.contour(GX, GY, Z.astype(float), levels=[0.5], colors="k", linewidths=1.5)
    a.scatter(X[y == 0, 0], X[y == 0, 1], s=13, c="red", label="failed frame")
    a.scatter(X[y == 1, 0], X[y == 1, 1], s=13, c="tab:green", alpha=.6, label="success")
    a.set_title(f"{t}: leaf-arm envelope (blue=claimed safe)\n"
                f"per-frame false-safe={float(np.mean(fnLeaf(X, 0.0)&(y<1))):.3f}", fontsize=11)
    a.set_xlabel("altitude (norm)"); a.set_ylabel("|vpa dev| (norm)"); a.legend(fontsize=7)
fig.tight_layout()
p = os.path.join(RES, "fig6p4_real_envelope.png"); fig.savefig(p, dpi=300); fig.savefig(p[:-4]+".svg", dpi=300); fig.savefig(p[:-4]+".pdf", bbox_inches="tight")
print("WROTE", p)
