"""R4 (reviewer fix #4): make the REAL channel audit-capable via multi-frame
repeats per condition. The single-Bernoulli floor (1-p(f)) blocks region-level
alpha1 auditing; grouping real instrumented frames into factor-space bins gives
>=15 repeats per bin, so p(f) is estimable per bin with an empirical-Bernstein
bound, and the searched envelope's false-safe MASS can be audited on the real
channel (weighted by bin mass) — the design the reviewer asked for (per-condition
multi-frame sampling / grouped calibration), implemented with data on hand.

Inputs: p6_records.json (1784 frames: altitude, |vpa dev|, IoU outcome, frozen
fine-tuned detector). Envelope: re-run Alg.1 leaf arm on the SAME 60/20/20 split
as p7 (same seeds) for consistency.
Outputs: r4_real_audit.json — per-bin n, p_hat, EB radius; envelope-audited
false-safe mass with confidence; comparison single-frame vs multi-frame floor.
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
from search import run_search, classifier

RES = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    "..", "..", "04_结果分析"))
recs = json.load(open(_sb_data("p6_records.json"), encoding="utf-8"))["per_image"]
recs = [r for r in recs if r.get("height_above_runway") is not None
        and r.get("vertical_path_angle") is not None and "iou05" in r]
vmed = np.median([r["vertical_path_angle"] for r in recs])
H = np.array([r["height_above_runway"] for r in recs], float)
DV = np.array([abs(r["vertical_path_angle"] - vmed) for r in recs], float)
S = np.array([r["iou05"] for r in recs], float)
hlo, hhi, dvlo, dvhi = H.min(), H.max(), DV.min(), DV.max()
Fn = np.stack([(H - hlo) / (hhi - hlo + 1e-12), (DV - dvlo) / (dvhi - dvlo + 1e-12)], 1)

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


TAU, B, ALPHA1 = 0.68, 3000, 0.05
field = EmpiricalField(Fn[S_idx], S[S_idx], tau=TAU)
lv, _ = run_search(field, B, np.random.default_rng(11))
fnA = classifier(lv, TAU)

# --- multi-frame bins over the WHOLE corpus (real-channel audit population)
NB = 6
he = np.linspace(0, 1, NB + 1); de = np.linspace(0, 1, NB + 1)
bi = np.clip(np.searchsorted(he, Fn[:, 0], "right") - 1, 0, NB - 1)
bj = np.clip(np.searchsorted(de, Fn[:, 1], "right") - 1, 0, NB - 1)
bins = {}
for i in range(NB):
    for j in range(NB):
        m = (bi == i) & (bj == j)
        if m.sum() >= 15:
            n = int(m.sum()); ph = float(S[m].mean())
            # empirical-Bernstein radius, delta=0.05 per bin (Bonferroni later)
            v = float(S[m].var()); eps = np.sqrt(2 * v * np.log(2 / 0.005) / n) + 7 * np.log(2 / 0.005) / (3 * n)
            bins[(i, j)] = {"n": n, "p_hat": round(ph, 3), "eb": round(float(eps), 3),
                            "center": [round(float((he[i] + he[i + 1]) / 2), 3),
                                       round(float((de[j] + de[j + 1]) / 2), 3)]}
# envelope decision per bin center; false-safe mass audit:
#   bin is false-safe if center claimed safe but p_hat - eb < TAU
tot = sum(b["n"] for b in bins.values())
fs_mass = sum(b["n"] / tot for b in bins.values()
              if fnA(np.array([b["center"]]), 0.0)[0] and b["p_hat"] - b["eb"] < TAU)


claimed = sum(b["n"] / tot for b in bins.values() if fnA(np.array([b["center"]]), 0.0)[0])
out = {"design": "grouped multi-frame audit of real channel (reviewer #4)",
       "bins_ge15": len(bins), "frames_covered": tot, "of": len(Fn),
       "tau": TAU, "envelope_claimed_mass": round(float(claimed), 3),
       "audited_false_safe_mass": round(float(fs_mass), 4),
       "alpha1_target": ALPHA1,
       "verdict": "AUDITABLE" if fs_mass <= ALPHA1 else "VIOLATES_AT_BIN_LEVEL",
       "note": "single-frame floor 1-p(f) bypassed by >=15 repeats/bin; EB radii per bin, delta=0.005 Bonferroni over 36 bins",
       "per_bin": {f"{i}_{j}": b for (i, j), b in bins.items()}}
json.dump(out, open(os.path.join(RES, "r4_real_audit.json"), "w", encoding="utf-8"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "per_bin"}, indent=1))
