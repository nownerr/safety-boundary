"""Aggregate P6 factor-axis pilot: frozen fine-tuned runway detector, per-image
IoU x instrumented metadata (synthetic DAAG/DIAP frames, full-frame eval).
Produces single-factor marginal profiles p(axis) = mean IoU@0.5 within quantile
bins -> the Sec 5.3 performance-field evidence (real detector, not synthetic).
Read-only over the JSON pulled from the server.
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
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SRC = _sb_data("p6_records.json")
OUTDIR = os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "04_结果分析"))
recs = [r for r in json.load(open(SRC, encoding="utf-8"))["per_image"] if "iou05" in r]
print("usable records:", len(recs), "| overall mean iou05:",
      round(float(np.mean([r["iou05"] for r in recs])), 3))

CONT = ["height_above_runway", "pitch", "vertical_path_angle",
        "slant_distance", "time_to_landing", "yaw", "roll", "lateral_path_angle"]


def profile(field, nb=8):
    vals, ious = [], []
    for r in recs:
        v = r.get(field)
        if v is None:
            continue
        vals.append(v); ious.append(r["iou05"])
    vals = np.array(vals); ious = np.array(ious)
    if len(vals) < nb * 5:
        return None
    qs = np.quantile(vals, np.linspace(0, 1, nb + 1))
    qs = np.unique(qs)
    idx = np.clip(np.searchsorted(qs, vals, side="right") - 1, 0, len(qs) - 2)
    centers, means, ns = [], [], []
    for b in range(len(qs) - 1):
        m = idx == b
        if m.sum() >= 5:
            centers.append(float((qs[b] + qs[b + 1]) / 2))
            means.append(float(ious[m].mean())); ns.append(int(m.sum()))
    return {"field": field, "centers": centers, "mean_iou05": means, "n": ns,
            "lo": float(qs.min()), "hi": float(qs.max())}


profiles = {}
for f in CONT:
    p = profile(f)
    if p:
        profiles[f] = p
        curve = p["mean_iou05"]
        mono = all(curve[i] >= curve[i + 1] - 0.05 for i in range(len(curve) - 1)) or \
               all(curve[i] <= curve[i + 1] + 0.05 for i in range(len(curve) - 1))
        rng = max(curve) - min(curve)
        print(f"{f:22s} n={sum(p['n']):4d} span_iou05={rng:.3f} monotone={mono} curve={[round(c,2) for c in curve]}")

# categorical
cat = {}
night = [r["iou05"] for r in recs if r.get("night") is not None]
n0 = [r["iou05"] for r in recs if r.get("night") == 0]
n1 = [r["iou05"] for r in recs if r.get("night") == 1]
cat["night0"] = {"n": len(n0), "iou05": round(float(np.mean(n0)), 3)} if n0 else None
cat["night1"] = {"n": len(n1), "iou05": round(float(np.mean(n1)), 3)} if n1 else None
print("night split:", cat)
ws = {}
for r in recs:
    w = r.get("weather") or ""
    ws.setdefault(w, []).append(r["iou05"])
cat["weather"] = {k: {"n": len(v), "iou05": round(float(np.mean(v)), 3)}
                  for k, v in sorted(ws.items(), key=lambda kv: -len(kv[1]))[:6]}
print("weather:", cat["weather"])

json.dump({"profiles": profiles, "categorical": cat,
           "overall_iou05": float(np.mean([r["iou05"] for r in recs]))},
          open(os.path.join(OUTDIR, "p6_factor_profiles.json"), "w", encoding="utf-8"),
          indent=1)


print("SAVED p6_factor_profiles.json")
