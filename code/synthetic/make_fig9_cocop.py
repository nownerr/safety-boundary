"""Fig. 9 — COCO-C third-family measured performance field (r7).
Three corruption families x 5 severities, frozen off-the-shelf YOLOv8n mAP@0.5.
Exports PNG (embed), SVG + PDF (vector, editable/re-drawable) and writes the
plotted numbers to a tidy CSV so the figure can be rebuilt in any tool.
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

import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = r"D:\Nutstore\8. 研究内容\人工智能安全性分析\安全边界确定\04_结果分析"
d = json.load(open(_sb_data("r7_summary.json"), encoding="utf-8"))
FAMS = ["gaussian_noise", "fog", "brightness"]
clean = d["clean_map50"]; tau = d["tau"]
prof = {f: [d["field"][f"images/{f}_s{k}"]["map50"] for k in range(1, 6)] for f in FAMS}
sev = np.arange(1, 6)

fig, ax = plt.subplots(figsize=(7.2, 4.3), dpi=160)
cols = {"gaussian_noise": "#c0504d", "fog": "#1f6fb2", "brightness": "#6aa84f"}
for f in FAMS:
    ax.plot(sev, prof[f], "o-", color=cols[f], lw=1.8, label=f"{f} (monotone={d['families_monotone'][f]})")
for f in FAMS:
    for s, v in zip(sev, prof[f]):
        if v < tau:
            ax.plot(s, v, "x", color="black", ms=7, mew=1.6,
                    label="below τ" if (f == FAMS[0] and s == sev[[i for i,x in enumerate(prof[f]) if x<tau][0]]) else None)
ax.axhline(tau, ls="--", color="#666", lw=1.1, label=f"τ=0.85·clean={tau:.3f}")
ax.axhline(clean, ls=":", color="#999", lw=1.0, label=f"clean mAP50={clean:.3f}")
ax.set_xlabel("corruption severity (1–5)"); ax.set_ylabel("mAP@0.5 (frozen YOLOv8n)")
ax.set_title("COCO-C measured performance field — third task family")
ax.set_xticks(sev); ax.grid(alpha=.3); ax.legend(fontsize=7.8, frameon=False, loc="lower left")
fig.suptitle("Fig. 9 — dose–response monotone on all 3 families; 9/15 cells below τ (r7_summary.json)", fontsize=9.5)
fig.tight_layout(rect=[0, 0, 1, 0.93])
for ext in ("png", "svg", "pdf"):
    fig.savefig(os.path.join(RES, f"fig9_cocop_field.{ext}"), bbox_inches="tight")
import csv


with open(os.path.join(RES, "fig9_cocop_field.csv"), "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh); w.writerow(["family", *["s%d" % s for s in sev]])
    w.writerow(["clean", clean]); w.writerow(["tau", tau])
    for f in FAMS: w.writerow([f, *prof[f]])
print("WROTE fig9_cocop_field.{png,svg,pdf,csv}")
