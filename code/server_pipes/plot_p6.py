"""Fig for Sec 6.3: real frozen detector performance-field profiles over the
instrumented runway factor axes (fine-tuned YOLOv8n, synthetic DAAG/DIAP frames).
Read-only over p6_factor_profiles.json.
"""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "04_结果分析"))
d = json.load(open(os.path.join(RES, "p6_factor_profiles.json"), encoding="utf-8"))
prof = d["profiles"]
order = ["height_above_runway", "slant_distance", "vertical_path_angle",
         "lateral_path_angle", "yaw", "pitch", "roll"]
fig, axes = plt.subplots(2, 4, figsize=(15, 6))
axes = axes.ravel()
for i, f in enumerate(order):
    ax = axes[i]
    if f not in prof:
        ax.axis("off"); continue
    p = prof[f]
    c = p["centers"]; m = p["mean_iou05"]
    mono = all(m[j] >= m[j+1]-0.05 for j in range(len(m)-1)) or \
           all(m[j] <= m[j+1]+0.05 for j in range(len(m)-1))
    ax.plot(c, m, marker="o", color="tab:green" if mono else "tab:red")
    ax.set_title(f"{f}\n{'monotone' if mono else 'NON-monotone'}", fontsize=9)
    ax.set_ylim(0, 1.02); ax.grid(alpha=0.3)
    ax.set_xlabel("quantile-bin center", fontsize=7)
    if i % 4 == 0:
        ax.set_ylabel("mean IoU@0.5", fontsize=8)
axes[-1].axis("off")
fig.suptitle("Frozen fine-tuned runway detector: performance field over instrumented "
             "factor axes (mean IoU@0.5 per octile bin; overall "
             f"{d['overall_iou05']:.2f})", fontsize=11)
fig.tight_layout(rect=[0, 0, 1, 0.96])
out = os.path.join(RES, "fig6p3_runway_factor_profiles.png")
fig.savefig(out, dpi=150)
fig.savefig(out[:-4]+".svg", dpi=150)
print("WROTE", out)
