"""R6 figure: attainability heat-map + bound-vs-pool convergence, showing the
representation floor (n-independent), not the pool size, is the binding
constraint on alpha1 attainability. Reviewer DS#1 / 智p M3 curve deliverable."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = r"D:\Nutstore\8. 研究内容\人工智能安全性分析\安全边界确定\04_结果分析\synthetic"
OUT = os.path.join(RES, "fig8_attainability.png")
d = json.load(open(os.path.join(RES, "r6_summary.json"), encoding="utf-8"))
NC = d["ncals"]; AL = d["alphas"]
M = np.array([[d["attainability"]["n%d_a%s" % (n, a)] for a in AL] for n in NC])
mb = np.array([d["mean_min_bound_by_n"][str(n)] for n in NC])
fl = d["floor_min_med_max"]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.2), dpi=160)
im = ax1.imshow(M, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
ax1.set_xticks(range(len(AL))); ax1.set_xticklabels([str(a) for a in AL])
ax1.set_yticks(range(len(NC))); ax1.set_yticklabels(["%d" % n for n in NC])
ax1.set_xlabel("target α₁"); ax1.set_ylabel("calibration pool n_cal")
ax1.set_title("attainability: P(certifying λ exists), 24 sharp fields")
for i in range(len(NC)):
    for j in range(len(AL)):
        ax1.text(j, i, f"{M[i,j]:.2f}", ha="center", va="center", fontsize=7.5,
                 color="black")
fig.colorbar(im, ax=ax1, fraction=.046, label="fraction attainable")

ax2.plot(NC, mb, "o-", color="#1f6fb2", lw=1.8, label="mean min CRC bound (n)")
ax2.axhspan(fl[0], fl[2], color="#c0504d", alpha=.15)
ax2.axhline(fl[1], ls="--", color="#c0504d", lw=1.4, label="representation floor R(λ_max) median")
ax2.text(1600, fl[1]-0.0016, "floor 0.049 — pool-independent", fontsize=7.6, color="#a03030")
ax2.axhline(0.03, ls=":", color="#666", lw=1, label="α₁=0.03 (headline)")
ax2.set_xscale("log", base=2); ax2.set_xticks(NC); ax2.set_xticklabels([str(n) for n in NC])
ax2.set_xlabel("calibration pool n_cal"); ax2.set_ylabel("min CRC bound")
ax2.set_title("bound plateaus at the floor: bigger pool cannot help")
ax2.grid(alpha=.3); ax2.legend(fontsize=7.4, frameon=False, loc="center right")
fig.suptitle("Fig. 8 — α₁ attainability vs (pool, target): the representation floor binds, not pool size (r6_summary.json)", fontsize=10)
fig.tight_layout(rect=[0, 0, 1, 0.92])
fig.savefig(OUT, bbox_inches="tight")
fig.savefig(OUT.replace(chr(46)+"png", ".svg"), bbox_inches="tight")
print("WROTE", OUT, os.path.getsize(OUT))
