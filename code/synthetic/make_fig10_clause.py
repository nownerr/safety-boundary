# -*- coding: utf-8 -*-
"""Fig.10 (new, 2026-11-11): conservative ODD-clause admission on the runway
evidence, visualising the §5.5 clause-translation result that was previously
text/table only. Grid = altitude quartiles (y) x |vertical path-angle
deviation| terciles (x); cell colour = measured holdout failure rate; green
frame + check = ADMITTED clause, grey frame + cross = rejected; annotations =
failure rate, holdout n, Clopper-Pearson 95% interval. Shows the directionality
of Proposition 1: admissions concentrate at low altitude / small deviation, and
failure rate rises monotonically away from that corner. Data: p16_clause_expansion.json
(the n>=30 signable band set). Emits PNG (300 dpi) + SVG + PDF vector."""
import io, json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap

RES = r"D:\Nutstore\8. 研究内容\人工智能安全性分析\安全边界确定\04_结果分析"
d = json.load(io.open(os.path.join(RES, "p16_clause_expansion.json"), encoding="utf-8"))
cl = d["clauses"]

# altitude quartile edges and vpa tercile edges, inferred from the bands
alt_edges = sorted({c["band"][0] for c in cl} | {c["band"][1] for c in cl})
vpa_edges = sorted({c["band"][2] for c in cl} | {c["band"][3] for c in cl})
na, nv = len(alt_edges) - 1, len(vpa_edges) - 1

# index each clause into the grid
cell = {}
for c in cl:
    ai = alt_edges.index(c["band"][0]); vi = vpa_edges.index(c["band"][2])
    cell[(ai, vi)] = c

cmap = LinearSegmentedColormap.from_list("risk", ["#f2f7f2", "#f6d365", "#e07b39", "#b3202c"])
fig, ax = plt.subplots(figsize=(8.4, 7.2), dpi=300)
vmax = max(c["fail_rate"] for c in cl)

for ai in range(na):
    for vi in range(nv):
        c = cell.get((ai, vi))
        if c is None:
            continue
        fr = c["fail_rate"]
        ax.add_patch(Rectangle((vi, ai), 1, 1, facecolor=cmap(fr / vmax),
                               edgecolor="none", zorder=1))
        adm = c["admitted"]
        ax.add_patch(Rectangle((vi, ai), 1, 1, fill=False,
                               edgecolor="#1f7a3d" if adm else "#9aa3ad",
                               lw=3.0 if adm else 1.0, zorder=3))
        cx, cy = vi + 0.5, ai + 0.5
        mark = "\u2713" if adm else "\u2717"
        mcol = "#1f7a3d" if adm else "#7a2027"
        ax.text(cx, cy + 0.27, "%s  %.1f%%" % (mark, fr * 100), ha="center", va="center",
                fontsize=11.5, fontweight="bold", color="#16283d", zorder=4)
        ax.text(cx, cy - 0.02, "n=%d, fails=%d" % (c["n_holdout"], c["fails"]),
                ha="center", va="center", fontsize=8.6, color="#2a3b4d", zorder=4)
        lo, hi = c["CP95"]
        ax.text(cx, cy - 0.27, "CP95 %.1f\u2013%.1f%%" % (lo * 100, hi * 100),
                ha="center", va="center", fontsize=8.0, color="#3a4a5a", zorder=4)

ax.set_xlim(0, nv); ax.set_ylim(0, na)
ax.set_xticks([v + 0.5 for v in range(nv)])
ax.set_xticklabels(["%.2f\u2013%.2f" % (vpa_edges[v], vpa_edges[v + 1]) for v in range(nv)],
                   fontsize=9.5)
ax.set_yticks([a + 0.5 for a in range(na)])
ax.set_yticklabels(["%.0f\u2013%.0f m" % (alt_edges[a], alt_edges[a + 1]) for a in range(na)],
                   fontsize=9.5)
ax.set_xlabel("|vertical path-angle deviation| from anchor (deg)", fontsize=11)
ax.set_ylabel("altitude above runway (m)", fontsize=11)
ax.set_title("Conservative ODD-clause admission on runway evidence\n"
             "green frame + \u2713 = admitted (n\u226529 holdout); colour = measured failure rate; "
             "pooled admitted failure 4/94 = 4.3% (CP 1.2\u201310.5%)",
             fontsize=10.5, fontweight="bold", color="#16283d")
for s in ax.spines.values():
    s.set_visible(False)
ax.tick_params(length=0)

sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, vmax))
sm.set_array([])
cb = fig.colorbar(sm, ax=ax, fraction=0.035, pad=0.03)
cb.set_label("holdout failure rate", fontsize=9.5)
cb.ax.tick_params(labelsize=8.5)

fig.tight_layout()
for ext in ("png", "svg", "pdf"):
    p = os.path.join(RES, "fig10_clause_admission." + ext)
    fig.savefig(p, bbox_inches="tight")
    print("WROTE", p, os.path.getsize(p))
