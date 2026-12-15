"""Fig.1 pipeline figure for the submission (reviewer: 'framework pipeline unclear').
Matplotlib vector PNG, two lanes: (top) the guarantee chain executed per factor
cell; (bottom) the evidence channels and what each certifies. Consistent style
with fig6p2-4."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = r"D:\Nutstore\8. 研究内容\人工智能安全性分析\安全边界确定\04_结果分析\fig1_pipeline.png"

fig, ax = plt.subplots(figsize=(11.2, 6.4), dpi=160)
ax.set_xlim(0, 112)
ax.set_ylim(0, 64)
ax.axis("off")

def box(x, y, w, h, text, fc="#eef3fa", ec="#3a5a86", fs=9.2, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6",
                                fc=fc, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", color="#16283d")

def arrow(x1, y1, x2, y2, label=None, style="-|>", color="#3a5a86", fs=8.2, rad=0.0):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                                 mutation_scale=13, color=color, lw=1.3,
                                 connectionstyle=f"arc3,rad={rad}"))
    if label:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 1.6, label, ha="center",
                fontsize=fs, color="#16283d")

# ---- input stage
box(2, 50, 20, 9, "Frozen model\n(never retrained)\nResNet-50 / YOLOv8n", bold=True)
box(26, 50, 20, 9, "Factor space F\n[0,1]$^d$ + A2 axes\n(+ĝ reparam.)")
box(50, 50, 22, 9, "Performance measure s(f)\naccuracy / AP / IoU\n(oracle on audit grids only)")
arrow(22, 54.5, 26, 54.5)
arrow(46, 54.5, 50, 54.5)

# ---- search core
box(26, 34, 34, 10, "Algorithm 1: budgeted level-set search\nroute A (concentration) / route B (CRC-calibrated)\nobservation budget B, adaptive refinement",
    fc="#e7f3ea", ec="#2f7d4f", bold=True)
arrow(61, 50, 52, 44, "sampled evaluations")
box(2, 34, 18, 10, "calibration pool\nindependent frames\n(CRC for λ*)", fc="#f6efe7", ec="#8a5a2f")
arrow(20, 39, 26, 39)

# ---- outputs
box(66, 34, 20, 10, "envelopes\ninner $\\hat S$ / outer $\\check S$\n+ λ*, confidence")
arrow(60, 39, 66, 39)

# ---- guarantee layer
box(88, 34, 21, 10, "Theorem 1\nE[risk] ≤ α₁\nvolume bridge ≤ R/(1−τ)", fc="#fdeeee", ec="#a03030")
arrow(86, 39, 88, 39)

# ---- translation layer
box(66, 16, 43, 11, "conservative ODD-clause translation (§4.C)\n$\\hat g$ + conformal ε$_g$ band → clause bands → admission of $\\hat S_\\lambda$ image\naudit columns: per-clause failures + $\\varepsilon_{search}/\\varepsilon_g/\\varepsilon_{render}$", fc="#f6efe7", ec="#8a5a2f")
arrow(76, 34, 76, 27)

# ---- evidence channels (bottom lane)
box(2, 2, 24, 9, "synthetic channel (§6.1)\noracle p available\ncertifies the MACHINERY", fc="#eef3fa")
box(29, 2, 24, 9, "CIFAR-10-C (§6.2 + R2)\nreal frozen model, joint\ncorruption envelope search", fc="#eef3fa")
box(56, 2, 24, 9, "runway channel (§6.3–6.5)\ngate-PASS frozen detector,\nenvelope + clause DEMO", fc="#eef3fa")
box(83, 2, 26, 9, "falsification (§5.7/6.4)\ndose–response by search\nconfidence: monotone", fc="#e7f3ea", ec="#2f7d4f")
arrow(14, 11, 14, 34, rad=0.0)
arrow(41, 11, 41, 34)
arrow(68, 11, 68, 16)
arrow(96, 11, 96, 16)
arrow(80, 6.5, 83, 6.5)

ax.text(56, 61.5, "Safety Boundary Search for Frozen Vision Models — framework pipeline (Fig. 1)",
        ha="center", fontsize=12.5, fontweight="bold", color="#16283d")

fig.savefig(OUT, bbox_inches="tight")
fig.savefig(OUT.replace(chr(46)+"png", ".svg"), bbox_inches="tight")
print("WROTE", OUT, os.path.getsize(OUT))
