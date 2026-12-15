# -*- coding: utf-8 -*-
"""Fig.1 pipeline figure v2 (2026-11-10, user: 'some text overflows the boxes').
Auto-fits every box to its measured text extent (renderer-measured, no manual
guessing), then emits: PNG (300 dpi, meets full-page width), SVG, PDF
(vector, embedded in the submission build) and an editable draw.io file.
Editor for the editable asset: draw.io / diagrams.net (desktop or web); the
SVG also opens in Inkscape/Illustrator. vsdx remains blocked by the python
vsdx library defect (ledger D22) — drawio is the guaranteed editable path."""
import io, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

RES = r"D:\Nutstore\8. 研究内容\人工智能安全性分析\安全边界确定\04_结果分析"
XMAX, YMAX = 112.0, 64.0
fig, ax = plt.subplots(figsize=(11.2, 6.4), dpi=300)
ax.set_xlim(0, XMAX); ax.set_ylim(0, YMAX); ax.axis("off")
fig.canvas.draw()
REND = fig.canvas.get_renderer()
U_PER_PT = XMAX / (fig.get_figwidth() * 72.0)   # data units per typographic point

def box(cx, cy, text, fc="#eef3fa", ec="#3a5a86", fs=9.2, bold=False, min_w=8.0):
    # draw text FIRST, measure its ACTUAL rendered extent in data units,
    # then size the box around that measurement (guaranteed fit)
    t = ax.text(cx, cy, text, ha="center", va="center", fontsize=fs,
                fontweight="bold" if bold else "normal", color="#16283d", zorder=2)
    fig.canvas.draw()
    bb = t.get_window_extent(REND).transformed(ax.transData.inverted())
    w = max(min_w, bb.width + 3.4)
    h = bb.height + 2.6
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                                boxstyle="round,pad=0.0", fc=fc, ec=ec,
                                lw=1.2, zorder=1))
    return dict(cx=cx, cy=cy, w=w, h=h)

def arrow(a, b, label=None, rad=0.0, lx=0.0, ly=1.6):
    x1 = a["cx"] + a["w"] / 2 if b["cx"] > a["cx"] else a["cx"] - a["w"] / 2
    y1 = a["cy"] if abs(b["cy"] - a["cy"]) < 1 else a["cy"] - a["h"] / 2
    x2 = b["cx"] - b["w"] / 2 if b["cx"] > a["cx"] else b["cx"] + b["w"] / 2
    y2 = b["cy"] if abs(b["cy"] - a["cy"]) < 1 else b["cy"] + b["h"] / 2
    if abs(b["cy"] - a["cy"]) >= 1:      # vertical/diagonal: use centers' edges
        x1, x2 = (a["cx"], b["cx"])
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                 mutation_scale=13, color="#3a5a86", lw=1.3,
                                 connectionstyle=f"arc3,rad={rad}", zorder=0))
    if label:
        ax.text((x1 + x2) / 2 + lx, (y1 + y2) / 2 + ly, label, ha="center",
                fontsize=8.2, color="#16283d")

# ---- input stage
n0 = box(13, 56, "Frozen model\n(never retrained)\nResNet-50 / YOLOv8n", bold=True)
n1 = box(39, 56, "Factor space F\n[0,1]$^d$ + A2 axes\n(+\u011d reparam.)")
n2 = box(66, 56, "Performance measure s(f)\naccuracy / AP / IoU\n(oracle on audit grids only)")
# ---- search core
n3 = box(43.5, 38, "Algorithm 1: budgeted level-set search\nroute A (concentration) / route B (CRC-calibrated)\nobservation budget B, adaptive refinement",
         fc="#e7f3ea", ec="#2f7d4f", bold=True)
n4 = box(10, 38, "calibration pool\nindependent frames\n(CRC for \u03bb*)", fc="#f6efe7", ec="#8a5a2f")
n5 = box(80.5, 38, "envelopes\ninner $\hat S$ / outer $\check S$\n+ \u03bb*, confidence")
n6 = box(102, 38, "Theorem 1\nE[risk] \u2264 \u03b1\u2081\nvolume bridge \u2264 R/(1\u2212\u03c4)",
         fc="#fdeeee", ec="#a03030")
# ---- translation layer
n7 = box(85, 19, "conservative ODD-clause translation (\u00a74.C)\n$\hat g$ + conformal \u03b5$_g$ band \u2192 clause bands\n\u2192 admission of $\hat S_\\lambda$ image\naudit columns: failures + $\u03b5_{search}/\u03b5_g/\u03b5_{render}$",
         fc="#f6efe7", ec="#8a5a2f", fs=8.6)
# ---- evidence channels
b0 = box(13, 4.5, "synthetic channel (\u00a76.1)\noracle p available\ncertifies the MACHINERY")
b1 = box(42, 4.5, "CIFAR-10-C (\u00a76.2 + R2)\nreal frozen model, joint\ncorruption envelope search")
b2 = box(72.5, 4.5, "runway channel (\u00a76.3\u20136.5)\ngate-PASS frozen detector,\nenvelope + clause DEMO")
b3 = box(100, 4.5, "falsification (\u00a75.7/6.4)\ndose\u2013response by search\nconfidence: monotone",
         fc="#e7f3ea", ec="#2f7d4f")

arrow(n0, n1); arrow(n1, n2)
arrow(n2, n3, label="sampled evaluations", rad=-0.25, lx=4, ly=0)
arrow(n4, n3); arrow(n3, n5); arrow(n5, n6)
arrow(n5, n7); arrow(n2, n3, rad=0.0) if False else None
arrow(b0, n3); arrow(b1, n3); arrow(b2, n7); arrow(b3, n7); arrow(b2, b3)
ax.annotate("", xy=(n6["cx"] - n6["w"]/2, n6["cy"] - n6["h"]/2 - 0.5),
            xytext=(n7["cx"] + n7["w"]/2 - 4, n7["cy"] + n7["h"]/2 + 0.5),
            arrowprops=dict(arrowstyle="-|>", color="#a03030", lw=1.1,
                            connectionstyle="arc3,rad=0.2"), zorder=0)

ax.text(56, 62.5, "Safety Boundary Search for Frozen Vision Models \u2014 framework pipeline (Fig. 1)",
        ha="center", fontsize=12.5, fontweight="bold", color="#16283d")

for ext in ("png", "svg", "pdf"):
    p = os.path.join(RES, "fig1_pipeline." + ext)
    fig.savefig(p, bbox_inches="tight")
    print("WROTE", p, os.path.getsize(p))

# ---- editable draw.io (10 data units = 1 inch; page margin 0.3in)
def esc(s):
    return (s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
             .replace("\n", "&lt;br&gt;"))
NODES = [n0, n1, n2, n3, n4, n5, n6, n7, b0, b1, b2, b3]
TEXTS = [
    "Frozen model\n(never retrained)\nResNet-50 / YOLOv8n",
    "Factor space F\n[0,1]^d + A2 axes\n(+g reparam.)",
    "Performance measure s(f)\naccuracy / AP / IoU\n(oracle on audit grids only)",
    "Algorithm 1: budgeted level-set search\nroute A (concentration) / route B (CRC-calibrated)\nobservation budget B, adaptive refinement",
    "calibration pool\nindependent frames\n(CRC for \u03bb*)",
    "envelopes\ninner S / outer S-check\n+ \u03bb*, confidence",
    "Theorem 1\nE[risk] \u2264 \u03b11\nvolume bridge \u2264 R/(1\u2212\u03c4)",
    "conservative ODD-clause translation (\u00a74.C)\ng + conformal \u03b5g band \u2192 clause bands\n\u2192 admission of S-image\naudit columns: failures + \u03b5search/\u03b5g/\u03b5render",
    "synthetic channel (\u00a76.1)\noracle p available\ncertifies the MACHINERY",
    "CIFAR-10-C (\u00a76.2 + R2)\nreal frozen model, joint\ncorruption envelope search",
    "runway channel (\u00a76.3-6.5)\ngate-PASS frozen detector,\nenvelope + clause DEMO",
    "falsification (\u00a75.7/6.4)\ndose-response by search\nconfidence: monotone"]
cells = []
for i, (nd, txt) in enumerate(zip(NODES, TEXTS)):
    x = (nd["cx"] - nd["w"] / 2) * 7.2 + 21.6
    y = (YMAX - nd["cy"] - nd["h"] / 2) * 7.2 + 21.6
    w, h = nd["w"] * 7.2, nd["h"] * 7.2
    style = ("rounded=1;whiteSpace=wrap;html=1;fillColor=#eef3fa;strokeColor=#3a5a86;"
             if i != 3 and i != 11 else
             "rounded=1;whiteSpace=wrap;html=1;fillColor=#e7f3ea;strokeColor=#2f7d4f;")
    if i in (4, 7): style = "rounded=1;whiteSpace=wrap;html=1;fillColor=#f6efe7;strokeColor=#8a5a2f;"
    if i == 6: style = "rounded=1;whiteSpace=wrap;html=1;fillColor=#fdeeee;strokeColor=#a03030;"
    cells.append('<mxCell id="n%d" value="%s" style="%s" vertex="1" parent="1">'
                 '<mxGeometry x="%.1f" y="%.1f" width="%.1f" height="%.1f" as="geometry"/></mxCell>'
                 % (i, esc(txt), style, x, y, w, h))
EDGES = [(0,1),(1,2),(2,3),(4,3),(3,5),(5,6),(5,7),(8,3),(9,3),(10,7),(11,7),(10,11)]
for a, (s, t) in enumerate(EDGES):
    cells.append('<mxCell id="e%d" style="endArrow=classic;html=1;strokeColor=#3a5a86;" '
                 'edge="1" parent="1" source="n%d" target="n%d"><mxGeometry relative="1" as="geometry"/></mxCell>'
                 % (a, s, t))
xml = ('<mxfile host="app.diagrams.net"><diagram id="pipeline" name="Pipeline">'
       '<mxGraphModel dx="900" dy="650" grid="1" pageWidth="850" pageHeight="520">'
       '<root><mxCell id="0"/><mxCell id="1" parent="0"/>'
       + "".join(cells) + "</root></mxGraphModel></diagram></mxfile>")
dp = os.path.join(RES, "fig1_pipeline.drawio")
io.open(dp, "w", encoding="utf-8").write(xml)
print("WROTE", dp, os.path.getsize(dp))
