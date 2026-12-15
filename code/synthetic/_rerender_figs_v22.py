# -*- coding: utf-8 -*-
"""Re-render the five submission figures whose effective resolution fell below
Journal 300 dpi hard floor (fig3/4/5/8/9 at 0.88*textwidth=5.72in embedding).

Approach: do NOT edit each plotting script's layout logic. Instead monkeypatch
Figure.savefig so every dpi (explicit or from rcParams) is lifted to >= MIN_DPI,
then execute each script unchanged via runpy. Originals are backed up in
04_结果分析/_fig_backup_v21dpi/ before this run. figsize is untouched, so only
pixel density increases; layout/annotations are identical."""
import os, runpy, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MIN_DPI = 320
plt.rcParams["savefig.dpi"] = MIN_DPI

_orig_savefig = matplotlib.figure.Figure.savefig
def savefig(self, fname, *a, **kw):
    d = kw.get("dpi", None)
    if d is None or (isinstance(d, (int, float)) and d < MIN_DPI):
        kw["dpi"] = MIN_DPI
    return _orig_savefig(self, fname, *a, **kw)
matplotlib.figure.Figure.savefig = savefig

CODE = r"D:\Nutstore\8. 研究内容\人工智能安全性分析\安全边界确定\03_实验代码\synthetic"
# (script, output png relative to 04_结果分析)
TARGETS = [
    ("plot_cifar_envelope.py", "fig6p2_cifar_envelope.png"),   # fig3
    ("make_fig6b.py",          "fig6b_budget_quality_real.png"),# fig4
    ("make_fig5_tau.py",       "fig5_tau_sensitivity.png"),     # fig5
    ("make_fig8.py",           r"synthetic\fig8_attainability.png"),  # fig8
    ("make_fig9_cocop.py",     "fig9_cocop_field.png"),         # fig9
]
RES = r"D:\Nutstore\8. 研究内容\人工智能安全性分析\安全边界确定\04_结果分析"

from PIL import Image
for script, rel in TARGETS:
    path = os.path.join(CODE, script)
    print("\n=== %s ===" % script)
    runpy.run_path(path, run_name="__main__")
    outp = os.path.join(RES, rel)
    if os.path.exists(outp):
        im = Image.open(outp)
        eff = im.width / 5.72
        print("  -> %s : %dx%d px, 有效 %.0f dpi %s"
              % (rel, im.width, im.height, eff, "OK" if eff >= 300 else "*** 仍不足 ***"))
    else:
        print("  -> *** 未产出 %s ***" % outp)
