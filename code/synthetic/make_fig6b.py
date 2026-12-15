"""Fig.6b: budget-quality curves on REAL CIFAR joint-corruption evidence (R2c sweep)."""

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
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RAW = _sb_data("r2c_summary.json")
OUT = r"D:\Nutstore\8. 研究内容\人工智能安全性分析\安全边界确定\04_结果分析\fig6b_budget_quality_real.png"

d = json.load(open(RAW, encoding="utf-8"))
sw = d["sweep"]
budgets = sorted({r["budget"] for r in sw})
series = {}
for r in sw:
    key = r["method"].split("@")[0]
    series.setdefault(key, {})[r["budget"]] = (r["dice"], r["false_safe"], r["vol"])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.1), dpi=160)
styles = {"oursA": ("#1f6fb2", "o", "ours route A (uncal.)"),
          "oursB": ("#1f6fb2", "s--", "ours route B (CRC@lam=3, uncert.)"),
          "grid": ("#c0504d", "^", "uniform grid"),
          "random": ("#6aa84f", "v", "random")}
for key, (col, mk, lab) in styles.items():
    if key not in series:
        continue
    bs = sorted(series[key])
    ax1.plot(bs, [series[key][b][0] for b in bs], mk, color=col, label=lab, lw=1.5 if "--" not in mk else 1.2)
    ax2.plot(bs, [series[key][b][1] for b in bs], mk, color=col, lw=1.5 if "--" not in mk else 1.2, label=lab)
ax1.set_xlabel("observation budget B (distinct factor points, 50 frames each)")
ax1.set_ylabel("boundary Dice (eval cells)")
ax1.set_title("real-model envelope quality vs budget")
ax2.set_xlabel("observation budget B")
ax2.set_ylabel("false-safe mass")
ax2.set_title("uncalibrated arms over-claim; mass grows with B")
for ax in (ax1, ax2):
    ax.grid(alpha=.3)
    ax.legend(fontsize=7.5, frameon=False)
ax1.set_ylim(0.55, 0.95)
fig.suptitle("Fig. 6b — budget–quality on real frozen ResNet-50 (continuous 3-axis CIFAR-C field, R2c)",
             fontsize=10.5)


fig.tight_layout(rect=[0, 0, 1, 0.94])
fig.savefig(OUT)
fig.savefig(OUT.replace(chr(46)+"png", ".svg"))
print("WROTE", OUT)
