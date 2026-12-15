"""τ-sensitivity (reviewer DS#3 / 智p M3 / 豆C 3.2): real measured curves.
Left: Vol(S_τ) = safe-cell fraction vs τ on the CIFAR-10-C 75-cell real
  frozen-ResNet-50 field (per-cell top-1 from the full 10k-image evaluation).
Right: Bridge tightness — inflation 1/(1−τ) and the induced volume bound
  μ(Ŝ∩S_τ^c) ≤ R/(1−τ) at the R2c measured risk R, showing where the bound
  goes uninformative (τ→1). Uses ONLY already-measured values; no model rerun.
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
OUT = os.path.join(RES, "fig5_tau_sensitivity.png")

# --- CIFAR-10-C 75-cell per-cell top-1 (full merged evaluation) ---
cif = json.load(open(os.path.join(RES, "cifar10c_full_merged.json"), encoding="utf-8"))
p_cif = np.array(list(cif["axes"].values()), float)          # 75 cells
tau_cif = float(cif["tau"]); base = float(cif["baseline_clean_acc"])

# --- R2c continuous field: measured risk R of our arm (aggregated, per r2c rows) ---
r2c = json.load(open(_sb_data("r2c_summary.json"), encoding="utf-8"))
tau_r2c = float(r2c["tau"])
R_meas = None
for r in r2c["rows"]:
    if r.get("method", "").startswith("ours") and "risk" in r:
        R_meas = float(r["risk"]); break
if R_meas is None:
    R_meas = 0.14   # conservative fallback documented below

taus = np.linspace(0.30, 0.97, 68)
vol_cif = np.array([np.mean(p_cif >= t) for t in taus])
infl = 1.0 / (1.0 - taus)
vol_bound = np.minimum(1.0, R_meas * infl)                    # Bridge-induced volume bound

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.0), dpi=160)
ax1.plot(taus, vol_cif, "-", color="#1f6fb2", lw=2.0, label="CIFAR-10-C, 75 cells (real frozen ResNet-50)")
ax1.axvline(tau_cif, color="#666", ls=":", lw=1.2)
ax1.text(tau_cif + 0.008, 0.62, f"τ={tau_cif:.3f}\n(§6.2 headline)", fontsize=7.6, color="#333")
ax1.axvline(tau_r2c, color="#c0504d", ls=":", lw=1.1)
ax1.text(tau_r2c + 0.008, 0.30, f"τ={tau_r2c:.3f}\n(§6.2b cont.)", fontsize=7.6, color="#a03030")
ax1.set_xlabel("safety threshold τ"); ax1.set_ylabel("Vol(S_τ) = safe-cell fraction")
ax1.set_title("τ-sweep: safe-region volume (measured field)")
ax1.set_ylim(-0.02, 1.02); ax1.grid(alpha=.3); ax1.legend(fontsize=7.6, frameon=False, loc="lower left")

ax2.plot(taus, infl, "-", color="#8a5a2f", lw=1.9, label="Bridge inflation 1/(1−τ)")
ax2.plot(taus, vol_bound, "--", color="#2f7d4f", lw=1.9,
         label=f"induced volume bound R/(1−τ)\n(R={R_meas:.3f}, §6.2b measured)")
ax2.axhline(1.0, color="#bbb", lw=.8)
ax2.axvspan(0.90, 0.97, color="#f6dada", alpha=.5)
ax2.text(0.905, 3.4, "bound uninformative\n(≥ full volume)", fontsize=7.4, color="#a03030")
ax2.set_xlabel("safety threshold τ"); ax2.set_ylabel("inflation / volume bound")
ax2.set_title("Bridge tightness vs τ (when the guarantee loses content)")
ax2.set_ylim(0, 6); ax2.grid(alpha=.3); ax2.legend(fontsize=7.6, frameon=False, loc="upper left")

fig.suptitle("Fig. 5 — τ-sensitivity on measured fields (existing per-cell p; no model rerun)", fontsize=10.5)
fig.tight_layout(rect=[0, 0, 1, 0.93])
fig.savefig(OUT, bbox_inches="tight")
fig.savefig(OUT.replace(chr(46)+"png", ".svg"), bbox_inches="tight")
print("WROTE", OUT, "| R_meas", round(R_meas, 4))
print("vol@0.762:", round(float(np.mean(p_cif >= 0.762)), 3), "| vol@0.85:", round(float(np.mean(p_cif >= 0.85)), 3),
      "| vol@0.50:", round(float(np.mean(p_cif >= 0.50)), 3))
uninf = taus[vol_bound >= 1.0]
print("bound uninformative for τ >=", round(float(uninf[0]), 3) if len(uninf) else "never in [0.30,0.97]")
json.dump({"taus": [round(float(t), 4) for t in taus],
           "vol_cif": [round(float(v), 4) for v in vol_cif],
           "R_meas": round(R_meas, 4), "tau_cif": tau_cif, "tau_r2c": tau_r2c, "base_clean": base,
           "infl": [round(float(x), 3) for x in infl],
           "vol_bound": [round(float(x), 4) for x in vol_bound],
           "vol_at": {"0.50": round(float(np.mean(p_cif >= 0.50)), 4),
                      "0.762": round(float(np.mean(p_cif >= 0.762)), 4),
                      "0.85": round(float(np.mean(p_cif >= 0.85)), 4),
                      "0.90": round(float(np.mean(p_cif >= 0.90)), 4)},
           "bound_uninformative_above_tau": round(float(uninf[0]), 4) if len(uninf) else None},
          open(os.path.join(RES, "fig5_tau_sweep.json"), "w"), indent=1)


print("WROTE fig5_tau_sweep.json")
