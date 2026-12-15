"""Fig for Sec 6.2: real frozen ResNet-50 envelope over the CIFAR-10-C factor
space. Reads the merged full-batch JSON (no re-inference) and plots per-family
top-1 vs severity curves with the tau line, marking the non-monotone family
(snow) that seeds the Sec 5.7 falsification discussion.
"""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SRC = os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..",
    "04_结果分析", "cifar10c_full_merged.json"))
OUT = os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..",
    "04_结果分析", "fig6p2_cifar_envelope.png"))

d = json.load(open(SRC, encoding="utf-8"))
axes = d["axes"]
tau = d["tau"]
clean = d["baseline_clean_acc"]
fams = {}
for k, v in axes.items():
    fam, sev = k.rsplit("_", 1)
    fams.setdefault(fam, {})[int(sev.lstrip("s"))] = v
fig, ax = plt.subplots(figsize=(11, 5))
for fam in sorted(fams):
    xs = sorted(fams[fam])
    ys = [fams[fam][s] for s in xs]
    mono = all(ys[i] >= ys[i + 1] - 0.02 for i in range(len(ys) - 1))
    ax.plot(xs, ys, marker="o", lw=1.1,
            color="tab:red" if not mono else None,
            ls="--" if not mono else "-",
            label=f"{fam}{'' if mono else ' (non-monotone)'}" if not mono else fam)
ax.axhline(tau, color="k", ls=":", lw=1.2)
ax.text(5.05, tau, f" τ={tau:.3f}", va="bottom", fontsize=8)
ax.axhline(clean, color="green", ls="-.", lw=0.8, alpha=0.5)
ax.text(1.0, clean, f" clean={clean:.3f}", va="bottom", fontsize=7, color="green")
ax.set_xticks([1, 2, 3, 4, 5])
ax.set_xlabel("corruption severity (1→5)")
ax.set_ylabel("frozen ResNet-50 top-1 accuracy")
ax.set_title("Real frozen-model performance field over CIFAR-10-C factor axes "
             f"(10000 test imgs; {d['monotone_families']}/{d['n_families']} families monotone)")
ax.legend(fontsize=6.5, ncol=3, loc="lower left")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(OUT, dpi=150)
fig.savefig(OUT[:-4]+".svg", dpi=150)
print("WROTE", OUT)
