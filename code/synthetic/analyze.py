"""Budget-quality + guarantee analysis for Sec 5.1.
Reads a batch CSV (default batch2/batch2_results.csv @alpha1=0.03; pass --csv
for the legacy batch_results.csv) and emits a 2-panel figure + summary table:
  left  = budget vs mean boundary Dice (d=2, incl Ours-B2 GP+CRC arm)
  right = per-method VIOLATION RATE = fraction of configs whose false-safe
          fraction (mis) exceeds that config's alpha1 -- the guarantee axis.
The right panel is the load-bearing evidence for the revised Sec 5.1 claim:
uncalibrated baselines (incl GP-UCI, which carries no CRC) violate; Ours-* do
not. Only real CSV numbers are used; nothing is invented.
"""
import argparse, collections, csv, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.normpath(os.path.join(HERE, "..", "..", "04_结果分析", "synthetic"))
METHOD_ORDER = ["uniform_grid", "random", "autoSAFE", "GP-UCI",
                "Ours-A", "Ours-B(CRC)", "Ours-B2(GP+CRC)"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=os.path.join(RES, "batch2", "batch2_results.csv"))
    ap.add_argument("--tag", default="batch2")
    args = ap.parse_args()
    with open(args.csv, encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if not r.get("error")]
    d2 = [r for r in rows if r.get("d") == "2"]
    d3 = [r for r in rows if r.get("d") == "3"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))

    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in d2:
        by[r["method"]][int(r["B"])].append(float(r["dice"]))
    Bs = sorted({int(r["B"]) for r in d2})
    for m in METHOD_ORDER:
        if m not in by:
            continue
        pts = [(B, np.mean(by[m][B])) for B in Bs if by[m].get(B)]
        if pts:
            ax1.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", label=m)
    ax1.set_xscale("log"); ax1.set_xlabel("budget B (Bernoulli samples)")
    ax1.set_ylabel("boundary Dice (mean over seeds, d=2)")
    ax1.legend(fontsize=7); ax1.grid(alpha=0.3)
    ax1.set_title("efficiency axis (Dice)")

    viol = collections.defaultdict(lambda: [0, 0])
    worst = collections.defaultdict(list)
    for r in d2 + d3:
        a1 = float(r["alpha1"]); mis = float(r["mis"])
        viol[r["method"]][1] += 1
        if mis > a1:
            viol[r["method"]][0] += 1
        worst[r["method"]].append(mis - a1)
    names = [m for m in METHOD_ORDER if m in viol]
    rates = [viol[m][0] / max(1, viol[m][1]) for m in names]
    ax2.bar(range(len(names)), rates, color=["tab:red" if rr > 0 else "tab:green" for rr in rates])
    for i, m in enumerate(names):
        ax2.text(i, rates[i] + 0.01, f"{viol[m][0]}/{viol[m][1]}", ha="center", fontsize=8)
    ax2.set_xticks(range(len(names)))
    ax2.set_xticklabels(names, rotation=30, ha="right", fontsize=8)
    ax2.set_ylabel("configs violating guarantee")
    ax2.set_title("guarantee axis: mis>alpha1 rate")
    fig.tight_layout()
    p1 = os.path.join(RES, f"fig5p1_{args.tag}.png"); fig.savefig(p1, dpi=160); fig.savefig(p1[:-4]+".svg", dpi=160)

    with open(os.path.join(RES, f"table5p1_{args.tag}.md"), "w", encoding="utf-8") as fh:
        a1s = sorted({r["alpha1"] for r in rows})
        fh.write(f"# Sec 5.1 {args.tag} summary (alpha1={','.join(a1s)}; d=2/3)\n\n")
        fh.write("| method | Dice@maxB(d2) | viol (mis>alpha1) | worst margin |\n|---|---|---|---|\n")
        maxB = max(Bs) if Bs else 0
        for m in names:
            dice = np.mean(by[m][maxB]) if by[m].get(maxB) else float("nan")
            fh.write(f"| {m} | {dice:.3f} | {viol[m][0]}/{viol[m][1]} | {max(worst[m]):+.3f} |\n")
    print("WROTE", p1, "and table5p1_" + args.tag + ".md")


if __name__ == "__main__":
    main()
