"""Batch v2: sharp fields + alpha1=0.03 -> differentiate guarantee axis."""
import os, csv, run_synth
OUT2 = os.path.join(run_synth.OUT, "batch2")
os.makedirs(OUT2, exist_ok=True)
allrows = []
for d in (2, 3):
    for seed in range(5):
        for B in (500, 2000, 8000):
            rs = run_synth.run_one(d, seed, B, alpha1=0.03, sharp=True)
            for r in rs: r["sharp"] = True
            allrows.extend(rs)
            line = " | ".join(f"{r['method']}:{round(r['dice'],3)}" for r in rs if not r.get('error'))
            print(f"[d={d} s={seed} B={B}] {line}", flush=True)
keys = sorted({k for r in allrows for k in r})
p = os.path.join(OUT2, "batch2_results.csv")
with open(p, "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(allrows)
print("WROTE", p)
