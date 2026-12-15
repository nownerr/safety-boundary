"""ITER-FLAG-2 diagnostic: re-run the exact 30 batch configs (same seeds/budgets/
rng streams as run_synth.run_one) and record crc_calibrate's chosen lambda plus the
holdout risk at lambda=0. Pure CPU, local D: drive env. Output: JSON list.
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fields import PerforatedRidgeField
from search import run_search, classifier, crc_calibrate

OUT = r"D:\Nutstore\8. 研究内容\人工智能安全性分析\安全边界确定\04_结果分析\synthetic\flag2_diag.json"

def diag_one(d, seed, B, alpha1=0.10, K=600):
    rng = np.random.default_rng(100 * d + seed)
    field = PerforatedRidgeField(d=d, seed=seed)
    lv, rem = run_search(field, B, rng)
    lam, rows = crc_calibrate(field, lv, alpha1, rng, K=K)
    r0 = rows[0]  # (lam=0.0, risk, bound)
    mis0 = float(np.mean(r0[1] > alpha1)) if False else None
    return dict(d=d, seed=seed, B=B, chosen_lambda=lam,
                risk_lam0=float(r0[1]), bound_lam0=float(r0[2]),
                alpha1=alpha1, all_rows=[[float(a), float(b), float(c)] for a, b, c in rows])

def main():
    cfgs = []
    for d in (2, 3):
        for seed in range(5):
            for B in (500, 2000, 8000):
                cfgs.append((d, seed, B))
    out = [diag_one(*c) for c in cfgs]
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    n_zero = sum(1 for r in out if r["chosen_lambda"] == 0.0)
    print("configs:", len(out), "chosen_lambda==0:", n_zero)
    print("risk_lam0 range:", min(r["risk_lam0"] for r in out),
          "max:", max(r["risk_lam0"] for r in out))
    print("WROTE", OUT)

if __name__ == "__main__":
    main()
