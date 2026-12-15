"""Sec 5.1 driver (smoke or batch). Run:
  D:/LabEnv/sb/Scripts/python.exe run_synth.py --quick       (smoke)
  D:/LabEnv/sb/Scripts/python.exe run_synth.py               (P2 batch -> CSV+PNG)
"""
import argparse, itertools, os, sys, time
import numpy as np
from fields import PerforatedRidgeField, grid_field
from search import run_search, classifier, crc_calibrate, gp_smooth_classifier, crc_calibrate_gp
import baselines
from metrics import dice, hausdorff_from_grid, miscoverage

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.normpath(os.path.join(HERE, "..", "..", "04_结果分析", "synthetic"))


def evaluate(name, field, fn, lam, G, pk):
    pred = fn(G, lam)
    true = pk >= field.tau
    return dict(method=name, lam=lam, dice=dice(pred, true),
                haus=hausdorff_from_grid(pred, true, G),
                mis=miscoverage(pred, pk, field.tau),
                vol=float(np.mean(true)), vol_pred=float(np.mean(pred)))


def run_one(d, seed, B, alpha1=0.10, K=600, sharp=False):
    rng = np.random.default_rng(100 * d + seed)
    field = PerforatedRidgeField(d=d, seed=seed, sharp=sharp)
    nres = 64 if d == 2 else 40
    G = grid_field(d, nres); pk = field.p(G)
    rows = []
    t0 = time.time()
    for name, f in [("uniform_grid", baselines.uniform_grid), ("random", baselines.random_search),
                    ("autoSAFE", baselines.autosafe)]:
        try:
            fn, _ = f(field, B, rng)
            rows.append(evaluate(name, field, fn, 0.0, G, pk))
        except Exception as e:
            rows.append(dict(method=name, error=str(e)[:120]))
    if d != 3:  # GP keeps it simple in 2d for smoke
        try:
            fn, _ = baselines.gpuci(field, B, rng)
            rows.append(evaluate("GP-UCI", field, fn, 0.0, G, pk))
        except Exception as e:
            rows.append(dict(method="GP-UCI", error=str(e)[:120]))
    lv, rem = run_search(field, B, rng)
    fnA = classifier(lv, field.tau)
    rows.append(evaluate("Ours-A", field, fnA, 0.0, G, pk))
    lam, _ = crc_calibrate(field, lv, alpha1, rng, K=K)
    rows.append(evaluate("Ours-B(CRC)", field, fnA, lam, G, pk))
    try:
        fnB2 = gp_smooth_classifier(lv, field.tau, rng)
        lam2, _ = crc_calibrate_gp(field, lv, alpha1, rng, fnB2, K=1500)
        rows.append(evaluate("Ours-B2(GP+CRC)", field, fnB2, lam2, G, pk))
    except Exception as e:
        rows.append(dict(method="Ours-B2(GP+CRC)", error=str(e)[:120]))
    for r in rows:
        r.update(d=d, seed=seed, B=B, alpha1=alpha1, secs=round(time.time() - t0, 1))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.quick:
        cfgs = [(2, 0, 400)]
    else:
        cfgs = [(d, s, B) for d in (2, 3) for s in range(5) for B in (500, 2000, 8000)]
    os.makedirs(OUT, exist_ok=True)
    allrows = []
    for d, s, B in cfgs:
        rs = run_one(d, s, B)
        allrows.extend(rs)
        print(f"[d={d} seed={s} B={B}] " + " | ".join(
            f"{r['method']}:{r.get('dice', 'err') if isinstance(r.get('dice', ''), str) else round(r['dice'], 3)}"
            for r in rs), flush=True)
    import csv
    keys = sorted({k for r in allrows for k in r})
    path = os.path.join(OUT, "smoke.csv" if args.quick else "batch_results.csv")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        wtr = csv.DictWriter(fh, fieldnames=keys); wtr.writeheader(); wtr.writerows(allrows)
    print("WROTE", path)


if __name__ == "__main__":
    main()
