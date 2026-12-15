"""R6 (reviewers DS#1 / 智p M3 remaining item): n_cal vs 1/alpha1 attainability
curves on the synthetic sharp-field channel — upgrading the v1.2 single-point
finding (84/100 unattainable at n_cal=600, alpha1=0.03) into a full measured
curve, and separating the two obstructions with oracle-side floors:

  representation floor  R(lambda_max)  — n-independent; alpha1 below it is
    unattainable at ANY pool size (saturated erosion family)
  calibration floor     ~1/(n_cal+1)   — shrinks with pool size

For each of 24 independent d=2 sharp fields: one budgeted leaf search (B=2000),
a pre-drawn nested calibration pool (prefixes at n in {150,300,600,1200,2400}),
CRC bound (n*R_tilde + 1)/(n+1) over the erosion family at every
alpha1 in {0.01,0.02,0.03,0.05,0.10,0.20}; attainable = exists certifying lambda.
Realized false-safe volume / predicted volume / Dice on the 64^2 oracle grid at
the selected lambda quantify the quality cost of attainability.
Ties to r1: attainability at (n=600, a=0.03) should reproduce ~16%.
"""
import csv, json, os, sys
import numpy as np
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fields import PerforatedRidgeField, grid_field
from search import run_search, classifier

TAU = 0.5
B = 2000
NCALS = (150, 300, 600, 1200, 2400)
ALPHAS = (0.01, 0.02, 0.03, 0.05, 0.10, 0.20)
LAMS = np.array([0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0])
NSEED = 24
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.normpath(os.path.join(HERE, "..", "..", "04_结果分析", "synthetic"))


def one(seed):
    rng = np.random.default_rng(7000 + seed)
    field = PerforatedRidgeField(d=2, seed=seed, sharp=True)
    lv, _ = run_search(field, B, rng)
    fn = classifier(lv, TAU)
    Fbig = rng.uniform(size=(NCALS[-1], 2))
    pbig = field.p(Fbig)
    Zbig = (rng.uniform(size=NCALS[-1]) < pbig).astype(float)
    G = grid_field(2, 64)
    pk = field.p(G)
    true = pk >= TAU
    q = {}
    for lam in LAMS:
        pred = fn(G, lam)
        q[float(lam)] = dict(R_orac=float(np.mean(pred * (1 - pk))),
                             fs=float(np.mean(pred & (pk < TAU))),
                             vol=float(pred.mean()),
                             dice=float(2 * (pred & true).sum() / max(1e-9, pred.sum() + true.sum())))
    floor = q[float(LAMS[-1])]["R_orac"]
    rows = []
    for n in NCALS:
        F, Z = Fbig[:n], Zbig[:n]
        rr = np.array([float(np.mean(fn(F, lam) * (1 - Z))) for lam in LAMS])
        bound = (n * rr + 1.0) / (n + 1.0)
        for a in ALPHAS:
            idx = np.where(bound <= a)[0]
            if len(idx):
                j = int(idx[0]); attain = 1
            else:
                j = len(LAMS) - 1; attain = 0
            lamv = float(LAMS[j])
            g = q[lamv]
            rows.append(dict(seed=seed, n_cal=n, alpha1=a, attainable=attain,
                             lam=lamv, min_bound=float(bound.min()), floor=round(floor, 5),
                             R_orac=g["R_orac"], realized_false_safe=g["fs"],
                             realized_vol=g["vol"], dice=g["dice"],
                             empty_set=int(g["vol"] <= 1e-6)))
    return rows


def main():
    with Pool(8) as pool:
        res = pool.map(one, range(NSEED))
    rows = [r for chunk in res for r in chunk]
    os.makedirs(OUT, exist_ok=True)
    keys = sorted(set(rows[0].keys()))
    with open(os.path.join(OUT, "r6_attainability.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)
    attain = {}; qual = {}
    for n in NCALS:
        for a in ALPHAS:
            sub = [r for r in rows if r["n_cal"] == n and r["alpha1"] == a]
            attain[f"n{n}_a{a}"] = round(sum(r["attainable"] for r in sub) / len(sub), 3)
            s = [r for r in sub if r["attainable"]]
            if s:
                qual[f"n{n}_a{a}"] = dict(dice_mean=round(float(np.mean([r["dice"] for r in s])), 3),
                                          vol_mean=round(float(np.mean([r["realized_vol"] for r in s])), 3),
                                          fs_mean=round(float(np.mean([r["realized_false_safe"] for r in s])), 4),
                                          lam_mean=round(float(np.mean([r["lam"] for r in s])), 2),
                                          n_pts=len(s))
    fl = np.array(sorted({r["floor"] for r in rows if r["n_cal"] == NCALS[0] and r["alpha1"] == ALPHAS[0]}))
    mb = {n: round(float(np.mean([r["min_bound"] for r in rows if r["n_cal"] == n and r["alpha1"] == ALPHAS[0]])), 4) for n in NCALS}
    summ = {"n_seeds": NSEED, "B": B, "ncals": list(NCALS), "alphas": list(ALPHAS),
            "attainability": attain, "quality_at_operating_points": qual,
            "floor_min_med_max": [round(float(fl.min()), 4), round(float(np.median(fl)), 4), round(float(fl.max()), 4)],
            "mean_min_bound_by_n": mb,
            "tie_check_r1": {"n600_a0.03": attain["n600_a0.03"], "r1_was": 0.16}}
    json.dump(summ, open(os.path.join(OUT, "r6_summary.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
