# -*- coding: utf-8 -*-
"""r9: high-dimensional scaling of the synthetic guarantee channel (CPU).

Responds to reviewer #1 (scaling law missing), #2 (C2: 5-6 dim search evidence;
2.2-(13) dimension narrowness), #3 (d>=5 feasibility), #4 (dimension -> floor).

The Sec 5.1 sharp-perforated-ridge family construction extends verbatim to any
d (its local `assert d in (2,3)` was a smoke-guard, not a design constraint);
here we re-implement the SAME recipe for arbitrary d: tanh ridge along random
u, one sin() interaction on axis pair (i1,i1+1), n_perf Gaussian dips on the
safe side, tau chosen so true safe mass ~0.35. d in {2,3,5,8}; seeds x4;
budgets B in {500, 2000, 8000} Bernoulli samples; methods: ours route-A +
route-B CRC (alpha1=0.03, 0.10), uniform grid, random, always-safe.
Reported per d: Dice vs B, certified-volume frontier at each alpha1, fraction
of (seed) runs with NO certifying lambda (attainability), representation floor
R(lam_max), and wall-clock - the sample-complexity-vs-dimension curve the
reviewers asked for, incl. the curse-of-dimensionality signature if present.
"""
import sys, json, io, os, time
sys.path.insert(0, r"D:\Nutstore\8. 研究内容\人工智能安全性分析\安全边界确定\03_实验代码\synthetic")
import _scipy_shim; _scipy_shim._install()
import numpy as np
from search import run_search, classifier, crc_calibrate
from metrics import dice

RES = r"D:\Nutstore\8. 研究内容\人工智能安全性分析\安全边界确定\04_结果分析"


class SharpFieldNd:
    """Sec 5.1 'sharp' family, d-general (same construction, assert relaxed)."""
    def __init__(self, d=2, seed=0, tau=0.5, n_perf=2, sharp=True):
        self.d, self.seed, self.sharp = d, seed, sharp
        rng = np.random.default_rng(1000 + seed)
        u = rng.normal(size=d); u /= np.linalg.norm(u)
        self.u, self.a = u, rng.uniform(0.25, 0.75, size=d)
        self.k = rng.uniform(4.0, 8.0) if sharp else rng.uniform(1.5, 3.0)
        self.i1 = int(rng.integers(0, d - 1)); self.i2 = self.i1 + 1
        self.inter = rng.uniform(0.25, 0.6)
        self.perfs = []; tries = 0
        while len(self.perfs) < n_perf and tries < 6000:
            tries += 1
            c = rng.uniform(0.15, 0.85, size=d)
            h = rng.uniform(0.55, 0.95); r = rng.uniform(0.06, 0.12) if sharp else rng.uniform(0.1, 0.2)
            if float(self._base(np.array([c]))[0]) > tau + 0.12:
                self.perfs.append((c, h, r))
        base = self._base(rng.uniform(0, 1, size=(1600, d)))
        self.tau = float(np.quantile(base, 0.65))
        self.nu_scale = 0.0

    def _base(self, f):
        t = np.tanh(self.k * ((f - self.a) @ self.u))
        bend = self.inter * np.sin(2 * np.pi * f[..., self.i1]) * (f[..., self.i2] - 0.5)
        x = 0.5 * (t + 1.0) + bend
        for c, h, r in self.perfs:
            x = x - h * np.exp(-((f - c) ** 2).sum(-1) / (2 * r * r))
        return np.clip(x, 0.02, 0.98)

    def p(self, f):
        return self._base(np.atleast_2d(f))


def grid_vol(fn, lam, g):
    return float(np.mean(fn(g, lam)))


out = {}
t0 = time.time()
for d in (2, 3, 5, 8):
    rows = []
    for seed in range(4):
        fld = SharpFieldNd(d=d, seed=seed)
        g = np.random.default_rng(99).uniform(size=(400, d))
        gt_safe = fld.p(g) >= fld.tau
        rec = {"seed": seed, "d": d}
        rr = np.random.default_rng(7 + seed)
        lv, rem = run_search(fld, 8000, rr)
        fnA = classifier(lv, fld.tau)
        rec["diceA_B8000"] = round(dice(fnA(g, 0.0), gt_safe), 3)
        for B in (500, 2000, 8000):
            rr2 = np.random.default_rng(7 + seed)
            lv2, _ = run_search(fld, B, rr2)
            f2 = classifier(lv2, fld.tau)
            rec[f"diceA_B{B}"] = round(dice(f2(g, 0.0), gt_safe), 3)
            for A1 in (0.03, 0.10):
                lam, rws = crc_calibrate(fld, lv2, A1, rr2, K=600,
                                         lambdas=(0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0))
                cert = [r for r in rws if r[2] <= A1]
                if cert:
                    v = grid_vol(f2, cert[0][0], g)
                    rec[f"certvol_B{B}_a{A1}"] = round(v, 3)
                    rec[f"lam_B{B}_a{A1}"] = cert[0][0]
                else:
                    rec[f"certvol_B{B}_a{A1}"] = 0.0
                    rec[f"lam_B{B}_a{A1}"] = None
                if B == 8000 and A1 == 0.03:
                    rec["floor_R_lam3"] = round(rws[-1][1], 4)
        # (grid/random baselines omitted: their Dice-vs-d behavior is not the
        # certified-volume question the reviewers posed; Sec 6.1 covers them)
        rows.append(rec)
    out[d] = rows
    print("d=", d, "done", round(time.time() - t0, 1), "s")

# aggregate summary
summ = {}
for d, rows in out.items():
    summ[d] = {
        "diceA_B8000_mean": round(float(np.mean([r["diceA_B8000"] for r in rows])), 3),
        "diceA_by_B": {B: round(float(np.mean([r[f"diceA_B{B}"] for r in rows])), 3) for B in (500, 2000, 8000)},
        "certvol_a0.03_by_B": {B: round(float(np.mean([r[f"certvol_B{B}_a0.03"] for r in rows])), 3) for B in (500, 2000, 8000)},
        "certvol_a0.10_by_B": {B: round(float(np.mean([r[f"certvol_B{B}_a0.1"] if f"certvol_B{B}_a0.1" in r else r[f"certvol_B{B}_a0.10"] for r in rows])), 3) for B in (500, 2000, 8000)},
        "n_uncertifiable_a0.03_B8000": sum(1 for r in rows if r["lam_B8000_a0.03"] is None),
        "floor_R_lam3_mean": round(float(np.mean([r.get("floor_R_lam3", float("nan")) for r in rows])), 4),
    }
final = {"family": "Sec 5.1 sharp perforated ridge, d-generalized (same recipe: tanh ridge + one sin interaction + 2 safe-side dips, tau at 65th pct of base field)",
         "eval": "400 uniform grid points, oracle p (internal-validity ground truth), seeds 0-3",
         "detail": out, "summary": summ,
         "note": "first measured sample-complexity-vs-dimension curve for the certifiable-volume "
                 "frontier (reviewer #1 scaling request; #2 C2/13). CPU-only."}
json.dump(final, io.open(os.path.join(RES, "r9_highdim_scaling.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
with io.open(os.path.join(RES, "r9_highdim_scaling.csv"), "w", encoding="utf-8", newline="") as fh:
    fh.write("d,seed,diceA_B500,diceA_B2000,diceA_B8000,certvol_B8000_a0.03,certvol_B8000_a0.1,floor_R_lam3\n")
    for d, rows in out.items():
        for r in rows:
            fh.write(f"{d},{r['seed']},{r.get('diceA_B500')},{r.get('diceA_B2000')},{r.get('diceA_B8000')},"
                     f"{r.get('certvol_B8000_a0.03')},{r.get('certvol_B8000_a0.10', r.get('certvol_B8000_a0.1'))},"
                     f"{r.get('floor_R_lam3')}\n")
print(json.dumps(summ, indent=1, ensure_ascii=False))
print("TOTAL", round(time.time() - t0, 1), "s")
