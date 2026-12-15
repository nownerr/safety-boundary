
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

# -*- coding: utf-8 -*-
"""p14: multi-seed replication of the REAL runway-channel envelope (reviewer #2
C3/#4 2.4 'single-run point estimates'). The runway pipeline is CPU-only, so we
pay now what was promised: 10 independent (split x search) seeds of the full
Sec 6.4 procedure (60/20/20 honest split, budget 3000, leaf arm), reporting
per-seed holdout Dice, envelope volume, inside-envelope per-frame failure,
calibration CRC bound, achieved alpha1 - then seed-level mean +/- sd and a
seed-bootstrap 95% CI for the headline numbers, plus paired seed summary for
the Fisher-vs-seed question. Fisher p on pooled counts also recomputed.
Also computes the risk-ratio CI for the '37% risk cut' claim (reviewer #4).
"""
import sys, json, io, os
sys.path.insert(0, r"D:\Nutstore\8. 研究内容\人工智能安全性分析\安全边界确定\03_实验代码\synthetic")
import _scipy_shim; _scipy_shim._install()
import numpy as np
from search import run_search, classifier
from metrics import dice

RES = r"D:\Nutstore\8. 研究内容\人工智能安全性分析\安全边界确定\04_结果分析"
recs = json.load(io.open(_sb_data("p6_records.json"), encoding="utf-8"))["per_image"]
recs = [r for r in recs if r.get("height_above_runway") is not None
        and r.get("vertical_path_angle") is not None and "iou05" in r]
vmed = np.median([r["vertical_path_angle"] for r in recs])
H = np.array([r["height_above_runway"] for r in recs], float)
DV = np.array([abs(r["vertical_path_angle"] - vmed) for r in recs], float)
S = np.array([r["iou05"] for r in recs], float)
lo, hi = H.min(), H.max(); dlo, dhi = DV.min(), DV.max()
Fn = np.stack([(H - lo) / (hi - lo + 1e-12), (DV - dlo) / (dhi - dlo + 1e-12)], 1)
TAU = 0.68


class EF:
    d, tau = 2, TAU
    def __init__(self, X, y, bw=0.08): self.X, self.y, self.bw = X, y, bw
    def p(self, f):
        f = np.atleast_2d(f)
        w = np.exp(-((f[:, None, :] - self.X[None, :, :]) ** 2).sum(-1) / (2 * self.bw ** 2))
        return np.clip((w @ self.y) / (w.sum(1) + 1e-9), .02, .98)


rows = []
for sd in range(10):
    rng = np.random.default_rng(100 + sd)
    idx = rng.permutation(len(Fn)); n1, n2 = int(.6 * len(idx)), int(.8 * len(idx))
    S_idx, C_idx, H_idx = idx[:n1], idx[n1:n2], idx[n2:]
    lv, _ = run_search(EF(Fn[S_idx], S[S_idx]), 3000, np.random.default_rng(200 + sd))
    fnA = classifier(lv, TAU)
    predH = fnA(Fn[H_idx], 0.0)
    claimed = int(predH.sum()); nh = len(H_idx)
    f_inside = int(np.sum(predH & (S[H_idx] < 1)))
    g_fail = int(np.sum(S[H_idx] < 1))
    d_ = dice(predH, S[H_idx] == 1)
    # CRC bound on calib (lam=0 family, first certifying lam reported too)
    rc = float(np.mean(fnA(Fn[C_idx], 0.0) & (S[C_idx] < 1)))
    bnd = (len(C_idx) / (len(C_idx) + 1.0)) * (rc + 1.0 / (len(C_idx) + 1.0))
    lam1 = None
    for L in (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0):
        r_ = float(np.mean(fnA(Fn[C_idx], L) & (S[C_idx] < 1)))
        if (len(C_idx) / (len(C_idx) + 1.0)) * (r_ + 1.0 / (len(C_idx) + 1.0)) <= 0.10:
            lam1 = L; break
    rows.append({"seed": sd, "dice": round(d_, 4), "env_vol_holdout": round(claimed / nh, 4),
                 "fail_inside_rate": round(f_inside / claimed, 4) if claimed else None,
                 "fail_global_rate": round(g_fail / nh, 4),
                 "n_claimed": claimed, "f_inside": f_inside, "g_fail": g_fail, "nh": nh,
                 "crc_bound_lam0": round(bnd, 4), "cert_lam_a0.10": lam1})

def boot(v, n=5000, r0=None):
    a = np.array(v, float); rr2 = np.random.default_rng(r0 or 5)
    bs = [float(a[rr2.integers(0, len(a), len(a))].mean()) for _ in range(n)]
    return [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]

def mm(v): a = np.array(v, float); return round(float(a.mean()), 4), round(float(a.std(ddof=1)), 4)

# pooled seed Fisher (2x2 aggregated over seeds: inside claimed vs outside)
import math


tot_c = sum(r["n_claimed"] for r in rows); tot_ci = sum(r["f_inside"] for r in rows)
tot_g = sum(r["g_fail"] for r in rows); tot_n = sum(r["nh"] for r in rows)
a11, a12 = tot_ci, tot_c - tot_ci; a21, a22 = tot_g - tot_ci, (tot_n - tot_c) - (tot_g - tot_ci)
orr = (a11 * a22) / (a12 * a21) if a12 * a21 else float("nan")
logse = math.sqrt(1/a11 + 1/a12 + 1/a21 + 1/a22)
p2 = 2 * min(1.0, math.erfc(abs(math.log(orr)) / logse / math.sqrt(2)) / 2) if orr == orr else float("nan")
rr_in = (tot_ci / tot_c); rr_gl = (tot_g / tot_n)
lrr = math.log(rr_in / rr_gl); selrr = math.sqrt((1 - rr_in) / tot_ci + (1 - rr_gl) / tot_g)
out = {"protocol": "10 seeds x full Sec 6.4 pipeline (60/20/20 split seed 100+sd, search seed 200+sd, B=3000, leaf arm)",
       "per_seed": rows,
       "summary": {"dice": {"mean_sd": mm([r["dice"] for r in rows]), "boot95": boot([r["dice"] for r in rows])},
                   "env_vol": {"mean_sd": mm([r["env_vol_holdout"] for r in rows]), "boot95": boot([r["env_vol_holdout"] for r in rows])},
                   "fail_inside": {"mean_sd": mm([r["fail_inside_rate"] for r in rows if r["fail_inside_rate"] is not None]),
                                    "boot95": boot([r["fail_inside_rate"] for r in rows if r["fail_inside_rate"] is not None])},
                   "crc_bound_lam0": {"mean_sd": mm([r["crc_bound_lam0"] for r in rows])},
                   "n_seeds_cert_lam_le1.5_at_a0.10": sum(1 for r in rows if r["cert_lam_a0.10"] in (0.0, 0.25, 0.5, 0.75, 1.0, 1.5))},
       "pooled_10seed": {"OR": round(orr, 4), "OR_CI95": [round(math.exp(math.log(orr) - 1.96 * logse), 4), round(math.exp(math.log(orr) + 1.96 * logse), 4)],
                         "p_approx": f"{p2:.2e}",
                         "risk_ratio_inside_vs_global": round(rr_in / rr_gl, 4),
                         "RR_CI95": [round(math.exp(lrr - 1.96 * selrr), 4), round(math.exp(lrr + 1.96 * selrr), 4)],
                         "counts": {"claimed": tot_c, "fail_claimed": tot_ci, "n": tot_n, "fail_global": tot_g}}}
# also the single-seed (sec6.4) RR for the 37% claim
sd0 = None
for r in rows:
    if r["seed"] == 0: sd0 = r
rr0 = (sd0["f_inside"] / sd0["n_claimed"]) / (sd0["g_fail"] / sd0["nh"]) if sd0["n_claimed"] else None
out["seed0_single_run"] = {"RR": round(rr0, 4), "risk_cut_pct": round(100 * (1 - rr0), 1)}
json.dump(out, io.open(os.path.join(RES, "p14_multiseed_runway.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
with io.open(os.path.join(RES, "p14_multiseed_runway.csv"), "w", encoding="utf-8", newline="") as fh:
    fh.write("seed,dice,env_vol,fail_inside,fail_global,crc_bound_lam0,cert_lam_a0.10\n")
    for r in rows:
        fh.write(f"{r['seed']},{r['dice']},{r['env_vol_holdout']},{r['fail_inside_rate']},{r['fail_global_rate']},{r['crc_bound_lam0']},{r['cert_lam_a0.10']}\n")
print(json.dumps(out["summary"], indent=1, ensure_ascii=False))
print(json.dumps(out["pooled_10seed"], indent=1, ensure_ascii=False))
print("seed0 RR:", out["seed0_single_run"])
