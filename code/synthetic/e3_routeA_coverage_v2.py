# -*- coding: utf-8 -*-
"""E3 v2: Route A 包含式覆盖率审计（按论文口径忠实实现）。

修正 v1 的两处不忠实：
  1) 必须计入离散化项 L*h/2 per axis（论文式(11) 明文）；
  2) 必须用每个查询点的真实 leaf 尺寸 h，而不是全局常数。

包含式（论文式(11)）：
    Ŝ = { p̂ >= τ + c }，Š = { p̂ >= τ - c }，c = w + L * d * h/2（L1 几何，最保守）
    断言 P[ Ŝ ⊆ S_τ ⊆ Š ] >= 1 - δ'

同时报告"仅 w（不计离散化）"的对照，以量化离散化项的贡献。
"""
import sys, os, json
sys.path.insert(0, os.path.abspath("03_实验代码/synthetic"))
sys.path.insert(0, os.path.abspath("_tmp_20261118/pylibs"))
import numpy as np
from scipy.spatial import cKDTree
from fields import PerforatedRidgeField
from search import run_search

G = 70
N_FIELDS = 8
BUDGET = 4000

def truth(field, G):
    ax = np.linspace(0.5/G, 1-0.5/G, G)
    pts = np.stack(np.meshgrid(*([ax]*field.d), indexing="ij"), -1).reshape(-1, field.d)
    p = field.p(pts)
    return pts, p, (p >= field.tau)

def leaf_state(lv, pts):
    """返回每个查询点所属 leaf 的 (p̂, w, h)。"""
    C = np.array(lv.centers())
    n = np.maximum(np.array(lv.n), 1).astype(float)
    s = np.array(lv.s, dtype=float)
    p = s / n
    w = 2.0 * np.sqrt(np.maximum(p*(1-p), 1e-6) / n)
    h = np.array(lv.h, dtype=float)
    tree = cKDTree(C)
    _, idx = tree.query(pts)
    return p[idx], w[idx], h[idx]

def estimate_L(field, G=200):
    ax = np.linspace(0, 1, G)
    pts = np.stack(np.meshgrid(*([ax]*field.d), indexing="ij"), -1).reshape(-1, field.d)
    p = field.p(pts).reshape([G]*field.d)
    out = []
    for k in range(field.d):
        out.append((np.abs(np.diff(p, axis=k)) / (1.0/(G-1))).ravel())
    return float(np.quantile(np.concatenate(out), 0.999))

rows = []
print("="*92)
print("E3 v2 Route A 包含式审计（忠实实现：含 Lh/2 离散化项）")
print("="*92)
print(f"{'d':2s} {'seed':4s} {'L':>6s} {'m=w':>6s} {'m=w+Lh/2':>9s} {'m=w+Ldh/2':>10s}  说明")
for d in [2, 3]:
    for seed in range(N_FIELDS):
        rng = np.random.default_rng(5000 + seed*7 + d)
        field = PerforatedRidgeField(d=d, seed=seed, tau=0.6, n_perf=4, sharp=True)
        lv, _ = run_search(field, BUDGET, rng)
        pts, ptrue, Strue = truth(field, G)
        phat, w, h = leaf_state(lv, pts)
        L = estimate_L(field)
        res = {"d": d, "seed": seed, "L": round(L,3)}
        variants = {
            "w_only":   w,
            "w_Lh2":    w + L*h/2.0,
            "w_Ldh2":   w + L*d*h/2.0,
        }
        line = f"{d:2d} {seed:4d} {L:6.2f}"
        for tag, c in variants.items():
            inner = phat >= field.tau + c
            outer = phat >= field.tau - c
            iv = bool(np.any(inner & (~Strue)))
            ov = bool(np.any(Strue & (~outer)))
            ok = (not iv) and (not ov)
            res[tag] = {"covered": ok, "inner_viol": iv, "outer_viol": ov,
                        "n_inner": int(inner.sum()), "n_outer": int(outer.sum())}
            if tag == "w_only": line += f" {('T' if ok else 'F'):>6s}"
            elif tag == "w_Lh2": line += f" {('T' if ok else 'F'):>9s}"
            else: line += f" {('T' if ok else 'F'):>10s}"
        # 说明内集是否为空（空集平凡满足）
        res["n_inner_w_Lh2"] = res["w_Lh2"]["n_inner"]
        line += f"   inner(w+Lh/2)={res['w_Lh2']['n_inner']}, |Sτ|={int(Strue.sum())}"
        print(line)
        rows.append(res)

print("\n" + "="*92)
print("汇总")
print("="*92)
summary = {}
for tag, desc in [("w_only","margin=w（不计离散化，v1 做法）"),
                  ("w_Lh2","margin=w+Lh/2（论文口径，per axis）"),
                  ("w_Ldh2","margin=w+Ldh/2（最保守，L1 几何）")]:
    tot=len(rows)
    cov=sum(1 for r in rows if r[tag]["covered"])
    iv=sum(1 for r in rows if r[tag]["inner_viol"])
    ov=sum(1 for r in rows if r[tag]["outer_viol"])
    empty=sum(1 for r in rows if r[tag]["n_inner"]==0)
    print(f"  {desc:38s}: 成立 {cov}/{tot}, 内集违反 {iv}, 外集违反 {ov}, 内集为空 {empty}")
    summary[tag]={"covered":cov,"total":tot,"inner_viol":iv,"outer_viol":ov,"inner_empty":empty}

json.dump({"protocol":{"G":G,"n_fields":N_FIELDS,"budget":BUDGET,
                       "note":"Route A containment audit, faithful incl. Lh/2 discretisation"},
           "rows":rows,"summary":summary},
          open("04_结果分析/e3_routeA_coverage_v2.json","w",encoding="utf-8"),
          ensure_ascii=False, indent=2)
print("\n写入: 04_结果分析/e3_routeA_coverage_v2.json")