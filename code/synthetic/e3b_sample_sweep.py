# -*- coding: utf-8 -*-
"""E3b: Route A 的样本分配扫描——判定失败是"样本不足(可修)"还是"结构性不可行"。

设计（固定划分、只加样本）：
  1. 用预算 B 跑 run_search 得到划分（叶集合与尺寸 h）；
  2. 固定该划分，对每个叶子额外采 m 个样本，m ∈ {0,4,8,16,32,64}；
  3. 用忠实 margin（采样项 + 插值项 L*d*h/2）审计包含式；
  4. 记录：包含式是否成立、内集是否非空（非平凡）、成立所需最小 n。

判据：若存在有限 n 使"成立且非空"，则失败属样本不足，且可给出所需 n 的律；
      若任意 n 都不成，则为结构性不可行。

只读 fields.py / search.py；结果写 04_结果分析/e3b_sample_sweep.json
"""
import sys, os, json
sys.path.insert(0, os.path.abspath("03_实验代码/synthetic"))
sys.path.insert(0, os.path.abspath("_tmp_20261118/pylibs"))
import numpy as np
from scipy.spatial import cKDTree
from fields import PerforatedRidgeField
from search import run_search

G = 70
B = 4000
DELTA = 0.05
M_LIST = [0, 8, 16, 32, 64, 128]

def truth(field, G):
    ax = np.linspace(0.5/G, 1-0.5/G, G)
    pts = np.stack(np.meshgrid(*([ax]*field.d), indexing="ij"), -1).reshape(-1, field.d)
    p = field.p(pts)
    return pts, p, (p >= field.tau)

def L_upper(field, Gf=300):
    """保守 L 上界代理：细网格上相邻差分的最大值（非分位数）。"""
    ax = np.linspace(0, 1, Gf)
    pts = np.stack(np.meshgrid(*([ax]*field.d), indexing="ij"), -1).reshape(-1, field.d)
    p = field.p(pts).reshape([Gf]*field.d)
    mx = 0.0
    for k in range(field.d):
        mx = max(mx, float(np.max(np.abs(np.diff(p, axis=k)) / (1.0/(Gf-1)))))
    return mx

def bernstein(p, n, delta):
    n = np.maximum(n, 2.0)
    lt = np.log(2.0/delta)
    V = np.maximum(p*(1-p), 0.0)
    return np.sqrt(2*V*lt/n) + 7.0*lt/(3.0*(n-1))

rows = []
print("="*104)
print("E3b Route A 样本分配扫描（固定划分，只增加每叶样本）")
print("="*104)
print(f"{'d':2s} {'s':2s} {'h_med':>7s} {'L_up':>6s} | " + " ".join(f"{'m='+str(m):>13s}" for m in M_LIST))
for d in [2, 3]:
    for seed in range(6):
        rng = np.random.default_rng(5000 + seed*7 + d)
        field = PerforatedRidgeField(d=d, seed=seed, tau=0.6, n_perf=4, sharp=True)
        lv, _ = run_search(field, B, rng)
        C = np.array(lv.centers()); h = np.array(lv.h, float)
        s0 = np.array(lv.s, float); n0 = np.array(lv.n, float)
        pts, ptrue, Strue = truth(field, G)
        _, idx = cKDTree(C).query(pts)
        Lu = L_upper(field)
        h_med = float(np.median(h))
        # 插值项：L * d * h/2（L1 路径，最保守）
        interp = Lu * field.d * h / 2.0

        line = f"{d:2d} {seed:2d} {h_med:7.4f} {Lu:6.2f} |"
        res = {"d": d, "seed": seed, "h_med": round(h_med,4), "L_upper": round(Lu,3), "sweep": {}}
        for m in M_LIST:
            # 在叶中心补采 m 个样本（用独立 rng 流，避免与搜索共用）
            rr = np.random.default_rng(90000 + seed*13 + d*101 + m)
            if m > 0:
                add = rr.binomial(m, field.p(C)).astype(float)
            else:
                add = np.zeros(len(C))
            n_tot = n0 + m
            p_hat = (s0 + add) / n_tot
            w = bernstein(p_hat, n_tot, DELTA)
            margin = w + interp
            ph = p_hat[idx]; mg = margin[idx]
            inner = ph >= field.tau + mg
            outer = ph >= field.tau - mg
            holds = bool(not (inner & ~Strue).any() and not (Strue & ~outer).any())
            nonempty = int(inner.sum()) > 0
            ok = holds and nonempty
            res["sweep"][m] = {"holds": holds, "inner_n": int(inner.sum()),
                               "margin_med": round(float(np.median(mg)),4),
                               "ok": ok}
            mark = "T " if ok else ("v " if holds and not nonempty else ". ")
            line += f" {mark}({int(inner.sum()):>6d})"
        print(line)
        rows.append(res)

print("\n" + "="*104)
print("判读：T=成立且非平凡, v=成立但内集为空(平凡), .=不成立")
print("="*104)
summary = {}
for m in M_LIST:
    okn = sum(1 for r in rows if r["sweep"][m]["ok"])
    holdn = sum(1 for r in rows if r["sweep"][m]["holds"])
    summary[m] = {"ok": okn, "holds": holdn, "total": len(rows)}
    print(f"  m={m:3d} (n_total≈{4+m:3d}): 成立且非平凡 {okn}/{len(rows)}, 成立 {holdn}/{len(rows)}")

json.dump({"protocol":{"G":G,"B":B,"delta":DELTA,"m_list":M_LIST,
                       "margin":"Bernstein(w) + L_upper*d*h/2"},
           "rows":rows, "summary":summary},
          open("04_结果分析/e3b_sample_sweep.json","w",encoding="utf-8"),
          ensure_ascii=False, indent=2)
print("\n写入: 04_结果分析/e3b_sample_sweep.json")