# -*- coding: utf-8 -*-
"""E3d: 二维扫描 (每叶样本 m × 分辨率 h_min)，定位 Route A 的可行窗。

背景：E3b 显示包含式对每叶样本量 m 非单调；本脚本用二维扫描确认
      "分辨率 h 与占用 n 共同决定 margin"的分配律。

margin = Bernstein(w) + L*d*h/2
  w 随 n 增而减；L*d*h/2 随 h 减而减、与 n 无关。
可行窗 = w 已降至 L*d*h/2 之下、而内集尚未扩张到含真不安全点的区间。

产出：04_结果分析/e3d_2d_sweep.json
运行：PYTHONPATH=<含 numpy/scipy 的路径> python e3d_2d_sweep.py
"""
import sys, os, json
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__))))
import numpy as np
from scipy.spatial import cKDTree
from fields import PerforatedRidgeField
from search import run_search

G = 70
DELTA = 0.05
H_LIST = [1/96, 1/192, 1/384]
M_LIST = [0, 30, 100, 300]
SEEDS = [1, 3, 5]
BUDGET = 20000

def truth(field, G):
    ax = np.linspace(0.5/G, 1-0.5/G, G)
    pts = np.stack(np.meshgrid(*([ax]*field.d), indexing="ij"), -1).reshape(-1, field.d)
    return pts, (field.p(pts) >= field.tau)

def L_upper(field, Gf=400):
    """保守 Lipschitz 上界代理：细网格相邻差分的最大值（非分位数）。"""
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

def main():
    rows = []
    print("="*88)
    print("E3d 二维扫描：每叶样本 m × 分辨率 h_min")
    print("="*88)
    for hmin in H_LIST:
        for m in M_LIST:
            okc, tot, detail = 0, 0, []
            for seed in SEEDS:
                rng = np.random.default_rng(5000 + seed*7 + 2)
                f = PerforatedRidgeField(d=2, seed=seed, tau=0.6, n_perf=4, sharp=True)
                lv, _ = run_search(f, BUDGET, rng, h_min=hmin)
                C = np.array(lv.centers()); h = np.array(lv.h, float)
                rr = np.random.default_rng(1000 + seed + m)
                add = rr.binomial(m, f.p(C)).astype(float) if m else np.zeros(len(C))
                nt = np.array(lv.n, float) + m
                ph = (np.array(lv.s, float) + add) / nt
                w = bernstein(ph, nt, DELTA)
                L = L_upper(f)
                mg = w + L*2*h/2
                pts, St = truth(f, G)
                _, idx = cKDTree(C).query(pts)
                inner = ph[idx] >= f.tau + mg[idx]
                outer = ph[idx] >= f.tau - mg[idx]
                holds = bool(not (inner & ~St).any() and not (St & ~outer).any())
                ne = int(inner.sum())
                tot += 1
                if holds and ne > 0:
                    okc += 1
                detail.append({"seed": seed, "holds": holds, "inner_n": ne,
                               "margin_med": round(float(np.median(mg)), 4)})
            rows.append({"h_min": hmin, "m": m, "ok": okc, "total": tot, "detail": detail})
            print(f"  h_min=1/{int(1/hmin):3d} m={m:3d}: OK {okc}/{tot}")

    json.dump({"protocol": {"G": G, "delta": DELTA, "budget": BUDGET,
                            "h_list": H_LIST, "m_list": M_LIST, "seeds": SEEDS,
                            "margin": "Bernstein(w) + L_upper*d*h/2"},
               "rows": rows},
              open(os.path.join(os.path.dirname(__file__), "..", "..", "04_结果分析",
                                "e3d_2d_sweep.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print("\n写入: 04_结果分析/e3d_2d_sweep.json")

if __name__ == "__main__":
    main()