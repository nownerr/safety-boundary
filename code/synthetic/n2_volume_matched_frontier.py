# -*- coding: utf-8 -*-
"""匹配体积风险前沿：这是 N2 的实证核心。
方法：对每个 (d, B, seed) 配置，取各方法的 (声明体积 vol_pred, 实现风险 mis)，
构造"体积-风险"散点；用同样体积下的风险比较，而非 Dice。
只读 batch2_results.csv，不重跑模型。
"""
import csv, json, statistics as st
from collections import defaultdict

rows = [r for r in csv.DictReader(open("04_结果分析/synthetic/batch2/batch2_results.csv", encoding="utf-8"))
        if not r.get("error")]
METHODS = ["uniform_grid", "random", "autoSAFE", "GP-UCI", "Ours-A", "Ours-B(CRC)", "Ours-B2(GP+CRC)"]

print("="*78)
print("匹配体积风险前沿（合成锐化场，α₁=0.03）")
print("="*78)
print("口径：vol_pred = 各方法自己声明的体积；mis = 实现假安全质量。")
print("      Dice 未匹配体积时不可比，此处按体积分层比较风险。\n")

for d in ["2", "3"]:
    print(f"--- d={d} ---")
    print(f"{'method':18s} {'vol_pred':>9s} {'mis(risk)':>10s} {'risk/vol':>9s} {'dice':>6s} {'n':>3s}")
    rec = {}
    for m in METHODS:
        sub = [r for r in rows if r["method"] == m and r["d"] == d]
        if not sub: continue
        vol = st.mean(float(r["vol_pred"]) for r in sub)
        mis = st.mean(float(r["mis"]) for r in sub)
        dice = st.mean(float(r["dice"]) for r in sub)
        ratio = mis/vol if vol > 0 else float("nan")
        rec[m] = {"vol": round(vol,4), "risk": round(mis,4), "ratio": round(ratio,4),
                  "dice": round(dice,4), "n": len(sub)}
        print(f"{m:18s} {vol:9.3f} {mis:10.4f} {ratio:9.4f} {dice:6.3f} {len(sub):3d}")
    print()

# 分层匹配：按 B 分层，看同预算下各方法的体积与风险
print("="*78)
print("按预算分层（d=2）：同预算下体积与风险")
print("="*78)
for B in ["500", "2000", "8000"]:
    print(f"\n--- B={B} (d=2) ---")
    for m in METHODS:
        sub = [r for r in rows if r["method"]==m and r["d"]=="2" and r["B"]==B]
        if not sub: continue
        vol = st.mean(float(r["vol_pred"]) for r in sub)
        mis = st.mean(float(r["mis"]) for r in sub)
        print(f"  {m:18s} vol={vol:.3f} risk={mis:.4f} risk/vol={mis/vol if vol>0 else float('nan'):.4f}")

# 结论性判读
print("\n" + "="*78)
print("判读")
print("="*78)
for d in ["2","3"]:
    ours = [r for r in rows if r["method"]=="Ours-B(CRC)" and r["d"]==d]
    af   = [r for r in rows if r["method"]=="autoSAFE" and r["d"]==d]
    gp   = [r for r in rows if r["method"]=="GP-UCI" and r["d"]==d]
    ov, om = st.mean(float(r["vol_pred"]) for r in ours), st.mean(float(r["mis"]) for r in ours)
    av, am = st.mean(float(r["vol_pred"]) for r in af), st.mean(float(r["mis"]) for r in af)
    print(f"d={d}:")
    print(f"  ours  vol={ov:.3f} risk={om:.4f} → risk/vol={om/ov:.4f}")
    print(f"  autoSAFE vol={av:.3f} risk={am:.4f} → risk/vol={am/av:.4f}")
    if gp:
        gv = st.mean(float(r["vol_pred"]) for r in gp)
        gm = st.mean(float(r["mis"]) for r in gp)
        print(f"  GP-UCI vol={gv:.3f} risk={gm:.4f} → risk/vol={gm/gv:.4f}")
        print(f"  → 在各自体积下，ours 的风险率 {'低于' if om/ov < am/av else '高于'} autoSAFE；"
              f"GP {'低于' if gm/gv < om/ov else '高于'} ours")
    else:
        # GP-UCI 仅在 d=2 运行（该后端在高维不可用），此处如实说明而非静默跳过
        print(f"  GP-UCI: 该维度无运行记录（GP 后端仅在 d=2/3 的 d=2 上运行）")
        print(f"  → 在各自体积下，ours 的风险率 {'低于' if om/ov < am/av else '高于'} autoSAFE")