# -*- coding: utf-8 -*-
"""N1-N4 定量支撑分析（只读现有数据，不重跑模型）。
产出：04_结果分析/n_upgrade_summary.json 与打印结果，全部数字可溯源。
"""
import json, csv, math, os, statistics as st
from collections import defaultdict

OUT = "04_结果分析/n_upgrade_summary.json"
res = {}

def disc_dice(s):
    """全集声明的 Dice = 2s/(1+s)"""
    return 2*s/(1+s)

# ============ N2: 体积混淆——平凡基线与匹配体积前沿 ============
print("="*70)
print("N2 体积混淆解析恒等式与实证核对")
print("="*70)

# 2a. 合成场：每个配置的全集声明 Dice 与其安全占比 s 的关系
rows = [r for r in csv.DictReader(open("04_结果分析/synthetic/batch2/batch2_results.csv", encoding="utf-8"))
        if not r.get("error")]
# s 由 mis 与 vol 反推：mis 是假安全质量，用 Dice 定义反解 s 不可行；改用安全占比估计
# 做法：对每种方法在每个 (d,B,seed) 配置下，用 dice 与 vol 检查是否等于全集基线
by = defaultdict(list)
for r in rows:
    by[r["method"]].append(r)

print("\n[2a] 各方法在合成场的 (vol, dice, mis) 均值，按 d 分组")
for d in ["2", "3"]:
    print(f"\n  d={d}")
    for m in ["autoSAFE","uniform_grid","random","GP-UCI","Ours-A","Ours-B(CRC)","Ours-B2(GP+CRC)"]:
        sub = [r for r in rows if r["method"]==m and r["d"]==d]
        if not sub: continue
        vol = st.mean(float(r["vol"]) for r in sub)
        dice = st.mean(float(r["dice"]) for r in sub)
        mis = st.mean(float(r["mis"]) for r in sub)
        print(f"    {m:18s} vol={vol:.3f} dice={dice:.3f} mis={mis:.4f}  n={len(sub)}")

# 2b. 真实场：r13 的 GP 是否等于全集声明
print("\n[2b] 真实 CIFAR 场（r13）全集声明恒等式检验")
d13 = json.load(open("04_结果分析/r13_seedrep_server.json", encoding="utf-8"))
gp = [r for r in d13["rows"] if r["method"]=="GP-UCI"]
for r in gp[:3]:
    s = 1 - r["false_safe"]          # 安全占比
    pred = disc_dice(s)
    print(f"    GP seed{r['seed']}: vol={r['vol']:.3f} false_safe={r['false_safe']:.4f} "
          f"→ s={s:.4f} → 全集Dice预测={pred:.4f}, 实测dice={r['dice']:.4f}, 差={abs(pred-r['dice']):.4f}")
ok = all(abs(disc_dice(1-r["false_safe"]) - r["dice"]) < 0.01 for r in gp)
print(f"    恒等式在全部 GP 行成立: {ok}")
res["N2_gp_identity_holds"] = ok

# 2c. risk/vol 前沿（r13）
print("\n[2c] 匹配体积诚实指标 risk/vol（真实 CIFAR 场）")
for m in ["Ours-A","GP-UCI","uniform_grid","random"]:
    sub=[r for r in d13["rows"] if r["method"]==m]
    if not sub: continue
    v=st.mean(r["vol"] for r in sub); k=st.mean(r["risk"] for r in sub)
    print(f"    {m:14s} vol={v:.3f} risk={k:.3f} risk/vol={k/v:.4f}")
    res.setdefault("N2_risk_per_vol",{})[m]={"vol":round(v,4),"risk":round(k,4),"ratio":round(k/v,4)}

# ============ N1: 审计成本定律 ============
print("\n" + "="*70)
print("N1 审计成本定律 n_min ≥ ln(2m/δ)/(2ε²) 与语料可用性")
print("="*70)
N_FRAMES = 1784
for delta in [0.05, 0.10]:
    for m in [4, 16]:
        for eps in [0.05, 0.02]:
            need = math.log(2*m/delta)/(2*eps*eps)
            total = need*m
            print(f"  δ={delta} m={m:2d} ε={eps}: n_min={need:8.0f} 帧/格, 合计{total:8.0f} 帧, "
                  f"现有{N_FRAMES} 帧 → {'够' if total<=N_FRAMES else '缺 %.1f 倍'%(total/N_FRAMES)}")
            res.setdefault("N1_audit_cost",[]).append(
                {"delta":delta,"m":m,"eps":eps,"n_min":round(need,1),"total":round(total,0),
                 "available":N_FRAMES,"feasible":total<=N_FRAMES})


def _sb_data(name):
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


# 与 R6 可达性对照：R6 说池 600 以上无增益，但审计侧需要数千帧
print("\n[1b] 关键张力：搜索侧池规模 vs 审计侧样本需求")
print("  R6 实测：α₁=0.03 时池>600 无增益，卡点为表示地板 0.049")
print("  N1 定律：要在 α=0.05 处签署 m=4 分箱，需每格 1015 帧、合计 4060 帧")
print("  → 搜索侧需求(600) 与 审计侧需求(4060) 相差 6.8 倍，二者互不满足对方")
res["N1_tension_ratio"] = round(4060/600, 2)

# ============ N3: 可签性逆设计律 ============
print("\n" + "="*70)
print("N3 可签性逆设计律 α_min = ρc·α₁/(1−τ) + α₂ + ε_render")
print("="*70)
tau = 0.68
for a1 in [0.03, 0.05]:
    search = a1/(1-tau)
    for a2 in [0.01]:
        for er, tag in [(0.0,"ε_render=0（现行）"), (0.215,"ε_render=0.215（代理差）")]:
            amin = search + a2 + er
            print(f"  α₁={a1:.2f} τ={tau} α₂={a2}: 搜索项={search:.3f}, {tag} → α_min={amin:.3f} "
                  f"{'可签(α=0.30)' if amin<=0.30 else '不可签'}")
            res.setdefault("N3_signability",[]).append(
                {"alpha1":a1,"tau":tau,"alpha2":a2,"search":round(search,4),
                 "eps_render":er,"alpha_min":round(amin,4)})

print("\n[3b] 反解：若要求总 α，可容忍的最大 ε_render")
for a in [0.05, 0.10, 0.20, 0.30]:
    for a1 in [0.03, 0.05]:
        search=a1/(1-tau)
        er = a - search - 0.01
        print(f"  α={a:.2f}, α₁={a1:.2f}: ε_render可容忍≤{er:+.3f} {'→可签' if er>0 else '→不可签'}")
        res.setdefault("N3_max_eps_render",[]).append(
            {"alpha":a,"alpha1":a1,"max_eps_render":round(er,4),"feasible":er>0})

# 用实测 ρ_C 修正
print("\n[3c] 用实测 ρ_C（3.31, 5.74）修正搜索项")
for rc in [1.0, 3.31, 5.74]:
    for a1 in [0.03]:
        s = rc*a1/(1-tau)
        print(f"  ρ_C={rc:.2f}, α₁={a1}: 搜索项={s:.3f}" + (" → 已超 α=0.30" if s>0.30 else ""))

# ============ N4: rho_C 实测上确界 ============
print("\n" + "="*70)
print("N4 ρ_C 实测上确界（帧密度不均匀度）")
print("="*70)
recs=[r for r in json.load(open(_sb_data("p6_records.json"),encoding="utf-8"))["per_image"]
      if r.get("vertical_path_angle") is not None and "iou05" in r]
HMAX=1752.5; VMAX=4.0
for nb in [4,8]:
    cnt=defaultdict(int)
    for r in recs:
        hx=min(nb-1,int(nb*min(max(r["height_above_runway"],0),HMAX)/HMAX))
        vy=min(nb-1,int(nb*abs(r["vertical_path_angle"])/VMAX))
        cnt[(hx,vy)]+=1
    exp=len(recs)/(nb*nb); mx=max(cnt.values())
    print(f"  {nb}x{nb}={nb*nb} 格: 均匀期望{exp:.1f}帧/格, 实测max={mx}, 占用格{len(cnt)}/{nb*nb}, "
          f"密度比上界≈{mx/exp:.2f}x")
    res.setdefault("N4_rho_c",[]).append({"bins":nb*nb,"expected":round(exp,2),"max":mx,
                                          "occupied":len(cnt),"ratio":round(mx/exp,2)})

json.dump(res, open(OUT,"w",encoding="utf-8"), ensure_ascii=False, indent=2)
print("\n\n写入:", OUT)