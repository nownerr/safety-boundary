"""Merge the two GPU shards of P4 full CIFAR-10-C envelope and report the real-model
factor-space structure. Read-only analysis of result JSONs pulled from the server."""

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

import json
import os
import sys

G0 = _sb_data("p4_g0_summary.json")
G1 = _sb_data("p4_g1_summary.json")


def load(p):
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def main():
    g0, g1 = load(G0), load(G1)
    clean = g0["baseline_clean_acc"]
    tau = g0["tau_pilot_0.85x"]
    print(f"clean_acc={clean:.4f}  tau(0.85x)={tau:.4f}")
    axes = {}
    for g in (g0, g1):
        for k, v in g["axes"].items():
            axes[k] = v
    # axes keys look like "family severity" -> group by family
    fams = {}
    for k, v in axes.items():
        fam, sev = k.rsplit("_", 1)
        fams.setdefault(fam, {})[int(sev.lstrip("s"))] = v
    print(f"families={len(fams)}  cells={len(axes)}")
    below_tau = sum(1 for v in axes.values() if v < tau)
    print(f"cells_below_tau={below_tau}/{len(axes)}")
    # monotonicity per family (accuracy should decrease with severity)
    mono = 0
    nonmono = []
    for fam, sevmap in sorted(fams.items()):
        curve = [sevmap[s] for s in sorted(sevmap)]
        dec = all(curve[i] >= curve[i + 1] - 0.02 for i in range(len(curve) - 1))
        if dec:
            mono += 1
        else:
            nonmono.append((fam, [round(c, 3) for c in curve]))
    print(f"monotone_families={mono}/{len(fams)}")
    for fam, curve in nonmono:
        print("  NONMONO", fam, curve)
    # worst / best cells
    worst = sorted(axes.items(), key=lambda kv: kv[1])[:3]
    print("worst_cells:", [(k, round(v, 4)) for k, v in worst])
    # save merged for later table build
    out = {
        "baseline_clean_acc": clean,
        "tau": tau,
        "n_families": len(fams),
        "n_cells": len(axes),
        "cells_below_tau": below_tau,
        "monotone_families": mono,
        "nonmonotone": nonmono,
        "worst_cells": [[k, v] for k, v in worst],
        "axes": axes,
    }
    dest = os.path.join(
        r"D:\Nutstore\8. 研究内容\人工智能安全性分析\安全边界确定\04_结果分析",
        "cifar10c_full_merged.json")


    with open(dest, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print("MERGED_SAVED", dest)


if __name__ == "__main__":
    main()
