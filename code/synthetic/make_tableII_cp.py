"""Regenerate Table II-DEMO with Clopper-Pearson 95% CIs on the per-clause
holdout failure rate (reviewer 豆C 3.1: small-n verdicts are unverifiable without
an interval). Source of truth = p8_clause_table.json (unchanged); we only ADD the
CP column + an explicit caveat that per-clause n is too small for the CI to be
tight — the aggregate admitted-clause failure rate is the reportable quantity.
"""
import json, os
import numpy as np
from scipy.stats import beta as Bt

RES = r"D:\Nutstore\8. 研究内容\人工智能安全性分析\安全边界确定\04_结果分析"
d = json.load(open(os.path.join(RES, "p8_clause_table.json"), encoding="utf-8"))
rows = None
for k in ("clauses", "rows", "table"):
    if k in d and isinstance(d[k], list):
        rows = d[k]; break
if rows is None:
    for v in d.values():
        if isinstance(v, list) and v and isinstance(v[0], dict) and "n_holdout" in v[0]:
            rows = v; break

def cp(x, n, a=0.05):
    if n == 0: return (0.0, 1.0)
    lo = 0.0 if x == 0 else Bt.ppf(a/2, x, n-x+1)
    hi = 1.0 if x == n else Bt.ppf(1-a/2, x+1, n-x)
    return float(lo), float(hi)

adm = [c for c in rows if c.get("admitted")]
tot_ho = sum(c["n_holdout"] for c in adm)
tot_fail = sum(round(c["holdout_fail_rate"]*c["n_holdout"]) for c in adm)

hdr = d  # keep meta fields
lines = []
lines.append("## Table II (DEMO) — admitted ODD clauses, runway evidence (2 axes, physical units)")
lines.append("")
meta = (f"eps_search={d.get('eps_search_alpha1')} (alpha1={d.get('alpha1')}, CRC lam={d.get('lam')}) | "
        f"eps_g={d.get('eps_g_alpha2')} (alpha2={d.get('alpha2')}) | eps_render={d.get('eps_render')} "
        f"(NOT MEASURED, §7-F) | budget={d.get('budget_total')} | admitted {len(adm)}/{len(rows)}")
lines.append(meta)
lines.append("")
lines.append("Per-clause holdout failure rate with Clopper-Pearson 95% CI (added per reviewer 豆C 3.1). "
             "NOTE: per-clause n_holdout (6-16) is too small for a tight interval — the CI is reported so the "
             "verdict is auditable, not so each clause is individually certified; the reportable statistic is the "
             f"AGGREGATE admitted-clause failure {tot_fail}/{tot_ho} = {tot_fail/tot_ho:.3f} "
             f"(CP95 {cp(tot_fail, tot_ho)[0]:.3f}-{cp(tot_fail, tot_ho)[1]:.3f}).")
lines.append("")
lines.append("| alt band (ft) | vpadev band (deg) | calib n | holdout n | holdout fail | CP95 CI | admitted |")
lines.append("|---|---|---|---|---|---|---|")
for c in rows:
    n = c["n_holdout"]; fr = c["holdout_fail_rate"]; x = int(round(fr*n))
    lo, hi = cp(x, n)
    lines.append(f"| {c['h_lo']:.0f}–{c['h_hi']:.0f} | {c['dv_lo']:.2f}–{c['dv_hi']:.2f} | "
                 f"{c['n_calib']} | {n} | {fr:.3f} | {lo:.3f}–{hi:.3f} | {'✓' if c.get('admitted') else '✗'} |")
lines.append("")
lines.append(f"Aggregate over {len(adm)} admitted clauses: holdout frames {tot_ho}, failures {tot_fail}, "
             f"pooled rate {tot_fail/tot_ho:.3f} (CP95 {cp(tot_fail,tot_ho)[0]:.3f}-{cp(tot_fail,tot_ho)[1]:.3f}).")
io_out = "\n".join(lines) + "\n"
open(os.path.join(RES, "tableII_demo.md"), "w", encoding="utf-8").write(io_out)
print("regenerated tableII_demo.md")
print("admitted", len(adm), "of", len(rows), "| pooled fail", tot_fail, "/", tot_ho,
      "=", round(tot_fail/tot_ho, 4), "| CP95", [round(x,4) for x in cp(tot_fail, tot_ho)])
