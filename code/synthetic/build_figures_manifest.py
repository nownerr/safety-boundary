"""figures_manifest.csv — the re-draw ledger the user asked for: every paper
figure mapped to (script that renders it, raw data it reads, which vector/
editable formats exist). Any plotting/Visio tool can regenerate from CSV.
"""
import csv, os, json

ROOT = r"D:\Nutstore\8. 研究内容\人工智能安全性分析\安全边界确定"
RES = os.path.join(ROOT, "04_结果分析")
SYN = os.path.join(ROOT, "03_实验代码", "synthetic")
SRV = os.path.join(ROOT, "03_实验代码", "server_pipes")
code = os.path.relpath

ROWS = [
 ["Fig.1", "framework pipeline schematic", "fig1_pipeline.png",
  os.path.join(SYN, "make_fig1.py"),
  "n/a (hand-specified layout; node table in build_fig1_editable.py)",
  "fig1_pipeline.svg", "fig1_pipeline.drawio (Visio/draw.io-editable); vsdx attempted, lib-defect, see ledger D22"],
 ["Fig.2", "synthetic guarantee channel (batch2)", "synthetic/fig5p1_batch2.png",
  os.path.join(SYN, "analyze.py"),
  "synthetic/batch2/batch2_results.csv",
  "synthetic/fig5p1_batch2.svg", "rerun: python analyze.py --batch2"],
 ["Fig.3", "CIFAR-10-C measured field 15fam×5sev", "fig6p2_cifar_envelope.png",
  os.path.join(SYN, "plot_cifar_envelope.py"),
  "cifar10c_full_merged.json (axes: 75 per-cell top-1)",
  "fig6p2_cifar_envelope.svg", "rerun: python plot_cifar_envelope.py"],
 ["Fig.4", "real-model budget-quality (R2c)", "fig6b_budget_quality_real.png",
  os.path.join(SYN, "make_fig6b.py"),
  "D:/LabData/r2c_summary.json (sweep)",
  "fig6b_budget_quality_real.svg", "rerun: python make_fig6b.py"],
 ["Fig.5", "tau-sensitivity + Bridge vacuity", "fig5_tau_sensitivity.png",
  os.path.join(SYN, "make_fig5_tau.py"),
  "cifar10c_full_merged.json + D:/LabData/r2c_summary.json; derived fig5_tau_sweep.json",
  "fig5_tau_sensitivity.svg", "rerun: python make_fig5_tau.py"],
 ["Fig.6", "runway factor octile profiles", "fig6p3_runway_factor_profiles.png",
  os.path.join(SRV, "plot_p6.py"),
  "p6_factor_profiles.json (from D:/LabData/p6_records.json)",
  "fig6p3_runway_factor_profiles.svg", "rerun: python plot_p6.py"],
 ["Fig.7", "real-evidence envelope + holdout audit", "fig6p4_real_envelope.png",
  os.path.join(SYN, "p7_envelope_real.py"),
  "p7_envelope_real.json (D:/LabData/p6_records.json, seed-7 split)",
  "fig6p4_real_envelope.svg", "rerun: python p7_envelope_real.py (deterministic; verified byte-identical json)"],
 ["Fig.8", "n_cal×alpha1 attainability surface", "synthetic/fig8_attainability.png",
  os.path.join(SYN, "make_fig8.py"),
  "synthetic/r6_summary.json + r6_attainability.csv",
  "synthetic/fig8_attainability.svg", "rerun: python make_fig8.py"],
 ["Fig.9", "COCO-C third-family field (r7)", "fig9_cocop_field.png",
  os.path.join(SYN, "make_fig9_cocop.py"),
  "D:/LabData/r7_summary.json; tidy fig9_cocop_field.csv",
  "fig9_cocop_field.svg (+ .pdf vector)", "rerun: python make_fig9_cocop.py"],
]

hdr = ["figure", "content", "png", "render_script", "raw_data", "vector_svg", "edit_notes"]
p = os.path.join(RES, "figures_manifest.csv")
with open(p, "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh); w.writerow(hdr); w.writerows(ROWS)
print("WROTE", p)

# final verification: every listed png + svg actually exists
miss = []
for r in ROWS:
    for rel in (r[2], r[5]):
        fp = rel if os.path.isabs(rel) else os.path.join(RES, rel)
        if rel.startswith("D:/LabData"):
            pass
        if not os.path.exists(os.path.join(RES, rel) if not os.path.isabs(rel) else rel):
            # try as-is
            if not os.path.exists(rel):
                miss.append(r[0] + ":" + rel)
print("missing files:", miss if miss else "NONE — all PNG+SVG present")
print("drawio:", os.path.exists(os.path.join(RES, "fig1_pipeline.drawio")))
