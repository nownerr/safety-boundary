"""figures_manifest.csv -- figure -> script -> raw data ledger.

Paths in the ledger are relative to the package root.  Rerun the script in the
render_script column after the inputs named in raw_data exist under data/ or
under the legacy layout created by compat_paths.py.
"""
import csv, os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.normpath(os.path.join(HERE, "..", "figures_manifest.csv"))

ROWS = [
 [
  "Fig.1",
  "framework pipeline schematic",
  "fig1_pipeline.png",
  "code/synthetic/make_fig1.py",
  "n/a (hand-specified layout; node table in code/synthetic/build_fig1_editable.py)",
  "fig1_pipeline.svg",
  "editable draw.io master; manuscript uses the vector export fig1.pdf"
 ],
 [
  "Fig.2",
  "synthetic guarantee channel (batch2)",
  "synthetic/fig5p1_batch2.png",
  "code/synthetic/analyze.py",
  "synthetic/batch2/batch2_results.csv",
  "synthetic/fig5p1_batch2.svg",
  "rerun: python analyze.py --batch2"
 ],
 [
  "Fig.3",
  "CIFAR-10-C measured field 15 fam x 5 sev",
  "fig6p2_cifar_envelope.png",
  "code/synthetic/plot_cifar_envelope.py",
  "per-cell top-1 record (75 cells)",
  "fig6p2_cifar_envelope.svg",
  "rerun: python plot_cifar_envelope.py"
 ],
 [
  "Fig.4",
  "real-model budget-quality (R2c)",
  "fig6b_budget_quality_real.png",
  "code/synthetic/make_fig6b.py",
  "data/r2c_summary.json (sweep)",
  "fig6b_budget_quality_real.svg",
  "rerun: python make_fig6b.py"
 ],
 [
  "Fig.5",
  "tau sensitivity + bridge vacuity",
  "fig5_tau_sensitivity.png",
  "code/synthetic/make_fig5_tau.py",
  "per-cell top-1 record + data/r2c_summary.json; derived fig5_tau_sweep.json",
  "fig5_tau_sensitivity.svg",
  "rerun: python make_fig5_tau.py"
 ],
 [
  "Fig.6",
  "runway factor octile profiles",
  "fig6p3_runway_factor_profiles.png",
  "code/server_pipes/plot_p6.py",
  "data/p6_records.json -> p6_factor_profiles.json",
  "fig6p3_runway_factor_profiles.svg",
  "rerun: python plot_p6.py"
 ],
 [
  "Fig.7",
  "real-evidence envelope + holdout audit",
  "fig6p4_real_envelope.png",
  "code/synthetic/p7_envelope_real.py",
  "data/p6_records.json (seed-7 split) -> p7_envelope_real.json",
  "fig6p4_real_envelope.svg",
  "rerun: python p7_envelope_real.py"
 ],
 [
  "Fig.8",
  "n_cal x alpha1 attainability surface",
  "synthetic/fig8_attainability.png",
  "code/synthetic/make_fig8.py",
  "synthetic/r6_summary.json + r6_attainability.csv",
  "synthetic/fig8_attainability.svg",
  "rerun: python make_fig8.py"
 ],
 [
  "Fig.9",
  "COCO-C third-family field (r7)",
  "fig9_cocop_field.png",
  "code/synthetic/make_fig9_cocop.py",
  "data/r7_summary.json; tidy fig9_cocop_field.csv",
  "fig9_cocop_field.svg (+ .pdf vector)",
  "rerun: python make_fig9_cocop.py"
 ],
 [
  "Fig.10",
  "ODD-clause admission grid (altitude quartile x |VPA-dev| tercile)",
  "fig10_clause_admission.png",
  "code/synthetic/make_fig10_clause.py",
  "p16_clause_expansion.json (n>=30 signable band set)",
  "fig10_clause_admission.svg",
  "rerun: python make_fig10_clause.py"
 ]
]

hdr = ["figure", "content", "png", "render_script", "raw_data", "vector_svg", "edit_notes"]
with open(OUT, "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(hdr)
    w.writerows(ROWS)
print("WROTE", OUT)
