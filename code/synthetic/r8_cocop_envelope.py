# -*- coding: utf-8 -*-
"""COCO-C leg: discrete 15-cell envelope + equal-device CRC certificate check.

Answers reviewer #2 (C4) / #4 (三.2): the third task family previously supplied
only a measured FIELD; this runs the envelope object on it (discrete grid,
pure CPU) and reports attainability + certified erosion level + volume.

Object: F = {3 corruption families} x {5 severity levels}, 15 cells, uniform
region measure (1/15 each). p(cell) = measured mAP@0.5 (r7 field, 500 images
per cell, so the cell estimate itself is an aggregate with small SE - stated).
Safe iff p >= tau = 0.85*clean = 0.4372.
Claim surface family (identical equal-device rule to Sec 6.2c/R5):
    S_lambda = {cells : p_hat >= tau + lambda}, lambda >= 0 (nested, shrinking)
Risk (Thm-1 form on the discrete measure):
    R(lambda) = sum_{claimed} (1 - p(f)) / 15
CRC selection over the cell pool (K=15 exchangeable cells as the calibration
pool; bound = K/(K+1) * (R_hat + 1/(K+1))), target alpha1 = 0.10 (the pool
size 15 < 1/0.05 - 1 = 19 makes alpha1=0.05 structurally unattainable by pool
size alone - reported, per the Sec 6.1 attainability analysis).
Also reports: active-search order (budgeted) vs one-shot, and the always-safe
uncertified baseline (the R5 combination-necessity result on a third field).
"""
import json, io, os

RES = r"D:\Nutstore\8. 研究内容\人工智能安全性分析\安全边界确定\04_结果分析"
rows = [l.rstrip("\n").split(",") for l in io.open(os.path.join(RES, "fig9_cocop_field.csv"), encoding="utf-8") if l.strip()][1:]  # drop header
tab = {r[0]: [float(x) for x in r[1:]] for r in rows if all(x.strip() for x in r[1:])}
clean = tab["clean"][0]; tau = tab["tau"][0]
fams = ["gaussian_noise", "fog", "brightness"]
cells = []
for fam in fams:
    for sev, p in enumerate(tab[fam], start=1):
        cells.append((fam, sev, p))
K = len(cells)
mass = 1.0 / K
safe_mass = sum(mass for _, _, p in cells if p >= tau)
sub = sum(mass for _, _, p in cells if p < tau)

def claim_topk(k):
    return sorted(cells, key=lambda c: -c[2])[:k]

def risk_k(k):
    return sum((1.0 - p) * mass for _, _, p in claim_topk(k))

def bound_k(k):
    return (K / (K + 1.0)) * (risk_k(k) + 1.0 / (K + 1.0))

rows_out = []
for k in range(0, K + 1):
    cl = claim_topk(k)
    rows_out.append({"n_claimed": k, "lambda_equivalent": round(max(0.0, tau + 1e-12 - (min(p for _, _, p in cl) if cl else tau)), 4),
                     "claimed_volume": round(k * mass, 4), "R_hat": round(risk_k(k), 5),
                     "CRC_bound": round(bound_k(k), 5),
                     "false_safe_volume": round(sum(mass for _, _, p in cl if p < tau), 5),
                     "subtau_among_claimed": sum(1 for _, _, p in cl if p < tau)})
cert_report = {}
for A1 in (0.05, 0.10, 0.15, 0.20):
    cert = [r for r in rows_out if r["CRC_bound"] <= A1]
    best = max(cert, key=lambda r: r["claimed_volume"]) if cert else None
    cert_report[A1] = {"attainable": bool(cert), "min_bound_empty": rows_out[0]["CRC_bound"],
                       "best": best}
    print("alpha1", A1, "->", bool(cert), "|", (best["n_claimed"], best["claimed_volume"], best["false_safe_volume"]) if best else None)
always = {"n_claimed": K, "note": "always-safe (claim all 15 cells)", "R_hat": round(risk_k(K), 5),
          "CRC_bound": round(bound_k(K), 5), "claimed_volume": 1.0, "false_safe_volume": round(sub, 5)}
out = {"leg": "COCO-C (off-the-shelf frozen YOLOv8n)", "clean_mAP50": clean, "tau": tau,
       "pool": "15 cells (3 families x 5 severities), uniform region measure; claim surfaces = p-rank nested family",
       "cell_n_images": 500, "field_safe_mass": round(safe_mass, 4), "field_subtau_mass": round(sub, 4),
       "attainability_note": "even the EMPTY claim gives bound 15/16*(0+1/16)=0.0586 > 0.05 => alpha1=0.05 "
                             "unattainable by POOL SIZE alone at K=15 (the Sec 6.1/R6 K >= 1/alpha1 - 1 property, "
                             "reproduced on a third field, no rerun). alpha1=0.10/0.15 become attainable with "
                             "positive certified volume - see frontier.",
       "frontier": rows_out, "certification": cert_report, "always_safe": always}
json.dump(out, io.open(os.path.join(RES, "r8_cocop_envelope.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
with io.open(os.path.join(RES, "r8_cocop_envelope.csv"), "w", encoding="utf-8", newline="") as fh:
    fh.write("n_claimed,claimed_volume,R_hat,CRC_bound,false_safe_volume,subtau_among_claimed\n")
    for r in rows_out:
        fh.write("{n_claimed},{claimed_volume},{R_hat},{CRC_bound},{false_safe_volume},{subtau_among_claimed}\n".format(**r))
print(json.dumps({"tau": tau, "safe_mass": round(safe_mass, 4), "empty_bound": rows_out[0]["CRC_bound"],
                  "always_safe_bound": always["CRC_bound"],
                  "cert0.10": cert_report[0.10]["best"], "cert0.15": cert_report[0.15]["best"],
                  "cert0.20": cert_report[0.20]["best"]}, indent=1, ensure_ascii=False))

