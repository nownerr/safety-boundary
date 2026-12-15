"""Item-2 (COCO-C second leg, part 2: EVALUATION on server GPU) — nested-dir fix.

Root cause of the earlier map50=0: ultralytics locates labels by replacing the
substring "/images/" with "/labels/" in the image path. The first layout used
sibling dirs "images.clean" / "labels.val" (no "/images/" token), so the
replacement failed, every frame was read as a background, and mAP was 0. Layout
is now the ultralytics convention: images/<name>  and  labels/<name> (labels for
corruptions symlink to labels/clean — GT is resize/deterministic-corruption
invariant on the same normalized frames). Verified map50=0.514 on images/clean.

Frozen YOLOv8n (off-the-shelf COCO weights — this task fits by construction, no
fine-tune pivot: train dist == eval dist) evaluated on clean + 3 families x 5
severities (same families as the CIFAR leg) -> the measured performance field
p(f) on a THIRD task family (external-validity leg for 'not LARD-specific and
not CIFAR-specific').

Run (after D10 idle check; card k by launcher):
  cd /media/public/safety_boundary_sb
  CUDA_VISIBLE_DEVICES=<k> venv/bin/python pipes/r7_cocop_envelope.py
"""
import json, os, sys, time
import numpy as np

BASE = "/media/public/safety_boundary_sb/cocop_val500"
FAMS = ["gaussian_noise", "fog", "brightness"]
NIMG = 500
t0 = time.time()

from ultralytics import YOLO

model = YOLO("/media/public/safety_boundary_sb/yolov8n.pt")
_names = open(os.path.join(BASE, "data.yaml")).read().split("names:")[1]


def mAP_on(img_subdir):
    """img_subdir like 'images/clean' or 'images/fog_s3'; ultralytics maps it to
    labels/<same tail> by the /images/->/labels/ convention."""
    data_yaml = os.path.join(BASE, "data_probe.yaml")
    with open(data_yaml, "w") as fh:
        fh.write(f"path: {BASE}\ntrain: {img_subdir}\nval: {img_subdir}\nnames:" + _names)
    r = model.val(data=data_yaml, split="val", imgsz=416, conf=0.001, max_det=300,
                  plots=False, verbose=False, save_json=False)
    return float(r.box.map50), float(r.box.map)


dirs = ["images/clean"] + [f"images/{fam}_s{k}" for fam in FAMS for k in range(1, 6)]
res = {}
for d in dirs:
    if not os.path.isdir(os.path.join(BASE, d)):
        print("MISSING", d, flush=True); continue
    m50, mfull = mAP_on(d)
    res[d] = {"map50": round(m50, 4), "map": round(mfull, 4)}
    print(d, res[d], f"[{round(time.time()-t0,1)}s]", flush=True)

CLEAN50 = res["images/clean"]["map50"]
TAU = 0.85 * CLEAN50
mon = {}
for fam in FAMS:
    prof = [res[f"images/{fam}_s{k}"]["map50"] for k in range(1, 6)]
    mono = all(prof[i] >= prof[i + 1] - 1e-9 for i in range(4))
    below = sum(1 for x in prof if x < TAU)
    mon[fam] = {"profile": prof, "monotone": bool(mono), "cells_below_tau": below}
    print(fam, prof, "monotone:", mono, flush=True)

out = {"model": "yolov8n (off-the-shelf COCO)", "nimg": NIMG, "imgsz": 416,
       "clean_map50": CLEAN50, "clean_map": res["images/clean"]["map"], "tau": round(TAU, 4),
       "field": res, "families": mon,
       "cells_below_tau_total": sum(v["cells_below_tau"] for v in mon.values()),
       "families_monotone": {k: v["monotone"] for k, v in mon.items()},
       "elapsed_s": round(time.time() - t0, 1),
       "note": "THIRD task family external-validity leg; families/severity grid identical "
               "to CIFAR leg; nested images//labels/ ultralytics convention (root cause of "
               "earlier map=0 was sibling-dir naming breaking the /images/->/labels/ replace)"}
json.dump(out, open(os.path.join(BASE, "r7_summary.json"), "w"), indent=1)
print("WROTE r7_summary.json | below-tau cells:", out["cells_below_tau_total"], "/15 |",
      out["families_monotone"], flush=True)
