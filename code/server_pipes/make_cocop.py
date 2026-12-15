"""Item-2 (COCO-C second real-task leg, part 1: synthesis) — REVISED.

v1 defect found in self-audit: the first pass stacked all images into one npz by
cropping to the global min (H,W) = (230,246), which destroys panorama-style COCO
frames and invalidates detection ground truth. Discarded.

v2 design (what a detection benchmark actually needs):
- fixed 320x320 SQUASH-resize (ultralytics letterboxes anyway; normalized YOLO
  labels are resize-invariant, so one label set serves clean AND every corruption)
- output = ultralytics-ready tree:
    cocop_val500/labels.val/<stem>.txt
    cocop_val500/images.clean/<stem>.jpg
    cocop_val500/images.<fam>.s<k>/<stem>.jpg   (3 families x 5 severities)
    cocop_val500/data.yaml
- families match the CIFAR leg (gaussian_noise, fog, brightness) for a
  like-for-like second leg; subset = first 500 sorted val2017 ids (deterministic,
  recorded in manifest_imgids.json)
CPU-only, resumable (skips existing jpgs), 80 COCO classes mapped to 0..79.
"""
import io, json, os, glob
import numpy as np
from PIL import Image
from imagecorruptions import corrupt

SRC = r"D:\LabData\COCO\val2017"
ANN = r"D:\LabData\COCO\annotations\instances_val2017.json"
OUT = r"D:\LabData\COCO\cocop_val500"
FAMS = ["gaussian_noise", "fog", "brightness"]
NIMG, SZ = 500, 416     # 416: multiple of 32, keeps small-object GT area ~70% larger
                        # than 320; corruption stress must not zero-out AP by design
os.makedirs(OUT, exist_ok=True)

ids = {os.path.basename(p).split(".")[0] for p in
       sorted(glob.glob(os.path.join(SRC, "*.jpg")))[:NIMG]}
sel = ids
json.dump(sorted(sel), io.open(os.path.join(OUT, "manifest_imgids.json"), "w"), indent=0)

print("loading annotations ...", flush=True)
ann = json.load(io.open(ANN, encoding="utf-8"))
cat_index = {c["id"]: i for i, c in enumerate(sorted(ann["categories"], key=lambda c: c["id"]))}
img_size = {im["id"]: (im["width"], im["height"]) for im in ann["images"]}
per_img = {i: [] for i in sel}
for a in ann["annotations"]:
    stem = str(a["image_id"]).zfill(12)
    if stem in per_img and a["iscrowd"] == 0:
        per_img[stem].append(a)
print("images with GT:", sum(1 for v in per_img.values() if v), flush=True)

for stem, objs in per_img.items():
    fn = stem + ".txt"
    lp = os.path.join(OUT, "labels.val", fn)
    if os.path.exists(lp):
        continue
    W0, H0 = img_size[int(stem)]
    lines = []
    for a in objs:
        x, y, w, h = a["bbox"]
        cx = min(max((x + w / 2) / W0, 0), 1); cy = min(max((y + h / 2) / H0, 0), 1)
        nw = min(w / W0, 1); nh = min(h / H0, 1)
        if nw <= 0 or nh <= 0:
            continue
        lines.append(f"{cat_index[a['category_id']]} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
    os.makedirs(os.path.dirname(lp), exist_ok=True)
    io.open(lp, "w").write("\n".join(lines))

def prep(stem):
    im = Image.open(os.path.join(SRC, stem + ".jpg")).convert("RGB").resize((SZ, SZ))
    return np.asarray(im)

def save_dir(stem, arr, sub):
    d = os.path.join(OUT, sub)
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, stem + ".jpg")
    if not os.path.exists(p):
        Image.fromarray(arr).save(p, quality=92)

done_c = done_f = 0
for k, stem in enumerate(sorted(sel)):
    base = prep(stem)
    save_dir(stem, base, "images.clean"); done_c += 1
    for fam in FAMS:
        for sev in range(1, 6):
            save_dir(stem, corrupt(base, corruption_name=fam, severity=sev), f"images.{fam}.s{sev}")
            done_f += 1
    if (k + 1) % 50 == 0:
        print(f"{k+1}/{len(sel)} imgs | files {done_f}", flush=True)

cats = sorted(ann["categories"], key=lambda c: c["id"])
with io.open(os.path.join(OUT, "data.yaml"), "w") as fh:
    fh.write("path: .\nval: images.clean\n")   # relative: survives local->server move
    fh.write("names:\n")
    for i, c in enumerate(cats):
        fh.write(f"  {i}: {c['name']}\n")
print(f"CLEAN images: {done_c} | corrupted images: {done_f} (expect {len(sel)*15})", flush=True)
print("COCOP-SYNTHESIS-V2-DONE", flush=True)
