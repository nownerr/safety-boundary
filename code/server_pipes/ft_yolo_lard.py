"""A-line (decision D16): fine-tune YOLOv8n on LARD synthetic DAAG (train) / DIAP
(val) -> freeze -> gate-evaluate on LARD_test_real.

PRE-REGISTERED GATE (2026-11-04, fixed before running, not to be retuned after
seeing results): frozen detector mean IoU@0.5 on nominal real (n=1500) >= 0.20
-> the frozen model enters the Sec 5.3 envelope search; below -> pivot (B/C),
no post-hoc rescue.

Geometry convention: labels normalized to FULL frame (synthetic watermark kept
in-frame as-is); real test images have watermark_height==0 so eval does not crop
-> train/eval preprocessing consistent. Corner labels (LARD 4-corner, ';'-CSV)
converted to axis-aligned bboxes.
"""
import argparse, csv, hashlib, os, sys
from pathlib import Path


def rows_for(csvp, root, airports):
    out = []
    with open(csvp, newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh, delimiter=";"):
            if row["airport"] not in airports:
                continue
            p = Path(root) / row["image"]
            if not p.exists():
                p = Path(root) / os.path.basename(row["image"])
            if not p.exists():
                continue
            try:
                w, h = int(float(row["width"])), int(float(row["height"]))
                xs = [float(row[k]) for k in ("x_A", "x_B", "x_C", "x_D")]
                ys = [float(row[k]) for k in ("y_A", "y_B", "y_C", "y_D")]
            except (ValueError, KeyError):
                continue
            x0, x1 = max(0.0, min(xs)), min(float(w), max(xs))
            y0, y1 = max(0.0, min(ys)), min(float(h), max(ys))
            bw, bh = (x1 - x0) / w, (y1 - y0) / h
            if bw <= 0.002 or bh <= 0.002:
                continue
            out.append((str(p), ((x0 + x1) / 2 / w, (y0 + y1) / 2 / h, bw, bh)))
    return out


def build(ds_dir, pairs, split):
    idir = Path(ds_dir) / "images" / split
    ldir = Path(ds_dir) / "labels" / split
    idir.mkdir(parents=True, exist_ok=True)
    ldir.mkdir(parents=True, exist_ok=True)
    n = 0
    for path_str, (cx, cy, bw, bh) in pairs:
        src = Path(path_str)
        link = idir / src.name
        if not link.exists():
            try:
                link.symlink_to(src)
            except OSError:
                import shutil
                shutil.copy2(src, link)
        (ldir / (src.stem + ".txt")).write_text(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")
        n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)          # LARD_train.csv (';'-delimited)
    ap.add_argument("--root", required=True)         # lard_v1 data root
    ap.add_argument("--ds", required=True)           # dataset out dir
    ap.add_argument("--weights", default="yolov8n.pt")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()

    tr = rows_for(args.csv, args.root, {"DAAG"})
    va = rows_for(args.csv, args.root, {"DIAP"})
    print("train DAAG rows:", len(tr), "| val DIAP rows:", len(va), flush=True)
    if len(tr) < 300 or len(va) < 300:
        sys.exit("not enough labeled rows — check paths")
    ntr = build(args.ds, tr, "train")
    nva = build(args.ds, va, "val")
    yaml_p = Path(args.ds) / "data.yaml"
    yaml_p.write_text(
        f"path: {os.path.abspath(args.ds)}\ntrain: images/train\nval: images/val\nnames:\n  0: runway\n")
    print("dataset built:", ntr, "train /", nva, "val ->", yaml_p, flush=True)

    from ultralytics import YOLO
    model = YOLO(args.weights)
    model.train(data=str(yaml_p), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                device=0, workers=4, seed=20261104, project=os.path.join(args.ds, "..", "runs"),
                name="ft_daag", exist_ok=True, close_mosaic=10)
    best = Path(args.ds).parent / "runs" / "ft_daag" / "weights" / "best.pt"
    h = hashlib.sha256(best.read_bytes()).hexdigest()
    (best.parent / "best_sha256.txt").write_text(h + "\n")
    print("FROZEN_BEST", str(best), "sha256", h[:16], flush=True)


if __name__ == "__main__":
    main()
