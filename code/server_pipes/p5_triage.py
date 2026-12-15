"""P5 red-flag triage: distinguish REAL domain-gap (frozen COCO YOLOv8n cannot
localize runways) vs SCRIPT bug (coords/API). Prints gt box vs top predicted
box for a few nominal real images (watermark_height==0 subset, no crop offset),
and aggregate mean iou_best for that subset only.
Run (server): venv/bin/python p5_triage.py --root /media/public/LARD_test_real
"""
import argparse, csv, os
import numpy as np
from PIL import Image


def detect_delim(path):
    with open(path, encoding="utf-8-sig") as fh:
        first = fh.readline()
    return ";" if first.count(";") > first.count(",") else ","


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--weights", default="yolov8n.pt")
    ap.add_argument("--n", type=int, default=60)
    args = ap.parse_args()
    base = os.path.join(args.root, "LARD_test_real_nominal")
    csvp = os.path.join(base, "Test_Real_Nominal.csv")
    recs = []
    with open(csvp, newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh, delimiter=detect_delim(csvp)):
            if (row.get("watermark_height") or "").strip() != "":
                continue  # only wh==0 rows: zero crop-offset ambiguity
            try:
                xs = [float(row[k]) for k in ("x_A", "x_B", "x_C", "x_D")]
                ys = [float(row[k]) for k in ("y_A", "y_B", "y_C", "y_D")]
            except (KeyError, ValueError):
                continue
            recs.append({"img": os.path.join(base, row["image"]),
                         "gt": [min(xs), min(ys), max(xs), max(ys)]})
            if len(recs) >= args.n:
                break
    from ultralytics import YOLO
    model = YOLO(args.weights)
    ious, cls_used = [], []
    for i, r in enumerate(recs):
        o = model.predict(r["img"], imgsz=640, verbose=False)[0]
        if o.boxes is None or len(o.boxes) == 0:
            ious.append(0.0); continue
        xy = o.boxes.xyxy.cpu().numpy(); cf = o.boxes.conf.cpu().numpy()
        k = int(np.argmax(cf)); pred = [float(v) for v in xy[k]]
        def iou(a, b):
            ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
            ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
            iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
            inter = iw * ih
            ua = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
            return inter / ua if ua > 0 else 0.0
        best = max(iou([float(v) for v in p], r["gt"]) for p in xy)
        ious.append(best)
        cls_used.append(int(o.boxes.cls.cpu().numpy()[k]))
        if i < 5:
            print("GT", [round(v) for v in r["gt"]], "| PRED", [round(v) for v in pred],
                  "conf", round(float(cf[k]), 2), "cls", cls_used[-1], "iou", round(best, 3))
    im = np.array(ious)
    print(f"\nSUBSET wh=0 n={len(im)}: mean_iou_best={im.mean():.3f} "
          f"P90={np.quantile(im,0.9):.3f} frac_iou>0.5={(im>0.5).mean():.3f} "
          f"frac_any_det={(im>0).mean():.3f}")
    import collections
    print("top classes:", collections.Counter(cls_used).most_common(6))


if __name__ == "__main__":
    main()
