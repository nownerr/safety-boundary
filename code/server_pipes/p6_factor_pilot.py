"""Sec 5.3 factor-axis pilot (post-gate, decision D16): measure the performance
field of the FROZEN fine-tuned runway detector against instrumented synthetic
corpus axes (altitude, pitch, vertical path angle, slant distance, night,
weather) using LARD_train.csv metadata on DAAG/DIAP images (in-domain for the
ft model; real-test metadata is empty, so the field is characterized where
instruments exist). One pass per-image IoU@0.5 records -> JSON; curve
aggregation is done offline from the JSON (no re-run needed per axis).

Run (server):
  CUDA_VISIBLE_DEVICES=0 venv/bin/python p6_factor_pilot.py \
    --csv /media/public/safety_boundary/downloads/LARD_train.csv \
    --root /media/public/safety_boundary/data/lard_v1 \
    --weights runs/detect/runs/ft_daag/weights/best.pt --out p6
"""
import argparse, csv, json, os, time
import numpy as np


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def fnum(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--airports", default="DAAG,DIAP")
    ap.add_argument("--imgsz", type=int, default=640)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    from ultralytics import YOLO
    model = YOLO(args.weights)
    aps = set(args.airports.split(","))
    recs = []
    with open(args.csv, newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh, delimiter=";"):
            if row["airport"] not in aps:
                continue
            p = os.path.join(args.root, row["image"])
            if not os.path.exists(p):
                p = os.path.join(args.root, os.path.basename(row["image"]))
                if not os.path.exists(p):
                    continue
            xs = [fnum(row[k]) for k in ("x_A", "x_B", "x_C", "x_D")]
            ys = [fnum(row[k]) for k in ("y_A", "y_B", "y_C", "y_D")]
            if any(v is None for v in xs + ys):
                continue
            recs.append({"img": p, "box": [min(xs), min(ys), max(xs), max(ys)],
                         "meta": {k: fnum(row.get(k, "")) for k in
                                  ("height_above_runway", "pitch", "roll", "yaw",
                                   "slant_distance", "vertical_path_angle",
                                   "lateral_path_angle", "time_to_landing")},
                         "night": fnum(row.get("night", "")), "weather": row.get("weather", ""),
                         "wh": fnum(row.get("watermark_height", "")) or 0.0})
    print("rows:", len(recs), flush=True)
    t0 = time.time(); out = []
    for i, r in enumerate(recs):
        try:
            # NO watermark crop: the ft model was trained on FULL frames
            # (labels normalized to full frame) — evaluation must match exactly.
            o = model.predict(r["img"], imgsz=args.imgsz, verbose=False)[0]
            boxes = o.boxes
            preds = [] if boxes is None else [[float(v) for v in bb] for bb in boxes.xyxy.cpu().numpy()]
            confs = [] if boxes is None else [float(c) for c in boxes.conf.cpu().numpy()]
        except Exception as e:
            out.append({**r["meta"], "err": str(e)[:60]}); continue
        best = max((iou(p, r["box"]) for p in preds), default=0.0)
        out.append({**r["meta"], "night": r["night"], "weather": r["weather"],
                    "max_conf": max(confs, default=0.0), "n_pred": len(preds),
                    "iou": float(best), "iou05": float(best >= 0.5)})
        if i % 200 == 0:
            print(i, round(np.mean([x.get("iou", 0) for x in out]), 3), flush=True)
    res = {"weights": args.weights, "airports": sorted(aps), "n": len(out),
           "elapsed_s": round(time.time() - t0, 1),
           "mean_iou": float(np.mean([x.get("iou", 0) for x in out])),
           "per_image": out}
    with open(os.path.join(args.out, "p6_records.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh)
    print("WROTE p6_records.json mean_iou=", res["mean_iou"], "n=", len(out))


if __name__ == "__main__":
    main()
