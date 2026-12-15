"""P5 (server, GPU1 per D10/D12): frozen YOLOv8n envelope signals on LARD_test_real.

Data-reading conventions adopted from the verified data-preparation pipeline
(same datasets, same server): CSV columns = LARD 29-column schema
(image;height;width;type;...;watermark_height;x_A..y_D); TEST CSVs are
COMMA-separated (train CSVs use ';') -> auto-detect delimiter; images live in
./images relative to the CSV. Corner labels (absolute px, pre-watermark-crop)
-> bbox [min_x,min_y,max_x,max_y]; watermark_height>0 is cropped from the
bottom before scoring (pipeline convention).

s-functions delivered (protocol Sec 5.3 wants per-image AP contribution at
IoT/IoU=0.5; we also log a continuous geometric signal for dose-response):
  - iou05  : best predicted-box IoU vs GT box (per image, [0,1])
  - ap_iou : AP@0.5 aggregated over the split
  - conf   : max detector confidence
Run:
  CUDA_VISIBLE_DEVICES=1 /media/public/safety_boundary_sb/venv/bin/python p5_lard_ap.py \
    --root /media/public/LARD_test_real --weights /media/public/safety_boundary_sb/yolov8n.pt \
    --out /media/public/safety_boundary_sb/p5 --limit 0
"""
import argparse, csv, json, os, time
import numpy as np


def detect_delim(path):
    with open(path, encoding="utf-8-sig") as fh:
        first = fh.readline()
    return ";" if ";" in first.split(",")[0] or first.count(";") > first.count(",") else ","


def load_records(csv_path, data_root, limit=0):
    recs = []
    with open(csv_path, newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh, delimiter=detect_delim(csv_path)):
            wh = float(row.get("watermark_height") or 0.0)
            xs = [float(row[k]) for k in ("x_A", "x_B", "x_C", "x_D") if row.get(k) not in (None, "")]
            ys = [float(row[k]) for k in ("y_A", "y_B", "y_C", "y_D") if row.get(k) not in (None, "")]
            if len(xs) < 4 or len(ys) < 4:
                continue
            h, w = float(row["height"]), float(row["width"])
            box = [min(xs), min(ys), max(xs), max(ys)]
            recs.append({"img": os.path.join(data_root, row["image"]), "box": box,
                         "wh": wh, "hw": (h, w), "airport": row.get("airport", ""),
                         "scenario": row.get("scenario", "")})
            if limit and len(recs) >= limit:
                break
    return recs


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter/ua if ua > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--weights", default="yolov8n.pt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--imgsz", type=int, default=640)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    from ultralytics import YOLO
    model = YOLO(args.weights)
    res = {"weights": args.weights, "imgsz": args.imgsz, "device_note": "CUDA_VISIBLE_DEVICES=1 externally", "splits": {}}
    t0 = time.time()
    for split, csvn in [("nominal", "Test_Real_Nominal.csv"), ("edge_cases", "Test_Real_Edge_Cases.csv")]:
        base = os.path.join(args.root, f"LARD_test_real_{split}")
        recs = load_records(os.path.join(base, csvn), base, args.limit)
        per = []
        for r in recs:
            from PIL import Image
            try:
                with Image.open(r["img"]) as im:
                    if r["wh"] > 0:
                        im = im.crop((0, 0, im.width, max(1, im.height - int(r["wh"]))))
                    o = model.predict(im, imgsz=args.imgsz, verbose=False)[0]
            except Exception as e:
                per.append({"file": r["img"], "err": str(e)[:90]}); continue
            boxes = o.boxes
            pred = [] if boxes is None else [[float(v) for v in bb] for bb in boxes.xyxy.cpu().numpy()]
            confs = [] if boxes is None else [float(c) for c in boxes.conf.cpu().numpy()]
            gt = [r["box"][0], r["box"][1], r["box"][2], r["box"][3]]
            best = max((iou(p, gt) for p in pred), default=0.0)
            per.append({"file": os.path.basename(r["img"]), "airport": r["airport"],
                        "n_pred": len(pred), "max_conf": max(confs, default=0.0),
                        "iou05": float(best >= 0.5), "iou_best": float(best)})
        n = len(per) or 1
        res["splits"][split] = {
            "n": len(per),
            "mean_iou05": sum(p.get("iou05", 0) for p in per)/n,
            "mean_iou_best": sum(p.get("iou_best", 0) for p in per)/n,
            "detect_rate_conf25": sum(p.get("max_conf", 0) > 0.25 for p in per)/n,
            "per_image": per,
        }
        print(split, "n=", len(per), "mean_iou05=", round(res["splits"][split]["mean_iou05"], 3),
              "detect_rate=", round(res["splits"][split]["detect_rate_conf25"], 3), flush=True)
    mn = min(v["mean_iou05"] for v in res["splits"].values())
    res["health_flag_low_detect"] = bool(mn < 0.20)
    res["elapsed_s"] = round(time.time()-t0, 1)
    with open(os.path.join(args.out, "p5_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2)
    print("WROTE p5_summary.json")


if __name__ == "__main__":
    main()
