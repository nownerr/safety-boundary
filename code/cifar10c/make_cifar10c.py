"""P3: build CIFAR-10-C-style corruption suite locally (protocol §5.2 says we
re-implement the corruption suite ourselves; server has no internet).

Input : cifar-10 test batch (unpickle from the official batches dir pulled by scp)
Output: npz per corruption family, 15 families x 5 severities, test set only
        (10k x 32x32x3 -> ~0.6 GB as uint8; npz so no h5py needed on server).
Usage : D:/LabEnv/sb/Scripts/python.exe make_cifar10c.py --in <cifar-10-batches-py> --out <dir>
"""
import argparse, os, pickle
import numpy as np
from imagecorruptions import corrupt

CORRUPTIONS = ["gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur",
               "glass_blur", "motion_blur", "zoom_blur", "snow", "frost", "fog",
               "brightness", "contrast", "elastic_transform", "pixelate",
               "jpeg_compression"]  # canonical CIFAR-10-C 15 (verified against imagecorruptions 1.5)


def load_test(in_dir):
    p = os.path.join(in_dir, "test_batch")
    with open(p, "rb") as fh:
        d = pickle.load(fh, encoding="bytes")
    X = d[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    y = np.array(d[b"labels"])
    return X, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="indir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="smoke: first N images")
    ap.add_argument("--only", default="", help="single corruption family")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    X, y = load_test(args.indir)
    if args.limit:
        X, y = X[: args.limit], y[: args.limit]
    np.savez_compressed(os.path.join(args.out, "y_test.npz"), y=y)
    for c in ([args.only] if args.only else CORRUPTIONS):
        fns = os.path.join(args.out, f"{c}.npz")
        if os.path.exists(fns):
            print("skip", c); continue
        levels = []
        for s in range(1, 6):
            arr = np.empty_like(X)
            for i in range(len(X)):
                arr[i] = corrupt(X[i], corruption_name=c, severity=s)
            levels.append(arr)
            print(c, "severity", s, "done", flush=True)
        np.savez_compressed(fns, **{f"sev{i+1}": lv for i, lv in enumerate(levels)})
    print("CIFAR10C_TEST built at", args.out)


if __name__ == "__main__":
    main()
