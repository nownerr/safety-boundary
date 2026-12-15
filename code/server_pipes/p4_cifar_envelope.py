"""P4 (server, GPU1 per D13/D10): frozen-ResNet-50 envelope signals on CIFAR-10(-C).

FROZEN-MODEL PROTOCOL (corrected 2026-11-04): ImageNet-pretrained ResNet-50 cannot
argmax onto CIFAR-10 indices (clean acc was 0.0). Fix inside the frozen premise
(standard frozen-feature practice): backbone FROZEN (eval mode, BN running stats,
requires_grad=False); a LINEAR HEAD is fitted in closed form (ridge) on features of
the CLEAN training set exactly once, then frozen for all envelope evaluation. The
backbone is never retrained; corruption axes and the envelope never touch the head fit.

Layouts pinned (verified 2026-11-04):
  - CIFAR pickle batch[b'data']  -> reshape(N,3,32,32) = NCHW  -> transpose to NHWC
  - cifar10c_test *.npz sev{i}   -> NHWC (written by make_cifar10c.py) -> used as-is
  prep() takes NHWC uint8, does permute->NCHW, GPU resize 32->224, ImageNet normalize.

Run (server):
  CUDA_VISIBLE_DEVICES=1 ~/anaconda3/envs/pytorch/bin/python \
    p4_cifar_envelope.py --cifar /media/public/safety_boundary/data/cifar10/cifar-10-batches-py \
    --cc /media/public/safety_boundary_sb/cifar10c_test \
    --weights /media/public/safety_boundary_sb/resnet50_weights.pth \
    --out /media/public/safety_boundary_sb/p4 --limit 1000
"""
import argparse, json, os, pickle, time
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import models

DEV = "cuda" if torch.cuda.is_available() else "cpu"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(DEV)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(DEV)


def load_pickle_batch_nhwc(path):
    with open(path, "rb") as fh:
        d = pickle.load(fh, encoding="bytes")
    X = d[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)  # NCHW -> NHWC uint8
    return np.ascontiguousarray(X), np.array(d[b"labels"])


def prep(X_nhwc):
    t = torch.from_numpy(X_nhwc).permute(0, 3, 1, 2).float().to(DEV) / 255.0
    t = F.interpolate(t, size=224, mode="bilinear", align_corners=False)
    return (t - MEAN) / STD


@torch.no_grad()
def feats(featmod, X_nhwc, batch=256):
    outs = []
    for i in range(0, len(X_nhwc), batch):
        f = featmod(prep(X_nhwc[i:i + batch])).flatten(1)
        outs.append(f.cpu().numpy())
    return np.concatenate(outs)


@torch.no_grad()
def top1(featmod, X_nhwc, y, W, B, batch=256):
    correct = 0
    for i in range(0, len(X_nhwc), batch):
        f = featmod(prep(X_nhwc[i:i + batch])).flatten(1)
        logits = (f.cpu().numpy() @ W + B)
        correct += (logits.argmax(1) == y[i:i + batch]).sum()
    return float(correct) / len(y)


def fit_linear_head(Phi, y10, lam=1.0):
    Y = np.zeros((len(y10), 10), dtype=np.float64)
    Y[np.arange(len(y10)), y10] = 1.0
    P = np.hstack([Phi.astype(np.float64), np.ones((len(Phi), 1))])
    A = P.T @ P + lam * np.eye(P.shape[1])
    Wb = np.linalg.solve(A, P.T @ Y)
    return Wb[:-1].astype(np.float32), Wb[-1].astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cifar", required=True)
    ap.add_argument("--cc", default="")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=1000)
    ap.add_argument("--families", default="", help="comma-separated subset for card-parallel shards")
    ap.add_argument("--train_sub", type=int, default=20000, help="clean-train imgs for head fit")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    net = models.resnet50(pretrained=False)
    net.load_state_dict(torch.load(args.weights, map_location="cpu"))
    net.eval().to(DEV)
    for p in net.parameters():
        p.requires_grad_(False)
    featmod = torch.nn.Sequential(*list(net.children())[:-1])  # keep avgpool, drop fc -> (N,2048)
    print("model: resnet50 frozen on", DEV, flush=True)

    t0 = time.time()
    Xtr, ytr = load_pickle_batch_nhwc(os.path.join(args.cifar, "data_batch_1"))
    if Xtr.shape[0] > args.train_sub:
        Xtr = Xtr[:args.train_sub]; ytr = ytr[:args.train_sub]
    Phi_tr = feats(featmod, Xtr)
    W, B = fit_linear_head(Phi_tr, ytr)
    print("head fitted, feats", Phi_tr.shape, "dim", Phi_tr.shape[1], flush=True)

    Xte, yte = load_pickle_batch_nhwc(os.path.join(args.cifar, "test_batch"))
    a_clean = top1(featmod, Xte, yte, W, B)
    res = {"baseline_clean_acc": a_clean, "tau_pilot_0.85x": 0.85 * a_clean,
           "head": "ridge linear probe on frozen resnet50 feats (fit once on clean train)",
           "device": DEV, "limit_per_cell": args.limit, "train_sub": int(Phi_tr.shape[0]),
           "elapsed_s": round(time.time() - t0, 1), "axes": {}}
    print("clean acc:", a_clean, flush=True)

    if args.cc and os.path.isdir(args.cc):
        yref = np.load(os.path.join(args.cc, "y_test.npz"))["y"]
        fams = sorted(f[:-4] for f in os.listdir(args.cc) if f.endswith(".npz") and f != "y_test.npz")
        for fam in fams:
            z = np.load(os.path.join(args.cc, fam + ".npz"))
            for s in range(1, 6):
                full = np.ascontiguousarray(z[f"sev{s}"]).astype(np.uint8)  # NHWC
                Xc = full[:args.limit] if args.limit else full
                yy = yref[:len(Xc)]
                a = top1(featmod, Xc, yy, W, B)
                res["axes"][f"{fam}_s{s}"] = float(a)
                print(fam, s, round(a, 4), flush=True)
    res["elapsed_s"] = round(time.time() - t0, 1)
    with open(os.path.join(args.out, "p4_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2)
    print("WROTE", os.path.join(args.out, "p4_summary.json"))


if __name__ == "__main__":
    main()
