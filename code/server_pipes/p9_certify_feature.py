"""P9 certification shell, route B (formal-shell selection note, 2026-11-04):
CLOSED-FORM feature-level certification of the frozen ResNet-50 + linear probe,
bridged to the factor space by an EMPIRICAL Lipschitz estimate measured on
adjacent severity levels of our own CIFAR-10-C suite (declared-scope data only;
no airport rendering involved).

Objects:
  phi = frozen backbone features (2048-d); (W,B) = ridge probe fitted ONCE on
  clean train (identical recipe/seed as p4 -> same model, no refitting).
  margin(x)   = z_y - max_k z_k ;  r_feat(x) = margin / ||W_y - W_k*||_1
                (exact certified L-inf feature radius for label constancy)
  step demand: moving one severity level (s -> s+1) displaces features by
  ||dphi||_inf; the empirical Lipschitz L_hat = q95(||dphi||_inf / ||dx||_inf)
  over sampled pairs gives r_feat >= L_hat * ||dx||_inf as a CERTIFIED-STEP
  condition for the image-space one-level perturbation, at the stated empirical
  confidence (labeled as empirical-Lipschitz bridging, i.e. the honest form of
  the c_g sub-debt; NOT a worst-case end-to-end certificate).

Run (server, venv GPU after D10 idle check):
  CUDA_VISIBLE_DEVICES=<k> venv/bin/python p9_certify_feature.py \
    --cifar /media/public/safety_boundary/data/cifar10/cifar-10-batches-py \
    --cc cifar10c_test --weights resnet50_weights.pth --out p9 --limit 400
"""
import argparse, json, os, pickle, time
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import models

DEV = "cuda" if torch.cuda.is_available() else "cpu"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(DEV)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(DEV)


def load_pickle_nhwc(path):
    d = pickle.load(open(path, "rb"), encoding="bytes")
    return np.ascontiguousarray(d[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)), np.array(d[b"labels"])


def prep(X):
    t = torch.from_numpy(X).permute(0, 3, 1, 2).float().to(DEV) / 255.0
    t = F.interpolate(t, size=224, mode="bilinear", align_corners=False)
    return (t - MEAN) / STD


@torch.no_grad()
def feats(featmod, X, batch=256):
    outs = []
    for i in range(0, len(X), batch):
        outs.append(featmod(prep(X[i:i + batch])).flatten(1).cpu().numpy())
    return np.concatenate(outs)


def fit_head(Phi, y, lam=1.0):
    Y = np.zeros((len(y), 10)); Y[np.arange(len(y)), y] = 1.0
    P = np.hstack([Phi.astype(np.float64), np.ones((len(Phi), 1))])
    Wb = np.linalg.solve(P.T @ P + lam * np.eye(P.shape[1]), P.T @ Y)
    return Wb[:-1].astype(np.float64), Wb[-1].astype(np.float64)


def certify(Phi, y, W, B):
    """per-image (correct, margin, r_feat, predicted label).
    r_feat = margin / ||W_y - W_k*||_1 : exact L-inf feature radius of label
    constancy for the linear head (certified, closed-form)."""
    Z = Phi @ W + B
    zy = Z[np.arange(len(y)), y]
    Z2 = Z.copy(); Z2[np.arange(len(y)), y] = -np.inf
    k = Z2.argmax(1)
    mk = Z2[np.arange(len(y)), k]
    l1 = np.abs(W[:, y] - W.T[k].T).sum(0)          # ||W_y - W_k||_1 per image
    margin = zy - mk
    r = np.where(margin > 0, margin / np.maximum(l1, 1e-12), 0.0)
    return (Z.argmax(1) == y), margin, r, Z.argmax(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cifar", required=True); ap.add_argument("--cc", required=True)
    ap.add_argument("--weights", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=400)
    ap.add_argument("--families", default="", help="space-separated subset for card-parallel shards")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    net = models.resnet50(pretrained=False)
    net.load_state_dict(torch.load(a.weights, map_location="cpu")); net.eval().to(DEV)
    for p in net.parameters(): p.requires_grad_(False)
    featmod = torch.nn.Sequential(*list(net.children())[:-1])
    t0 = time.time()
    # probe head: identical recipe to p4 (batches 1-5, first 20k)
    Xtr = []; ytr = []
    for k in (1, 2, 3, 4, 5):
        Xb, yb = load_pickle_nhwc(os.path.join(a.cifar, f"data_batch_{k}"))
        Xtr.append(Xb[:5000]); ytr.append(yb[:5000])
    Xtr = np.concatenate(Xtr); ytr = np.concatenate(ytr)
    Phi_tr = feats(featmod, Xtr)
    W, B = fit_head(Phi_tr, ytr)
    np.savez(os.path.join(a.out, "head_WB.npz"), W=W, B=B)
    print("head refit ok, feats", Phi_tr.shape, flush=True)
    yref = np.load(os.path.join(a.cc, "y_test.npz"))["y"]
    fams = sorted(f[:-4] for f in os.listdir(a.cc) if f.endswith(".npz") and f != "y_test.npz")
    if a.families:
        want = set(a.families.split())
        fams = [f for f in fams if f in want]
    cells = {}; Lhat_pairs = []
    for fam in fams:
        z = np.load(os.path.join(a.cc, fam + ".npz"))
        Phi = {}; DX = {}
        for s in range(1, 6):
            Xs = np.ascontiguousarray(z[f"sev{s}"][:a.limit]).astype(np.uint8)
            Phi[s] = feats(featmod, Xs)
            if s > 1:
                DX[s] = np.abs(Xs.astype(np.int16) - z[f"sev{s-1}"][:a.limit].astype(np.int16)).max((1, 2, 3)).astype(float)
        yy = yref[:a.limit]
        for s in range(1, 5):  # step s -> s+1 defined on levels 1..4
            ok, mg, r, _ = certify(Phi[s], yy, W, B)
            dphi = np.abs(Phi[s + 1] - Phi[s]).max(1)
            good = DX[s + 1] > 1e-6
            L = dphi[good] / DX[s + 1][good]
            Lhat_pairs.append(L)
            Lq = float(np.quantile(L, 0.95))
            demand = Lq * DX[s + 1]
            cert_ok = float(np.mean(ok & (r >= demand)))
            cells[f"{fam}_s{s}"] = {"acc": float(ok.mean()), "r_feat_p25": float(np.quantile(r, .25)),
                                    "L95": Lq, "demand_med": float(np.median(DX[s + 1] * Lq)),
                                    "certified_step_frac": cert_ok}
            print(fam, s, "acc", round(ok.mean(), 3), "certstep", round(cert_ok, 3), flush=True)
    Ll = np.concatenate(Lhat_pairs); 
    out = {"model": "frozen resnet50 + ridge probe (p4 recipe)", "limit_per_cell": a.limit,
           "bridge": "empirical Lipschitz q95 over adjacent-severity pairs (c_g sub-debt, empirical form)",
           "global_L_q50_q95_q99": [float(np.quantile(Ll, q)) for q in (.5, .95, .99)],
           "n_pairs": int(len(Ll)), "cells": cells, "elapsed_s": round(time.time() - t0, 1)}
    json.dump(out, open(os.path.join(a.out, "p9_certify.json"), "w"), indent=1)
    print("WROTE p9_certify.json", out["global_L_q50_q95_q99"], flush=True)


if __name__ == "__main__":
    main()
