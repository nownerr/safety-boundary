"""R12 (server, card 1 only): export per-frame oracle outcome matrices for the
125-cell continuous CIFAR field under TWO frozen backbones:
  - ResNet-50 + ridge probe (same head_WB.npz as R2c -> identical field)
  - ResNet-101 + ridge probe fitted once on 10k clean train frames (same
    protocol and lambda=50 as R2, new head saved as head_WB_r101.npz)
No search runs here: outputs let ALL seed-replication / oracle-noise-injection /
cross-backbone envelope analyses replay on local CPU.
Outputs (BASE/r12/):
  grid125.npz            G(125x3), ref_p50, ok50(125x200), ref_p101, ok101
  r12_meta.json          taus, cleans, safe fracs, elapsed
"""
import glob, json, os, pickle, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import models

DEV = "cuda"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(DEV)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(DEV)
FAMS = ["gaussian_noise", "fog", "brightness"]
BASE = "/media/public/safety_boundary_sb"
OUTD = f"{BASE}/r12"
os.makedirs(OUTD, exist_ok=True)
NIMG, NFR = 200, 50
t0 = time.time()


def find_cifar():
    for r_ in ["/media/public/safety_boundary/data/cifar10", "/media/public/CIFAR10", BASE]:
        for p_ in glob.glob(os.path.join(r_, "**", "test_batch"), recursive=True):
            if os.path.exists(os.path.join(os.path.dirname(p_), "data_batch_1")):
                return os.path.dirname(p_)
    raise SystemExit("CIFAR not found")


CIF = find_cifar()


def build(net_ckpt, kind):
    if kind == "resnet":
        net = models.resnet50(weights=None) if "resnet50" in net_ckpt else models.resnet101(weights=None)
        net.load_state_dict(torch.load(net_ckpt, map_location="cpu", weights_only=True))
        net.eval().to(DEV)
        _k = list(net.children())
        FM = torch.nn.Sequential(*_k[:-2])
        AGG = _k[-2]
    elif kind == "convnext":
        net = models.convnext_tiny(weights=None)
        net.load_state_dict(torch.load(net_ckpt, map_location="cpu", weights_only=True))
        net.eval().to(DEV)
        FM = net.features
        AGG = torch.nn.AdaptiveAvgPool2d(1)
    else:
        raise ValueError(kind)

    @torch.no_grad()
    def features(Xf32):
        outs = []
        for i in range(0, len(Xf32), 64):
            t = torch.from_numpy(np.clip(Xf32[i:i + 64], 0, 255)).permute(0, 3, 1, 2).float()
            t = F.interpolate(t, size=224, mode="bilinear", align_corners=False).to(DEV) / 255.0
            outs.append(AGG(FM((t - MEAN) / STD)).flatten(1).cpu().numpy())
        return np.concatenate(outs).astype(np.float32)
    return features


# data
dte = pickle.load(open(os.path.join(CIF, "test_batch"), "rb"), encoding="bytes")
Xte = dte[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
CLEAN = np.ascontiguousarray(Xte[:NIMG]).astype(np.float32)
Y = np.array(dte[b"labels"])[:NIMG]
TAB = {}
for fam in FAMS:
    z = np.load(f"{BASE}/cifar10c_test/{fam}.npz")
    TAB[fam] = [CLEAN] + [np.ascontiguousarray(z[f"sev{s}"][:NIMG]).astype(np.float32) for s in range(1, 5)]


def corrupt(f):
    X = CLEAN
    for k, fam in enumerate(FAMS):
        s = float(f[k]) * 4.0
        lo = int(np.floor(s)); fr = s - lo
        X = (1 - fr) * TAB[fam][min(lo, 4)] + fr * TAB[fam][min(lo + 1, 4)]
    return X


axg = np.linspace(0, 1, 5)
G = np.stack(np.meshgrid(*([axg] * 3), indexing="ij"), -1).reshape(-1, 3)

# ridge head: reuse if present else fit on 10k clean train (lambda=50, same as R2)
def get_head(tag, feats):
    hf = f"{OUTD}/head_WB_{tag}.npz"
    if tag == "r50" and os.path.exists(f"{BASE}/r2/head_WB.npz"):
        h = np.load(f"{BASE}/r2/head_WB.npz")
        return h["W"].astype(np.float32), h["B"].astype(np.float32)
    if os.path.exists(hf):
        h = np.load(hf); return h["W"].astype(np.float32), h["B"].astype(np.float32)
    Xt, yt = [], []
    for b in range(1, 6):
        db = pickle.load(open(os.path.join(CIF, f"data_batch_{b}"), "rb"), encoding="bytes")
        Xt.append(db[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)[:2000])
        yt.append(np.array(db[b"labels"])[:2000])
    Xt = np.ascontiguousarray(np.concatenate(Xt).astype(np.float32)); yt = np.concatenate(yt)
    Phi = feats(Xt)
    Y1 = np.eye(10, dtype=np.float32)[yt]
    A = Phi.T @ Phi + 50.0 * np.eye(Phi.shape[1], dtype=np.float32)
    W = np.linalg.solve(A, Phi.T @ Y1).astype(np.float32); BIAS = np.zeros(10, np.float32)
    np.savez(hf, W=W, B=BIAS)
    return W, BIAS


meta = {}
store = {"G": G.astype(np.float32)}
BB = [("r50", f"{BASE}/resnet50_weights.pth", "resnet"),
      ("r101", os.path.expanduser("~/.cache/torch/hub/checkpoints/resnet101-63fe2227.pth"), "resnet"),
      ("cnxt", f"{BASE}/r12/convnext_tiny-983f1562.pth", "convnext")]
for tag, ckpt, kind in BB:
    feats = build(ckpt, kind)
    W, BIAS = get_head(tag, feats)
    ok = np.zeros((len(G), NIMG), dtype=np.int8)
    ref = np.zeros(len(G), np.float32)
    for i, f in enumerate(G):
        X = corrupt(f)
        Z = feats(X) @ W + BIAS
        o = (Z.argmax(1) == Y)
        ok[i] = o.astype(np.int8); ref[i] = o.mean()
    tau = 0.85 * float(ref[np.argmin(np.abs(G.sum(1)))])  # clean cell = first (0,0,0)
    tau = 0.85 * float(ref[0])
    store[f"ref_{tag}"] = ref
    store[f"ok_{tag}"] = ok
    safe = ref >= tau
    meta[tag] = {"clean": float(ref[0]), "tau": tau, "safe_frac": float(safe.mean())}
    print(f"[{tag}] clean={ref[0]:.4f} tau={tau:.4f} safe={safe.mean():.3f} elapsed={time.time()-t0:.0f}s", flush=True)

np.savez_compressed(f"{OUTD}/grid125.npz", **store)
meta["elapsed_s"] = round(time.time() - t0, 1)
meta["note"] = "R12 export: per-frame oracle matrices, continuous 3-axis 5^3 grid, NIMG=200; r50 field identical to R2c oracle"
json.dump(meta, open(f"{OUTD}/r12_meta.json", "w"), indent=1)
print("WROTE", f"{OUTD}/grid125.npz", meta["elapsed_s"], "s", flush=True)
