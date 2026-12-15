"""R5 (reviewer qw (b) "combination necessity" + KI "give GP the same calibration",
on the REAL model field): equalize the calibration device across four searchers and
ask whether budgeted active search adds anything once CRC is held fixed.

Design. Same continuous 3-axis joint-corruption field and same 125-cell oracle grid
as R2c (real frozen ResNet-50 + ridge probe; oracle p = correctness on 200 frames).
Each searcher produces a base claim function; we then apply the SAME conservative
device to all of them:
  - erosion family: Ŝ_λ = morphological erosion of the base claim by Chebyshev
    radius λ (a point is claimed only if the base claim holds at all 27 offsets of
    a ±λ box). This works for ANY set estimator (leaf, NN-grid, GP threshold),
    so the calibration lever is identical across methods — no method gets a
    privileged representation.
  - CRC selection: smallest λ on a fixed grid whose bound (n/(n+1))(R̂+1/(n+1))
    ≤ α₁ on the 64-cell calibration half, with R̂ = mean 1{claim}(1−p) using the
    real measured p. Certified iff such λ exists.
Reported on the 61-cell evaluation half: Dice, false-safe mass, claimed volume, λ*,
certified?, and the realized frame cost of the base search.

Reading. If grid+CRC matches ours+CRC on Dice at equal budget, active search is NOT
necessary for the guarantee and we say so; if ours wins, the search layer earns its
place. Either way the guarantee layer is shown portable — the honest decomposition
of the contribution.
"""
import glob, json, os, pickle, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import models

DEV = "cuda" if torch.cuda.is_available() else "cpu"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(DEV)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(DEV)
FAMS = ["gaussian_noise", "fog", "brightness"]
BASE = "/media/public/safety_boundary_sb"
NIMG, NFR, BUD = 200, 10, 400
ALPHA1 = 0.05
LAMS = (0.0, 0.02, 0.05, 0.08, 0.12, 0.18, 0.25, 0.35, 0.5)
t0 = time.time()


def find_cifar():
    for r_ in ["/media/public/safety_boundary/data/cifar10", "/media/public/CIFAR10", BASE]:
        for p_ in glob.glob(os.path.join(r_, "**", "test_batch"), recursive=True):
            if os.path.exists(os.path.join(os.path.dirname(p_), "data_batch_1")):
                return os.path.dirname(p_)
    raise SystemExit("CIFAR not found")


CIF = find_cifar()
net = models.resnet50(weights=None)
net.load_state_dict(torch.load(f"{BASE}/resnet50_weights.pth", map_location="cpu", weights_only=True))
net.eval().to(DEV)
_k = list(net.children()); FM = torch.nn.Sequential(*_k[:-2]); AGG = _k[-2]


@torch.no_grad()
def features(Xf32):
    outs = []
    for i in range(0, len(Xf32), 64):
        t = torch.from_numpy(np.clip(Xf32[i:i + 64], 0, 255)).permute(0, 3, 1, 2).float()
        t = F.interpolate(t, size=224, mode="bilinear", align_corners=False).to(DEV) / 255.0
        outs.append(AGG(FM((t - MEAN) / STD)).flatten(1).cpu().numpy())
    return np.concatenate(outs).astype(np.float32)


h = np.load(f"{BASE}/r2/head_WB.npz"); W, BIAS = h["W"].astype(np.float32), h["B"].astype(np.float32)
dte = pickle.load(open(os.path.join(CIF, "test_batch"), "rb"), encoding="bytes")
CLEAN = np.ascontiguousarray(dte[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)[:NIMG]).astype(np.float32)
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


def ok_frames(idx, f):
    Z = features(corrupt(f)[idx]) @ W + BIAS
    return (Z.argmax(1) == Y[idx])


def p_full(f):
    return float(ok_frames(np.arange(NIMG), f).mean())


axg = np.linspace(0, 1, 5)
G = np.stack(np.meshgrid(*([axg] * 3), indexing="ij"), -1).reshape(-1, 3)
ref_p = np.array([p_full(f) for f in G])
TAU = 0.85 * float(ref_p[0])
true_safe = ref_p >= TAU
print(f"[{round(time.time()-t0,1)}s] oracle 125 cells: clean={ref_p[0]:.4f} tau={TAU:.4f} safe={true_safe.mean():.3f}", flush=True)


class RealField:
    d = 3
    tau = TAU
    def __init__(self, seed):
        self.cache = {}; self.rng = np.random.default_rng(700 + seed)
    def p(self, pts):
        pts = np.atleast_2d(pts); out = np.empty(len(pts))
        for i, fi in enumerate(pts):
            key = tuple(np.round(fi, 3))
            if key in self.cache:
                out[i] = self.cache[key]; continue
            idx = self.rng.choice(NIMG, NFR, replace=False)
            v = float(ok_frames(idx, fi).mean())
            self.cache[key] = v; out[i] = v
        return out


sys.path.insert(0, f"{BASE}/pipes")
from search import run_search, classifier
from baselines import uniform_grid, random_search, gpuci

# ---- shared calibration/evaluation split of the oracle grid
perm = np.random.default_rng(11).permutation(len(G))
cal_idx, ev_idx = perm[:64], perm[64:]
p_cal, p_ev = ref_p[cal_idx], ref_p[ev_idx]
safe_ev = true_safe[ev_idx]
Gcal, Gv = G[cal_idx], G[ev_idx]

# ---- the ONE conservative device: morphological erosion by Chebyshev radius lam
OFFS = np.stack(np.meshgrid(*([[-1.0, 0.0, 1.0]] * 3), indexing="ij"), -1).reshape(-1, 3)


def eroded(base_fn, lam):
    """claim at x iff base claim holds at all 27 offsets of a ±lam box (lam=0 -> base)."""
    if lam <= 0:
        return lambda Q: np.asarray(base_fn(Q, 0.0)).astype(bool)
    def fn(Q):
        Q = np.atleast_2d(Q)
        acc = np.ones(len(Q), bool)
        for o in OFFS:
            acc &= np.asarray(base_fn(np.clip(Q + lam * o, 0, 1), 0.0)).astype(bool)
        return acc
    return fn


def crc_select(base_fn):
    """smallest lam whose CRC bound on the cal half meets ALPHA1; R̂ = mean 1{claim}(1−p)."""
    n = len(Gcal)
    for lam in LAMS:
        fn = eroded(base_fn, lam)
        claim = fn(Gcal)
        Rhat = float(np.mean(np.where(claim, 1 - p_cal, 0.0)))
        bound = (n / (n + 1.0)) * (Rhat + 1.0 / (n + 1.0))
        if bound <= ALPHA1:
            return lam, True, bound, Rhat
    lam = LAMS[-1]
    fn = eroded(base_fn, lam)
    Rhat = float(np.mean(np.where(fn(Gcal), 1 - p_cal, 0.0)))
    return lam, False, (n / (n + 1.0)) * (Rhat + 1.0 / (n + 1.0)), Rhat


def score(name, base_fn, obs):
    lam, cert, bound, Rhat = crc_select(base_fn)
    P = eroded(base_fn, lam)(Gv)
    fs = float(np.mean(P & (p_ev < TAU)))
    dice = float((2 * (P & safe_ev).sum()) / max(1e-9, P.sum() + safe_ev.sum()))
    row = {"method": name, "lam": lam, "certified": cert, "crc_bound": round(float(bound), 4),
           "Rhat_cal": round(Rhat, 4), "dice": round(dice, 4), "false_safe": round(fs, 4),
           "vol": round(float(P.mean()), 4), "observations": obs, "frames": obs * NFR}
    print("  ", row, flush=True)
    return row


rows = []
f1 = RealField(3); lv, _ = run_search(f1, BUD, np.random.default_rng(3), n_init_axis=4, n0=2, h_min=1/48., chunk=16)
rows.append(score("ours-leaf+CRC", classifier(lv, TAU), len(f1.cache)))
f2 = RealField(5); rows.append(score("uniform-grid+CRC", uniform_grid(f2, BUD, np.random.default_rng(5))[0], len(f2.cache)))
f3 = RealField(6); rows.append(score("random+CRC", random_search(f3, BUD, np.random.default_rng(6))[0], len(f3.cache)))
try:
    f4 = RealField(7); rows.append(score("GP-UCI+CRC", gpuci(f4, BUD, np.random.default_rng(7))[0], len(f4.cache)))
except Exception as e:
    rows.append({"method": "GP-UCI+CRC", "error": str(e)[:140]})
# trivial reference: whole-space claim eroded by the same device (CRC-without-search)
rows.append(score("all-safe+CRC (no search)", lambda Q, lam=0.0: np.ones(len(np.atleast_2d(Q)), bool), 0))

out = {"tau": float(TAU), "alpha1": ALPHA1, "lams": list(LAMS), "budget": BUD, "nimg": NIMG,
       "n_cal": len(Gcal), "n_eval": len(Gv), "rows": rows, "elapsed_s": round(time.time() - t0, 1),
       "note": "identical erosion+CRC device across all searchers on the real frozen-model field; "
               "isolates whether budgeted active search adds value once calibration is equalized"}
json.dump(out, open(f"{BASE}/r2/r5_crc_ablation.json", "w"), indent=1)
print(f"WROTE r2/r5_crc_ablation.json in {round(time.time()-t0,1)}s", flush=True)
