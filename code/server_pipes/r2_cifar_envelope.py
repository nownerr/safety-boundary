"""R2 (reviewer experimental fix #2/#5): ACTUAL boundary search on a real frozen
model over a continuous multi-corruption factor space, equal-budget baselines,
oracle-grid audit. Closes "Alg. 1 was never run on CIFAR-10-C".

Pre-registered protocol (fixed in this header BEFORE first run):
- F=[0,1]^3, axes (gaussian_noise, fog, brightness). Each axis maps linearly to
  severity levels clean..sev4; adjacent levels pixel-blended (monotone deepening).
- Model: frozen ResNet-50 (ImageNet weights, never retrained) + ridge probe head
  fitted ONCE on 10k clean TRAIN frames at the feature layer, then frozen.
  Same recipe as P4 (which reported clean test acc 0.896).
- Oracle p(f): correctness fraction on a fixed 200-image TEST subset, full
  resolution. The 4^3=64 oracle grid is evaluation ground truth; no searcher
  ever queries it. tau = 0.85 * p(clean corner).
- Budget: every searcher gets B=400 field points in the Bernoulli units used by
  Algorithm 1 / baselines; each distinct point's empirical rate is estimated
  from NFR=10 random test frames (realized distinct points cached and counted,
  so slack is visible per method, not hidden).
- Risk (Thm 1 form): R = E[1{f in S}(1-p(f)) + 1{f not in S}p(f)] over the
  oracle grid; false-safe mass = mean(P & (p<tau)); volume = mean(P);
  Dice vs the oracle safe set.

Run on server after D10 idle check:
  cd /media/public/safety_boundary_sb
  CUDA_VISIBLE_DEVICES=<k> venv/bin/python pipes/r2_cifar_envelope.py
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
t0 = time.time()


def find_cifar():
    roots = ["/media/public/safety_boundary/data/cifar10", "/media/public/CIFAR10", BASE]
    for r_ in roots:
        for p_ in glob.glob(os.path.join(r_, "**", "test_batch"), recursive=True):
            dd = os.path.dirname(p_)
            if os.path.exists(os.path.join(dd, "data_batch_1")):
                return dd
    raise SystemExit("CIFAR root not found")


CIF = find_cifar()
net = models.resnet50(weights=None)
net.load_state_dict(torch.load(f"{BASE}/resnet50_weights.pth", map_location="cpu",
                               weights_only=True))
net.eval().to(DEV)
_kids = list(net.children())
FM = torch.nn.Sequential(*_kids[:-2])   # stem..layer4 -> [n,2048,7,7]
AGG = _kids[-2]                          # AdaptiveAvgPool2d(1)


@torch.no_grad()
def features(Xf32):
    outs = []
    for i in range(0, len(Xf32), 64):
        t = torch.from_numpy(np.clip(Xf32[i:i + 64], 0, 255)).permute(0, 3, 1, 2).float()
        t = F.interpolate(t, size=224, mode="bilinear", align_corners=False)
        t = t.to(DEV) / 255.0
        t = (t - MEAN) / STD
        outs.append(AGG(FM(t)).flatten(1).cpu().numpy())
    return np.concatenate(outs).astype(np.float32)


HEADF = f"{BASE}/r2/head_WB.npz"
os.makedirs(f"{BASE}/r2", exist_ok=True)
if os.path.exists(HEADF):
    h = np.load(HEADF); W, BIAS = h["W"].astype(np.float32), h["B"].astype(np.float32)
else:
    Xt, yt = [], []
    for b in range(1, 6):
        db = pickle.load(open(os.path.join(CIF, f"data_batch_{b}"), "rb"), encoding="bytes")
        Xt.append(db[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)[:2000])
        yt.append(np.array(db[b"labels"])[:2000])
    Xt = np.ascontiguousarray(np.concatenate(Xt).astype(np.float32)); yt = np.concatenate(yt)
    Phi = features(Xt)
    Y1 = np.eye(10, dtype=np.float32)[yt]
    A = Phi.T @ Phi + 50.0 * np.eye(2048, dtype=np.float32)
    W = np.linalg.solve(A, Phi.T @ Y1).astype(np.float32); BIAS = np.zeros(10, np.float32)
    np.savez(HEADF, W=W, B=BIAS)


def predict_ok(Xf32, y):
    Z = features(Xf32) @ W + BIAS
    return (Z.argmax(1) == y).astype(np.float64)


dte = pickle.load(open(os.path.join(CIF, "test_batch"), "rb"), encoding="bytes")
Xte = dte[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
CLEAN = np.ascontiguousarray(Xte[:NIMG]).astype(np.float32)
Y = np.array(dte[b"labels"])[:NIMG]

TAB = {}
for fam in FAMS:
    z = np.load(f"{BASE}/cifar10c_test/{fam}.npz")
    TAB[fam] = [CLEAN] + [np.ascontiguousarray(z[f"sev{s}"][:NIMG]).astype(np.float32)
                          for s in range(1, 5)]


def corrupt(f):
    X = CLEAN
    for k, fam in enumerate(FAMS):
        s = float(f[k]) * 4.0
        lo = int(np.floor(s)); fr = s - lo
        a, b = TAB[fam][min(lo, 4)], TAB[fam][min(lo + 1, 4)]
        X = (1 - fr) * a + fr * b
    return X


def p_full(f):
    return float(predict_ok(corrupt(f), Y).mean())


axg = np.linspace(0, 1, 4)
G = np.stack(np.meshgrid(*([axg] * 3), indexing="ij"), -1).reshape(-1, 3)
ref_p = np.array([p_full(f) for f in G])
TAU = 0.85 * float(ref_p[0])
true_safe = ref_p >= TAU
print(f"[{round(time.time()-t0,1)}s] oracle grid done: clean={ref_p[0]:.4f} tau={TAU:.4f} "
      f"safe_frac={float(true_safe.mean()):.3f}", flush=True)


class RealField:
    d = 3
    tau = TAU

    def __init__(self, seed):
        self.cache = {}
        self.rng = np.random.default_rng(500 + seed)

    def p(self, pts):
        pts = np.atleast_2d(pts)
        out = np.empty(len(pts))
        for i, fi in enumerate(pts):
            key = tuple(np.round(fi, 3))
            if key in self.cache:
                out[i] = self.cache[key]
                continue
            idx = self.rng.choice(NIMG, NFR, replace=False)
            v = float(predict_ok(corrupt(fi)[idx], Y[idx]).mean())
            self.cache[key] = v
            out[i] = v
        return out


sys.path.insert(0, f"{BASE}/pipes")
from search import run_search, classifier
from baselines import uniform_grid, random_search
try:
    from baselines import gpuci as _gpuci
except Exception:
    _gpuci = None


def evaluate(fn, name, field):
    P = np.asarray(fn(G, 0.0)).astype(bool)
    fs = float(np.mean(P & (ref_p < TAU)))
    vol = float(P.mean())
    dice = float((2 * (P & true_safe).sum()) / max(1e-9, P.sum() + true_safe.sum()))
    risk = float(np.mean(np.where(P, 1 - ref_p, ref_p)))
    no = len(field.cache)
    row = {"method": name, "dice": round(dice, 4), "false_safe_mass": round(fs, 4),
           "claimed_vol": round(vol, 4), "risk_R": round(risk, 4),
           "observations": no, "frames": no * NFR}
    print("  ", row, flush=True)
    return row


rows = []
f1 = RealField(3)
lv, _rem = run_search(f1, BUD, np.random.default_rng(3), n_init_axis=4, n0=2,
                      h_min=1 / 32.0, chunk=16)
rows.append(evaluate(classifier(lv, TAU), "ours-leaf-A", f1))
f2 = RealField(5)
rows.append(evaluate(uniform_grid(f2, BUD, np.random.default_rng(5))[0], "uniform-grid", f2))
f3 = RealField(6)
rows.append(evaluate(random_search(f3, BUD, np.random.default_rng(6))[0], "random", f3))
if _gpuci is not None:
    try:
        f4 = RealField(7)
        rows.append(evaluate(_gpuci(f4, BUD, np.random.default_rng(7))[0], "GP-UCI", f4))
    except Exception as e:
        rows.append({"method": "GP-UCI", "error": str(e)[:140]})
f5 = RealField(8)
rows.append(evaluate(lambda Gg, lam=0.0: np.ones(len(Gg), bool), "always-safe", f5))
f6 = RealField(9)
rows.append(evaluate(lambda Gg, lam=0.0: np.zeros(len(Gg), bool), "always-empty", f6))

out = {"clean_acc_subset": float(ref_p[0]), "tau": float(TAU), "nimg": NIMG,
       "frames_per_obs": NFR, "nominal_budget": BUD,
       "safe_frac_true": float(true_safe.mean()),
       "ref_p": [round(float(x), 4) for x in ref_p],
       "grid_f": [[round(float(x), 3) for x in q] for q in G],
       "rows": rows, "elapsed_s": round(time.time() - t0, 1),
       "note": "frozen ResNet-50 + ridge probe; continuous joint-corruption 3-axis "
               "envelope; oracle 4^3 grid unseen by all searchers; equal nominal "
               "budgets in Bernoulli units, realized observations/frames reported"}
json.dump(out, open(f"{BASE}/r2/r2_summary.json", "w"), indent=1)
print(f"WROTE r2/r2_summary.json in {round(time.time()-t0,1)}s", flush=True)
