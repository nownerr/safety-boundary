"""R2b (reviewer experimental fixes #2/#5/#7, second pass): actual envelope
SEARCH on the real frozen model, now with (i) route B = CRC-calibrated erosion
(chosen on a calibration half of the oracle grid, evaluated on the held-out
half — the grid has real measured p from 200 frames per cell, so CRC is
executable here, unlike single-sample §6.4 frames), (ii) a budget-quality sweep
(ours vs grid vs random at B in {100,200,400,800} observations), (iii) GP-UCI
baseline (sklearn 1.5.2 installed offline).

Same pre-registered mechanics as R2 header. Dice/volume/risk/false-safe are
computed on the EVAL half only. Report realizes the point honestly: at equal
nominal budgets route-A leaf estimates over-claim (the R2 first pass showed
vol=1.0 at B=400 — a genuine finding, the conservative arm is what the paper
main-routes); route B should recover a non-degenerate envelope; the sweep gives
the budget-quality curve for Fig. 6b.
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
NIMG, NFR = 200, 10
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


def p_full(f):
    Z = features(corrupt(f)) @ W + BIAS
    return float((Z.argmax(1) == Y).mean())


axg = np.linspace(0, 1, 4)
G = np.stack(np.meshgrid(*([axg] * 3), indexing="ij"), -1).reshape(-1, 3)
ref_p = np.array([p_full(f) for f in G])
TAU = 0.85 * float(ref_p[0])
true_safe = ref_p >= TAU
print(f"[{round(time.time()-t0,1)}s] grid clean={ref_p[0]:.4f} tau={TAU:.4f} safe_frac={true_safe.mean():.3f}", flush=True)


class RealField:
    d, tau = 3, TAU
    def __init__(self, seed):
        self.cache = {}; self.rng = np.random.default_rng(500 + seed)
    def p(self, pts):
        pts = np.atleast_2d(pts); out = np.empty(len(pts))
        for i, fi in enumerate(pts):
            key = tuple(np.round(fi, 3))
            if key in self.cache:
                out[i] = self.cache[key]; continue
            idx = self.rng.choice(NIMG, NFR, replace=False)
            Z = features(corrupt(fi)[idx]) @ W + BIAS
            v = float((Z.argmax(1) == Y[idx]).mean())
            self.cache[key] = v; out[i] = v
        return out


sys.path.insert(0, f"{BASE}/pipes")
from search import run_search, classifier, crc_calibrate
from baselines import uniform_grid, random_search, gpuci

# calibration/eval split of the oracle grid (CRC needs p; we use the CAL half's
# true p — legitimate because every cell has a real 200-frame estimate)
split_rng = np.random.default_rng(11)
cal_idx = split_rng.permutation(len(G))[:32]
ev_idx = np.setdiff1d(np.arange(len(G)), cal_idx)
Gcal, Gv = G[cal_idx], G[ev_idx]
safe_v, p_v = true_safe[ev_idx], ref_p[ev_idx]


def score(fn, name, field, lam_note=None):
    P = np.asarray(fn(Gv, 0.0 if lam_note is None else lam_note)).astype(bool)
    fs = float(np.mean(P & (p_v < TAU)))
    vol = float(P.mean())
    dice = float((2 * (P & safe_v).sum()) / max(1e-9, P.sum() + safe_v.sum()))
    risk = float(np.mean(np.where(P, 1 - p_v, p_v)))
    row = {"method": name, "dice": round(dice, 4), "false_safe": round(fs, 4),
           "vol": round(vol, 4), "risk": round(risk, 4), "observations": len(field.cache)}
    print("  ", row, flush=True)
    return row


rows = []
# --- ours: route A vs route B at B=400
fA = RealField(3)
lv, _ = run_search(fA, 400, np.random.default_rng(3), n_init_axis=4, n0=2, h_min=1/32., chunk=16)
rows.append(score(classifier(lv, TAU), "oursA-lam0", fA))
# route B: CRC over erosion levels using cal-half true p as the loss signal.
# If no level certifies at alpha1=0.05 (cal pool is only 32 cells), we record
# lam_star = -1 and evaluate at the most conservative level anyway, flagged.
fnA = classifier(lv, TAU)
lam_star = None
lams = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
for lamv in lams:
    Pc = np.asarray(fnA(Gcal, lamv)).astype(bool)
    R_c = float(np.mean(np.where(Pc, 1 - ref_p[cal_idx], ref_p[cal_idx])))
    bound = (32 / 33) * R_c + 1 / 33
    if bound <= 0.05:
        lam_star = lamv
        break
certified = lam_star is not None
lam_eval = lam_star if certified else lams[-1]
rows.append({**score(fnA, f"oursB-CRC(lam={lam_eval},cert={certified})", fA, lam_note=lam_eval),
             "lam_star": None if not certified else lam_eval, "certified": certified})

# --- baselines at 400
f2 = RealField(5); rows.append(score(uniform_grid(f2, 400, np.random.default_rng(5))[0], "uniform-grid", f2))
f3 = RealField(6); rows.append(score(random_search(f3, 400, np.random.default_rng(6))[0], "random", f3))
try:
    f4 = RealField(7); rows.append(score(gpuci(f4, 400, np.random.default_rng(7))[0], "GP-UCI", f4))
except Exception as e:
    rows.append({"method": "GP-UCI", "error": str(e)[:120]})

# --- budget-quality sweep (oursA vs grid vs random)
sweep = []
for Bq in (100, 200, 400, 800):
    fx = RealField(13); lvx, _ = run_search(fx, Bq, np.random.default_rng(13), n_init_axis=4, n0=2, h_min=1/32., chunk=16)
    r_ = score(classifier(lvx, TAU), f"oursA@{Bq}", fx); r_["budget"] = Bq; sweep.append(r_)
    fg = RealField(14); r_ = score(uniform_grid(fg, Bq, np.random.default_rng(14))[0], f"grid@{Bq}", fg); r_["budget"] = Bq; sweep.append(r_)
    fr = RealField(15); r_ = score(random_search(fr, Bq, np.random.default_rng(15))[0], f"random@{Bq}", fr); r_["budget"] = Bq; sweep.append(r_)

out = {"tau": float(TAU), "clean": float(ref_p[0]), "nimg": NIMG, "cal": 32,
       "rows": rows, "sweep": sweep, "elapsed_s": round(time.time() - t0, 1),
       "note": "R2b: eval-half metrics; route B = CRC on cal-half true p (cells have real 200-frame p estimates)"}
json.dump(out, open(f"{BASE}/r2/r2b_summary.json", "w"), indent=1)
print("WROTE r2/r2b_summary.json", round(time.time() - t0, 1), "s", flush=True)
