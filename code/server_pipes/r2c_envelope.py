"""R2c (properly powered R2): same pre-registered structure as R2b, with the
noise configuration fixed per Sec 4.B's own rule after R2b's measured
underpowering (SE of a 10-frame observation ~0.11 exceeded the mid-field gap
from tau, so every learner defaulted to claiming everything; R2b + diagnosis
kept and reported, this run is an amendment, not a silent reroll):
  - NFR = 50 frames per observation (SE <= 0.06 at mid-field p)
  - oracle grid 5^3 = 125 cells (finer boundary; cal 64 / eval 61)
  - lambda grid extended to 3.0
Messages preserved: uncalibrated arms over-claim on the real model; CRC gives a
certified erosion with a finite-sample statement; budget-quality curve (Fig 6b).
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
NIMG, NFR = 200, 50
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


def pred_ok(idx, f):
    Z = features(corrupt(f)[idx]) @ W + BIAS
    return (Z.argmax(1) == Y[idx])


def p_full(f):
    return float(pred_ok(np.arange(NIMG), f).mean())


axg = np.linspace(0, 1, 5)
G = np.stack(np.meshgrid(*([axg] * 3), indexing="ij"), -1).reshape(-1, 3)
ref_p = np.array([p_full(f) for f in G])
TAU = 0.85 * float(ref_p[0])
true_safe = ref_p >= TAU
print(f"[{round(time.time()-t0,1)}s] 125-cell oracle: clean={ref_p[0]:.4f} tau={TAU:.4f} "
      f"safe_frac={true_safe.mean():.3f}", flush=True)


class RealField:
    d, tau = 3, TAU
    def __init__(self, seed):
        self.cache = {}; self.rng = np.random.default_rng(900 + seed)
    def p(self, pts):
        pts = np.atleast_2d(pts); out = np.empty(len(pts))
        for i, fi in enumerate(pts):
            key = tuple(np.round(fi, 3))
            if key in self.cache:
                out[i] = self.cache[key]; continue
            idx = self.rng.choice(NIMG, NFR, replace=False)
            v = float(pred_ok(idx, fi).mean())
            self.cache[key] = v; out[i] = v
        return out


sys.path.insert(0, f"{BASE}/pipes")
from search import run_search, classifier
from baselines import uniform_grid, random_search, gpuci

split_rng = np.random.default_rng(11)
perm = split_rng.permutation(len(G))
cal_idx, ev_idx = perm[:64], perm[64:]
Gcal, Gv = G[cal_idx], G[ev_idx]
p_cal, safe_cal = ref_p[cal_idx], true_safe[cal_idx]
p_v, safe_v = ref_p[ev_idx], true_safe[ev_idx]
NC = len(Gcal)


def score(fn, name, field, lam_override=None, lam_note=None):
    lam = 0.0 if lam_override is None else lam_override
    P = np.asarray(fn(Gv, lam)).astype(bool)
    fs = float(np.mean(P & (p_v < TAU)))
    vol = float(P.mean())
    dice = float((2 * (P & safe_v).sum()) / max(1e-9, P.sum() + safe_v.sum()))
    risk = float(np.mean(np.where(P, 1 - p_v, p_v)))
    row = {"method": name, "dice": round(dice, 4), "false_safe": round(fs, 4),
           "vol": round(vol, 4), "risk": round(risk, 4), "observations": len(field.cache)}
    if lam_note is not None:
        row.update(lam_note)
    print("  ", row, flush=True)
    return row


rows = []
fA = RealField(3)
lv, _ = run_search(fA, 300, np.random.default_rng(3), n_init_axis=5, n0=2, h_min=1/48., chunk=24)
fnA = classifier(lv, TAU)
rows.append(score(fnA, "oursA-lam0", fA))
lams = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0]
lam_star, bound_at = None, None
for lamv in lams:
    Pc = np.asarray(fnA(Gcal, lamv)).astype(bool)
    R_c = float(np.mean(np.where(Pc, 1 - p_cal, p_cal)))
    bb = (NC / (NC + 1)) * R_c + 1 / (NC + 1)
    if bb <= 0.05:
        lam_star, bound_at = lamv, bb
        break
certified = lam_star is not None
lam_eval = lam_star if certified else lams[-1]
rows.append(score(fnA, f"oursB-CRC", fA, lam_override=lam_eval,
                  lam_note={"lam": lam_eval, "certified": certified,
                            "crc_bound": round(bound_at, 4) if bound_at else None}))
f2 = RealField(5); rows.append(score(uniform_grid(f2, 300, np.random.default_rng(5))[0], "uniform-grid", f2))
f3 = RealField(6); rows.append(score(random_search(f3, 300, np.random.default_rng(6))[0], "random", f3))
try:
    f4 = RealField(7); rows.append(score(gpuci(f4, 300, np.random.default_rng(7))[0], "GP-UCI", f4))
except Exception as e:
    rows.append({"method": "GP-UCI", "error": str(e)[:120]})
rows.append(score(lambda Gg, lam=0.0: np.ones(len(Gg), bool), "always-safe", RealField(8)))
rows.append(score(lambda Gg, lam=0.0: np.zeros(len(Gg), bool), "always-empty", RealField(9)))

sweep = []
for Bq in (100, 200, 400):
    fx = RealField(13); lvx, _ = run_search(fx, Bq, np.random.default_rng(13), n_init_axis=4, n0=2, h_min=1/48., chunk=24)
    fnx = classifier(lvx, TAU)
    rA = score(fnx, f"oursA@{Bq}", fx); rA["budget"] = Bq; sweep.append(rA)
    lam_s = None
    for lamv in lams:
        Pc = np.asarray(fnx(Gcal, lamv)).astype(bool)
        R_c = float(np.mean(np.where(Pc, 1 - p_cal, p_cal)))
        if (NC / (NC + 1)) * R_c + 1 / (NC + 1) <= 0.05:
            lam_s = lamv; break
    rr = score(fnx, f"oursB@{Bq}", fx, lam_override=(lam_s if lam_s is not None else 3.0),
               lam_note={"certified": lam_s is not None, "lam": lam_s if lam_s is not None else 3.0})
    rr["budget"] = Bq; sweep.append(rr)
    fg = RealField(14); r_ = score(uniform_grid(fg, Bq, np.random.default_rng(14))[0], f"grid@{Bq}", fg); r_["budget"] = Bq; sweep.append(r_)
    fr = RealField(15); r_ = score(random_search(fr, Bq, np.random.default_rng(15))[0], f"random@{Bq}", fr); r_["budget"] = Bq; sweep.append(r_)

out = {"tau": float(TAU), "clean": float(ref_p[0]), "nimg": NIMG, "nfr": NFR, "grid_res": 5,
       "rows": rows, "sweep": sweep, "elapsed_s": round(time.time() - t0, 1),
       "amendment": "NFR 10->50, grid 4^3->5^3, lam to 3.0 after R2b measured underpower; "
                    "R2b kept and reported", "note": "eval-half metrics; CRC on cal-half measured p"}
json.dump(out, open(f"{BASE}/r2/r2c_summary.json", "w"), indent=1)
print("WROTE r2/r2c_summary.json", round(time.time() - t0, 1), "s", flush=True)
