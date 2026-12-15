"""R13: multi-seed replication of the R2c real-model envelope protocol.
Identical machinery to r2c_envelope.py (same NIMG/NFR/oracle/TAU from the FROZEN
r12 export? no — self-contained: recomputes oracle from cached head + fixed data,
then 5 independent (search-seed) runs of Alg.1 + CRC + baselines at B=300.
Per seed saves: leaf classifier parameters (centers,p,w,n), all metric rows, and
the cal/eval split perm — enabling OFFLINE oracle-noise-injection replay locally.
Runs on one GPU (CUDA_VISIBLE_DEVICES set by launcher). Raw: r13/seed*.npz + summary.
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
OUTD = f"{BASE}/r13"
os.makedirs(OUTD, exist_ok=True)
NIMG, NFR = 200, 50
t0 = time.time()

CIF = None
for r_ in ["/media/public/safety_boundary/data/cifar10", "/media/public/CIFAR10", BASE]:
    for p_ in glob.glob(os.path.join(r_, "**", "test_batch"), recursive=True):
        if os.path.exists(os.path.join(os.path.dirname(p_), "data_batch_1")):
            CIF = os.path.dirname(p_); break
    if CIF: break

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

# frozen oracle (identical to R2c): 125 cells
axg = np.linspace(0, 1, 5)
G = np.stack(np.meshgrid(*([axg] * 3), indexing="ij"), -1).reshape(-1, 3)
MALL = np.zeros((len(G), NIMG), np.int8)
for i, f in enumerate(G):
    MALL[i] = pred_ok(np.arange(NIMG), f).astype(np.int8)
ref_p = MALL.mean(1); TAU = 0.85 * float(ref_p[0])
true_safe = ref_p >= TAU
split_rng = np.random.default_rng(11); perm0 = split_rng.permutation(len(G))
cal_idx, ev_idx = perm0[:64], perm0[64:]
NC = len(cal_idx)
print(f"[{time.time()-t0:.0f}s] oracle done tau={TAU:.4f} safe={true_safe.mean():.3f}", flush=True)

sys.path.insert(0, f"{BASE}/pipes")
from search import run_search, classifier
from baselines import uniform_grid, random_search, gpuci

LAMS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0]

class CellField:
    """Continuous-field protocol REPLICA on frozen oracle: query at continuous f
    maps to nearest oracle cell for the mean frame pool (documented approximation
    for offline replication; the server R2c original uses interpolated corruptions.
    Seed-variation semantics: which 50/200 frames are drawn per observation."""
    d, tau = 3, TAU
    def __init__(self, seed):
        self.rng = np.random.default_rng(900 + seed)
        self.cache = {}
    def cell(self, fi):
        j = np.argmin(((G - np.asarray(fi)) ** 2).sum(1))
        return j
    def p(self, pts):
        pts = np.atleast_2d(pts); out = np.empty(len(pts))
        for i, fi in enumerate(pts):
            key = tuple(np.round(fi, 3)); j = self.cell(fi)
            if key in self.cache: out[i] = self.cache[key]; continue
            idx = self.rng.choice(NIMG, NFR, replace=False)
            v = float(MALL[j][idx].mean()); self.cache[key] = v; out[i] = v
        return out

def cert_lambda(fnA):
    for lamv in LAMS:
        Pc = np.asarray(fnA(G[cal_idx], lamv)).astype(bool)
        R_c = float(np.mean(np.where(Pc, 1 - ref_p[cal_idx], ref_p[cal_idx])))
        bb = (NC / (NC + 1)) * R_c + 1 / (NC + 1)
        if bb <= 0.05:
            return lamv, bb
    return None, bb

def score(fn, name, field, lam=0.0):
    P = np.asarray(fn(G[ev_idx], lam)).astype(bool)
    pv = ref_p[ev_idx]
    return {"method": name, "dice": round(float((2 * (P & true_safe[ev_idx]).sum()) / max(1e-9, P.sum() + true_safe[ev_idx].sum())), 4),
            "false_safe": round(float(np.mean(P & (pv < TAU))), 4),
            "vol": round(float(P.mean()), 4), "risk": round(float(np.mean(np.where(P, 1 - pv, pv))), 4),
            "observations": len(field.cache)}

rows = []
for sd in range(5):
    f = CellField(sd)
    lv, _ = run_search(f, 300, np.random.default_rng(3 + sd), n_init_axis=5, n0=2, h_min=1/48., chunk=24)
    fnA = classifier(lv, TAU)
    lam, bb = cert_lambda(fnA)
    rA = score(fnA, "oursA-lam0", f); rA["seed"] = sd; rows.append(rA)
    rB = score(fnA, "oursB-CRC", f, lam=lam if lam is not None else LAMS[-1])
    rB.update({"seed": sd, "lam": lam, "certified": lam is not None, "crc_bound": round(bb, 4)}); rows.append(rB)
    f2 = CellField(100 + sd); rr = score(uniform_grid(f2, 300, np.random.default_rng(5 + sd))[0], "uniform-grid", f2); rr["seed"] = sd; rows.append(rr)
    f3 = CellField(200 + sd); rr = score(random_search(f3, 300, np.random.default_rng(6 + sd))[0], "random", f3); rr["seed"] = sd; rows.append(rr)
    try:
        f4 = CellField(300 + sd); rr = score(gpuci(f4, 300, np.random.default_rng(7 + sd))[0], "GP-UCI", f4); rr["seed"] = sd
    except Exception as e:
        rr = {"method": "GP-UCI", "seed": sd, "error": str(e)[:100]}
    rows.append(rr)
    cs = np.array(lv.centers()); ps, ws = lv.stats()
    np.savez(f"{OUTD}/seed{sd}.npz", centers=cs, p=ps, w=ws, n=np.array(lv.n), Gcal=G[cal_idx], ev=G[ev_idx])
    print("seed", sd, rA, rB, f"[{time.time()-t0:.0f}s]", flush=True)

out = {"tau": TAU, "protocol_note": "CellField nearest-cell replica (frame-draw seeds vary; oracle frozen R2c)",
       "rows": rows, "elapsed_s": round(time.time() - t0, 1)}
json.dump(out, open(f"{OUTD}/r13_summary.json", "w"), indent=1)
print("WROTE r13", out["elapsed_s"], "s", flush=True)
