"""DIAGNOSTIC (read-only): why does Ours-B2 (GP+CRC) dice swing across seeds?
Reproduce the exact rng stream run_one uses, refit gp_smooth_classifier, and
inspect kernel hyperparams + predictive-std distribution on the audit grid.
"""
import numpy as np
from fields import PerforatedRidgeField, grid_field
from search import run_search, classifier, gp_smooth_classifier

for (d, seed, B) in [(2, 1, 8000), (2, 2, 2000), (2, 2, 8000)]:
    rng = np.random.default_rng(100 * d + seed)
    field = PerforatedRidgeField(d=d, seed=seed, sharp=True)
    lv, rem = run_search(field, B, rng)
    n = np.array(lv.n, float); s = np.array(lv.s, float)
    p = np.clip(s / np.maximum(n, 1), 1e-3, 1 - 1e-3)
    C = np.array(lv.centers())
    # refit exactly as gp_smooth_classifier does (same rng draw order):
    w = np.minimum(n, 12.0)
    idx = rng.choice(len(C), size=min(400, len(C)), replace=False, p=w / w.sum())
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, WhiteKernel
    kern = RBF(length_scale=0.15, length_scale_bounds=(1e-2, 1.0)) + WhiteKernel(1e-3, (1e-6, 1e-1))
    gp = GaussianProcessRegressor(kern, normalize_y=False)
    gp.fit(C[idx], p[idx])
    G = grid_field(d, 64); pk = field.p(G)
    mu, std = gp.predict(G, return_std=True)
    print(f"\n[d={d} seed={seed} B={B}] nleaf={len(C)} nsamp_total={int(n.sum())}")
    print("  kernel:", gp.kernel_)
    print(f"  mu range [{mu.min():.3f},{mu.max():.3f}]  std: p50={np.median(std):.3f} p95={np.quantile(std,0.95):.3f} max={std.max():.3f}")
    true = pk >= field.tau
    for lam in (0.0, 0.25, 0.5, 1.0):
        pred = mu >= field.tau + lam * np.maximum(std, 1e-4)
        dice = np.logical_and(pred, true).sum() / max(1, np.logical_or(pred, true).sum())
        mis = np.mean(pred & (pk < field.tau))
        print(f"  lam={lam}: dice={dice:.3f} mis={mis:.3f} vol_pred={pred.mean():.3f}")
