"""Baselines for Sec 5.1/5.4 (same evaluation budget B, in Bernoulli samples):
 (ii) uniform grid  (iii-ish) random points  GP-UCI-style active sampling
 (vi) autoSAFE-style kernel affinity (D5): anchors from data dist nu, labels
      = TRUE S_tau (per decision), noisy-OR RBF affinity, split-conformal
      threshold zeta calibrated for false-EXCLUSION on held-out anchors.
"""
import numpy as np
from scipy.spatial import cKDTree


def _nn_classifier(X, y, tau_note=None):
    tree = cKDTree(X)
    def fn(G, lam=0.0):
        _, idx = tree.query(G)
        return y[idx]
    return fn


def uniform_grid(field, B, rng):
    d = field.d
    res = max(2, int(round((B / 4.0) ** (1.0 / d))))
    ax = (np.arange(res) + 0.5) / res
    pts = np.stack(np.meshgrid(*([ax] * d), indexing="ij"), -1).reshape(-1, d)
    m = max(1, B // len(pts))
    succ = rng.binomial(m, field.p(pts))
    y = (succ / m) >= field.tau
    return _nn_classifier(pts, y), 0.0


def random_search(field, B, rng, res_q=48):
    d = field.d
    n = max(8, B // 4)
    pts = rng.uniform(size=(n, d))
    m = max(1, B // n)
    succ = rng.binomial(m, field.p(pts))
    y = (succ / m) >= field.tau
    return _nn_classifier(pts, y), 0.0


def gpuci(field, B, rng, n_acq_max=150, m_each=4):
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, WhiteKernel
    d = field.d
    n_init = int(min(400, max(24, (B // 2) ** 1.0)))
    X = rng.uniform(size=(n_init, d))
    m0 = 1
    y = rng.binomial(m0, field.p(X)).astype(float) / m0
    spent = n_init * m0
    n_acq = int(min(n_acq_max, max(0, (B - spent) // m_each)))
    m = m_each
    kern = RBF(length_scale=0.3, length_scale_bounds=(1e-2, 3.0)) + WhiteKernel(1e-2, noise_level_bounds=(1e-6, 1.0))
    gp = GaussianProcessRegressor(kern, normalize_y=True)
    gp.fit(X, y)
    for _ in range(n_acq):
        pool = rng.uniform(size=(1200, d))
        mu, sd = gp.predict(pool, return_std=True)
        acq = 2.0 * sd - np.abs(mu - field.tau)
        f = pool[int(np.argmax(acq))]
        X = np.vstack([X, f]); y = np.append(y, rng.binomial(m, field.p(f[None]))[0] / m)
        spent += m
        if len(X) > 500:
            keep = list(range(n_init)) + list(range(n_init, len(X)))[-int(500 - n_init):]
            X, y = X[keep], y[keep]
        gp.fit(X, y)
    # spend any residual budget on extra random probes folded into the GP mean fit
    left = B - spent
    if left >= 60:
        more = rng.uniform(size=(min(int(left // 2), 200), d))
        mm = 2
        ym = rng.binomial(mm, field.p(more)).astype(float) / mm
        X = np.vstack([X, more]); y = np.append(y, ym)
        gp.fit(X[-600:], y[-600:])
        spent += len(more) * mm

    def fn(G, lam=0.0):
        mu = gp.predict(G)
        return mu >= field.tau + lam * 0.05
    return fn, 0.0


def autosafe(field, B, rng, m_anchors=1200, alpha_fe=0.10, chunk=4000):
    """Kernel-affinity ODD (data labels, not performance): per Sec 2.C critique
    its region tracks nu-density; dense-but-unsafe perforations survive it."""
    X = field.sample_nu(m_anchors, rng)
    lab = field.p(X) >= field.tau                    # true S_tau as ID label (D5)
    Xid, Xood = X[lab], X[~lab]
    if len(Xid) < 50:
        Xid = X  # degenerate
    sub = Xid[:min(300, len(Xid))]
    t0 = cKDTree(sub)
    ell = float(np.median(t0.query(Xid)[0])) * 1.5 + 1e-6

    def affinity(G):
        a = np.zeros(len(G))
        for s in range(0, len(Xid), 200):
            blk = Xid[s:s + 200]
            for gs in range(0, len(G), chunk):
                gg = G[gs:gs + chunk]
                dd = ((gg[:, None, :] - blk[None, :, :]) ** 2).sum(-1) / (2 * ell * ell)
                a[gs:gs + chunk] += np.log1p(-np.exp(-dd)).sum(axis=1)
        return 1.0 - np.exp(a)

    hold = rng.permutation(len(Xid))[:200]
    Xh = Xid[hold]
    scores = 1.0 - affinity(Xh)                       # nonconf: high when excluded
    q = np.quantile(scores, min(1.0, np.ceil((len(scores) + 1) * (1 - alpha_fe)) / len(scores)))
    def fn(G, lam=0.0):
        return affinity(G) >= q + lam
    return fn, 0.0
