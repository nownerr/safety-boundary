"""Algorithm 1 - budgeted boundary search on F=[0,1]^d (paper Sec 4.B).

Shared adaptive-refinement skeleton (quadtree/octree over cells), then:
  Route A: concentration (empirical-Bernstein-flavoured margins, no calibration);
  Route B (main): same search, then the set-output family S_hat_lambda is
  calibrated by Conformal Risk Control on an independent holdout (internal
  validity: oracle p available on synthetic fields), so that expected
  Vol-weighted miscoverage <= alpha1 (Sec 5.1 "coverage vs nominal" test).
Budget accounting: every Bernoulli sample costs 1 unit of B.
"""
import numpy as np
from scipy.spatial import cKDTree


class Leaves:
    def __init__(self, d):
        self.d, self.lo, self.h, self.s, self.n = d, [], [], [], []

    def add(self, lo, h):
        self.lo.append(lo); self.h.append(h); self.s.append(0); self.n.append(0)

    def centers(self):
        return np.array(self.lo) + np.array(self.h)[:, None] / 2.0

    def stats(self):
        n = np.maximum(np.array(self.n), 1).astype(float)
        p = np.array(self.s) / n
        w = 2.0 * np.sqrt(np.maximum(p * (1 - p), 1e-6) / n)  # EB-ish halfwidth
        return p, w


def _sample(field, pts, m, rng):
    """m Bernoulli samples per point -> (success counts, cost)."""
    pr = field.p(pts)
    succ = rng.binomial(m, pr)
    return succ, m * len(pts)


def run_search(field, budget, rng, n_init_axis=None, n0=6, h_min=1.0 / 96, chunk=12):
    d = field.d
    lv = Leaves(d)
    if n_init_axis is None:
        n_init_axis = int(max(2, min(6, round((budget / 8.0) ** (1.0 / d)))))
    ax = np.linspace(0, 1, n_init_axis + 1)[:-1] + (1.0 / n_init_axis) / 2
    h0 = 1.0 / n_init_axis
    corners = np.stack(np.meshgrid(*([ax] * d), indexing="ij"), -1).reshape(-1, d)
    for c in corners:
        lv.add(c - h0 / 2, h0)  # lo = center - h/2
    remaining = budget
    # initial allocation
    C = lv.centers()
    m0 = min(n0, max(1, remaining // len(C)))
    succ, cost = _sample(field, C, m0, rng)
    lv.s = list(succ); lv.n = [m0] * len(C)
    remaining -= cost
    while remaining >= chunk + 2 ** d:
        p, w = lv.stats()
        tau = field.tau
        straddle = (p - w <= tau) & (p + w >= tau)
        score = np.where(straddle, 1e6, 0.0) + (w - np.abs(p - tau))
        hs = np.array(lv.h)
        score = np.where(hs > h_min, score, -np.inf)
        i = int(np.argmax(score))
        if not np.isfinite(score[i]):
            break
        h, lo = lv.h[i], lv.lo[i]
        hc = h / 2.0
        offs = np.stack(np.meshgrid(*([0.0, hc] * d), indexing="ij"), -1).reshape(-1, d)
        kids = lo + offs
        # retire parent
        lv.lo.pop(i); lv.h.pop(i); lv.s.pop(i); lv.n.pop(i)
        m_each = max(4, min(chunk // (2 ** d), remaining // (2 ** d)))
        if m_each * (2 ** d) > remaining:
            break
        succ, cost = _sample(field, kids + hc / 2.0, m_each, rng)
        for j in range(len(kids)):
            lv.add(kids[j], hc); lv.s[-1] = int(succ[j]); lv.n[-1] = m_each
        remaining -= cost
    # spend leftover budget on the most boundary-uncertain leaves (top-up phase)
    while remaining > 0:
        p, w = lv.stats()
        straddle = (p - w <= field.tau) & (p + w >= field.tau)
        order = np.argsort(np.where(straddle, w - np.abs(p - field.tau), -np.inf))[::-1]
        if not straddle[order[0]]:
            break
        top = order[: min(len(order), max(1, int(straddle.sum())))]
        top = np.array([i for i in top if straddle[i]])[: max(1, min(len(top), remaining // 2))]
        if len(top) == 0:
            break
        C = lv.centers()[top]
        m_add = max(1, remaining // (2 * len(top)))
        succ, cost = _sample(field, C, m_add, rng)
        for k, i in enumerate(top):
            lv.s[i] += int(succ[k]); lv.n[i] += m_add
        remaining -= cost
    return lv, remaining


def gp_smooth_classifier(lv, tau, rng, nsub=400):
    """Final-estimate upgrade: GP level-set plug-in over visited points
    (standard in excursion-set/LSE literature). mu>=tau+lam*sd gives CRC an
    erosion lever that constant-NN leaves lack.
    Fix (2026-11-04): normalize_y for conditioning + clip mu to [0,1] — the
    estimate is a probability; unbounded extrapolation was the source of the
    high seed-to-seed Dice variance (mu drifted to [-0.58,1.21] on sparse seeds)."""
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, WhiteKernel
    C = np.array(lv.centers()); n = np.array(lv.n, dtype=float); s = np.array(lv.s, dtype=float)
    p = np.clip(s / np.maximum(n, 1), 1e-3, 1 - 1e-3)
    w = np.minimum(n, 12.0)
    idx = rng.choice(len(C), size=min(nsub, len(C)), replace=False, p=w / w.sum())
    X, Y = C[idx], p[idx]
    kern = RBF(length_scale=0.15, length_scale_bounds=(1e-2, 1.0)) + WhiteKernel(1e-3, (1e-6, 1e-1))
    gp = GaussianProcessRegressor(kern, normalize_y=True)
    gp.fit(X, Y)
    def fn(G, lam=0.0):
        mu, std = gp.predict(G, return_std=True)
        mu = np.clip(mu, 0.0, 1.0)
        return mu >= tau + lam * np.maximum(std, 1e-4)
    return fn


def crc_calibrate_gp(field, lv, alpha1, rng, gpfn, K=1500, lambdas=(0.0, 0.25, 0.5, 1.0, 1.5)):
    d, tau = field.d, field.tau
    Fk = rng.uniform(size=(K, d)); pk = field.p(Fk)
    chosen, rows = None, []
    for lam in lambdas:
        pred = gpfn(Fk, lam)
        risk = float(np.mean(pred & (pk < tau)))
        bound = (K / (K + 1.0)) * (risk + 1.0 / (K + 1.0))
        rows.append((lam, risk, bound))
        if bound <= alpha1 and chosen is None:
            chosen = lam
    return (chosen if chosen is not None else lambdas[-1]), rows


def classifier(lv, tau):
    p, w = lv.stats()
    tree = cKDTree(lv.centers())
    def fn(G, lam=0.0):
        _, idx = tree.query(G)
        return p[idx] >= tau + lam * w[idx]
    def widths(G):
        _, idx = tree.query(G)
        return w[idx]
    fn.leaf_widths = widths
    return fn


def crc_calibrate(field, lv, alpha1, rng, K=400, lambdas=(0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)):
    """Route B: pick smallest erosion level lambda meeting CRC bound on holdout.

    Risk = expected volume-weighted miscoverage  Pr[f in S_hat_lambda and p(f)<tau]
    under mu=Uniform (internal-validity audit pool with oracle p).
    """
    d = field.d; tau = field.tau
    Fk = rng.uniform(size=(K, d))
    pk = field.p(Fk)
    fn = classifier(lv, tau)
    chosen, rows = None, []
    for lam in lambdas:
        pred = fn(Fk, lam)
        risk = float(np.mean(pred & (pk < tau)))
        bound = (K / (K + 1.0)) * (risk + 1.0 / (K + 1.0))
        rows.append((lam, risk, bound))
        if bound <= alpha1 and chosen is None:
            chosen = lam
    return (chosen if chosen is not None else lambdas[-1]), rows
