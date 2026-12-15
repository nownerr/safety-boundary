"""Analytic performance fields on factor space F=[0,1]^d (paper Sec 5.1 synthetic channel).

Design requirements (PROJECT/protocol):
- sigmoid-like safe ridge with designed INTERACTIONS (boundary not axis-aligned);
- PERFORATIONS: localized dips inside the safe region -> S_tau non-convex,
  deliberately including "dense but unsafe" zones for the autoSAFE contrast;
- truth S_tau = {p >= tau} computable on any grid (internal validity ground truth).
"""
import numpy as np


class PerforatedRidgeField:
    def __init__(self, d=2, seed=0, tau=0.5, n_perf=2, sharp=False):
        assert d in (2, 3)
        self.d, self.tau, self.seed = d, tau, seed
        rng = np.random.default_rng(1000 + seed)
        # safe side is direction u from anchor a (tanh ridge, smooth sigmoid family)
        u = rng.normal(size=d); u /= np.linalg.norm(u)
        self.u, self.a = u, rng.uniform(0.25, 0.75, size=d)
        self.s = rng.uniform(5.0, 8.0) * (1.6 if sharp else 1.0)
        self.i1 = int(rng.integers(0, d - 1)); self.i2 = self.i1 + 1
        self.inter = rng.uniform(0.15, 0.30) * (2.0 if sharp else 1.0)
        # perforations: gaussian dips placed on the SAFE side of the ridge
        hlo, hhi, rlo, rhi = (0.50, 0.65, 0.04, 0.07) if sharp else (0.35, 0.55, 0.06, 0.10)
        self.perfs = []
        for _ in range(n_perf):
            for _try in range(50):
                c = rng.uniform(0.15, 0.85, size=d)
                side = float((c - self.a) @ self.u)
                if side > 0.10:  # inside safe zone
                    h = rng.uniform(hlo, hhi); r = rng.uniform(rlo, rhi)
                    self.perfs.append((c, h, r)); break
        # data-density measure nu (for autoSAFE-style baselines): blob that
        # deliberately COVERS one perforation -> "dense but unsafe" trap
        self.nu_center = self.perfs[0][0].copy() if self.perfs else rng.uniform(0.3, 0.7, d)
        self.nu_scale = 0.18

    def p(self, f):
        f = np.asarray(f)
        side = (f - self.a) @ self.u
        base = 0.5 + 0.47 * np.tanh(self.s * side)
        bend = self.inter * np.sin(2 * np.pi * f[..., self.i1]) * (f[..., self.i2] - 0.5)
        x = base + bend
        for c, h, r in self.perfs:
            sq = ((f - c) ** 2).sum(axis=-1)
            x = x - h * np.exp(-sq / (2 * r * r))
        return np.clip(x, 0.02, 0.98)

    def sample_nu(self, m, rng):
        """samples from the 'operational data distribution' (dense-but-unsafe trap)."""
        c = np.asarray(self.nu_center)
        return np.clip(c + rng.normal(scale=self.nu_scale, size=(m, self.d)), 0, 1)

    def truth_grid(self, G):
        return self.p(G) >= self.tau


def grid_field(d, n):
    ax = np.linspace(0, 1, n)
    mesh = np.stack(np.meshgrid(*([ax] * d), indexing="ij"), axis=-1)
    return mesh.reshape(-1, d)
