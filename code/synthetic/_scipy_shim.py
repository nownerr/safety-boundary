# -*- coding: utf-8 -*-
"""Minimal numpy stand-ins for the two scipy facilities this project uses:
scipy.spatial.cKDTree (query = exact 1-NN) and scipy.stats.beta.ppf (Clopper-
Pearson). Installed into sys.modules by run_shimmed.py before importing the
experiment modules, because the managed sandbox blocks scipy's C-extension
DLLs on this machine (application control policy). Exactness: 1-NN via full
distance matrix is identical to cKDTree for our sizes (<=2000 x 2000 x 2D).
"""
import sys, math, types
import numpy as np


class _KD:
    def __init__(self, data):
        self.data = np.asarray(data, dtype=float)

    def query(self, pts):
        pts = np.atleast_2d(np.asarray(pts, dtype=float))
        d = np.linalg.norm(pts[:, None, :] - self.data[None, :, :], axis=2)
        i = np.argmin(d, axis=1)
        return d[np.arange(len(pts)), i], i


def _install():
    sp = types.ModuleType("scipy"); spa = types.ModuleType("scipy.spatial")
    st = types.ModuleType("scipy.stats")
    spa.cKDTree = _KD
    class _Beta:
        @staticmethod
        def ppf(q, a, b):
            # regularized incomplete beta inverse via bisection (2 decimal safe)
            if q <= 0: return 0.0
            if q >= 1: return 1.0
            lo, hi = 0.0, 1.0
            def reg(x):
                # continued fraction incomplete beta (Lentz), Numerical Recipes
                if x in (0.0, 1.0): return x
                lbeta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
                front = math.exp(math.log(x) * a + math.log(1 - x) * b - lbeta) / a
                # series when x < (a+1)/(a+b+2) else symmetry
                if x < (a + 1) / (a + b + 2):
                    return front * _cf(x, a, b)
                lbeta2 = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
                front2 = math.exp(math.log(1 - x) * b + math.log(x) * a - lbeta2) / b
                return 1.0 - front2 * _cf(1 - x, b, a)
            def _cf(x, aa, bb):
                tiny = 1e-30; ito = 1.0 / tiny
                qab, qap, qam = aa + bb, aa + 1.0, aa - 1.0
                c, dd = 1.0, 1.0 - qab * x / qap
                if abs(dd) < tiny: dd = tiny
                dd = 1.0 / dd; h = dd
                for m in range(1, 300):
                    m2 = 2 * m
                    aa1 = m * (bb - m) * x / ((qam + m2) * (aa + m2))
                    dd = 1.0 + aa1 * dd
                    if abs(dd) < tiny: dd = tiny
                    c = 1.0 + aa1 / c
                    if abs(c) < tiny: c = tiny
                    dd = 1.0 / dd; h *= dd * c
                    aa2 = -(aa + m) * (qab + m) * x / ((aa + m2) * (qap + m2))
                    dd = 1.0 + aa2 * dd
                    if abs(dd) < tiny: dd = tiny
                    c = 1.0 + aa2 / c
                    if abs(c) < tiny: c = tiny
                    dd = 1.0 / dd; de = dd * c; h *= de
                    if abs(de - 1.0) < 1e-10: break
                return h
            for _ in range(80):
                mid = (lo + hi) / 2
                if reg(mid) < q: lo = mid
                else: hi = mid
            return (lo + hi) / 2
    st.beta = _Beta
    sys.modules["scipy"] = sp; sys.modules["scipy.spatial"] = spa; sys.modules["scipy.stats"] = st


def check():
    import numpy as _np
    t = _KD(_np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 0.0]]))
    d, i = t.query(_np.array([[0.9, 1.1], [1.9, 0.1]]))
    assert list(i) == [1, 2], i
    import scipy.stats as _st
    # beta.ppf sanity: Beta(2,5) median ~0.26
    v = _st.beta.ppf(0.5, 2, 5); assert abs(v - 0.26) < 0.05, v
    # known CP from paper: pooled 2/79 -> [0.003, 0.089]
    lo = _st.beta.ppf(0.025, 2, 78); hi = _st.beta.ppf(0.975, 3, 77)
    print("shim OK; CP(2/79) lo,hi =", round(lo, 4), round(hi, 4))


if __name__ == "__main__":
    _install(); check()
