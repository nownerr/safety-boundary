"""Metrics for Sec 5.1: boundary Dice, Hausdorff, coverage vs nominal (1-alpha1),
budget-quality curves. All on a common audit grid (internal validity)."""
import numpy as np


def audit_sets(field, fn, lam, G, pk):
    pred = fn(G, lam)
    true = pk >= field.tau
    return pred, true


def dice(pred, true):
    inter = np.logical_and(pred, true).sum()
    union = np.logical_or(pred, true).sum()
    return 1.0 if union == 0 else float(inter / union)


def hausdorff_from_grid(pred, true, G):
    """approximate symmetric Hausdorff distance of the two set boundaries,
    via nearest-neighbour distance between boundary-proximal grid cells."""
    if pred.sum() == 0 or true.sum() == 0:
        return float("nan")
    def border(mask):
        return mask  # coarse proxy: use set pixels themselves
    A = G[border(pred)]; B = G[border(true)]
    from scipy.spatial import cKDTree
    ta, tb = cKDTree(A), cKDTree(B)
    d1 = ta.query(B)[0].max(); d2 = tb.query(A)[0].max()
    return float(max(d1, d2))


def miscoverage(pred, pk, tau):
    """expected volume-weighted false-safe fraction under uniform audit."""
    return float(np.mean(pred & (pk < tau)))
