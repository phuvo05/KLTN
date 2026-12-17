"""Local-federated mixing p = alpha p_local + (1 - alpha) p_fed, alpha chosen on validation only (E11 rule).

alpha_c: per client, grid 0..1 step .1, minimising summed validation Brier (first minimum on ties, as E11/E12).
alpha_g: pooled over clients of one (dataset, scenario, seed, method): grid minimiser of the summed validation Brier.
alpha_s = (n_val alpha_c + N0 alpha_g) / (n_val + N0), N0 = 20.
"""
import numpy as np

GRID = np.linspace(0, 1, 11)
N0 = 20


def bri(p, y):
    return ((p - np.eye(p.shape[1])[y]) ** 2).sum(1)


def val_curve(p_local_val, p_fed_val, yv):
    return np.array([bri(g * p_local_val + (1 - g) * p_fed_val, yv).sum() for g in GRID])


def alpha_s(curves, n_val):
    """curves: {client: summed-val-Brier curve over GRID} for one (dataset, scenario, seed, method);
    n_val: {client: n}. Returns {client: (alpha_c, alpha_g, alpha_s)}."""
    if not curves:
        return {}
    ag = GRID[np.argmin(sum(curves.values()))]
    out = {}
    for k, v in curves.items():
        ac = GRID[np.argmin(v)]
        out[k] = (ac, ag, (n_val[k] * ac + N0 * ag) / (n_val[k] + N0))
    return out


def adaptive_alpha(p_local, p_fed, y_onehot, alpha_global, lam):
    """argmin_alpha  sum Brier(alpha p_local + (1-alpha) p_fed) + lam (alpha - alpha_global)^2, clipped to [0, 1].
    Brier summed over samples and classes (not divided by the number of classes)."""
    if lam < 0 or not 0 <= alpha_global <= 1:
        raise ValueError('Invalid lambda or prior')
    d = np.asarray(p_local, dtype=float) - np.asarray(p_fed, dtype=float)
    info = np.sum(d ** 2)
    if info + lam < 1e-12:
        return float(alpha_global)
    num = np.sum(d * (y_onehot - p_fed)) + lam * alpha_global
    return float(np.clip(num / (info + lam), 0.0, 1.0))


def suff(p_local, p_fed, y):
    """Sufficient statistics (sum d.(y - p_fed), sum d^2) of one client's validation set."""
    d = p_local - p_fed
    return float(np.sum(d * (np.eye(p_fed.shape[1])[y] - p_fed))), float(np.sum(d ** 2))


def pooled_alpha(stats):
    """Sample-pooled continuous alpha from summed sufficient statistics; .5 if no information."""
    num = sum(s[0] for s in stats); den = sum(s[1] for s in stats)
    return float(np.clip(num / den, 0, 1)) if den > 1e-12 else .5
