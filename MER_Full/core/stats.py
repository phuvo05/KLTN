"""Paired statistics for client-level contrasts (docs/EXPERIMENT_PLAN.md section 8).

delta: one value per client (seed-averaged within client beforehand), Δ = candidate - reference (negative = better).
clusters: one label per client (MELD speaker), resampled / sign-flipped as a unit; None = every client its own cluster.
The statistic is always the client-balanced mean of delta.
"""
import numpy as np


def _cluster_index(clusters, n):
    if clusters is None:
        return np.arange(n), n
    labels = np.asarray(clusters).astype(str)
    if len(labels) != n:
        raise ValueError('one cluster label per client')
    first = {}
    inv = np.array([first.setdefault(x, len(first)) for x in labels])   # numbered by first appearance
    return inv, len(first)


EXACT_MAX_G = 12


def exact_signflip_p(cluster_sums, n):
    """Exact two-sided sign-flip p over all 2^G cluster sign vectors: p = b / 2^G, b counts |stat| >= |obs|
    (ties included, the identity vector counts once, no +1). stat = sum_g s_g sum(delta in g) / n."""
    s = np.asarray(cluster_sums, dtype=float); G = len(s)
    signs = 1.0 - 2.0 * ((np.arange(2 ** G)[:, None] >> np.arange(G)[None]) & 1)
    stat = signs @ s / n
    obs = s.sum() / n
    return int((np.abs(stat) >= abs(obs) - 1e-15).sum()) / 2 ** G


def paired_test(delta, clusters=None, B=10000, seed=0, exact=None):
    """Returns dict(n, n_clusters, mean, lo, hi, p, p_method): percentile bootstrap 95% CI over clusters and a
    two-sided sign-flip p with clusters flipped together: exact enumeration (p = b / 2^G) when G <= EXACT_MAX_G
    (exact=None) or exact=True; otherwise Monte Carlo p = (b + 1) / (B + 1)."""
    d = np.asarray(delta, dtype=float)
    if np.isnan(d).any():
        raise ValueError('delta contains NaN: pair clients before testing')
    n = len(d)
    if n == 0:
        raise ValueError('empty delta')
    inv, G = _cluster_index(clusters, n)
    s = np.bincount(inv, weights=d, minlength=G); c = np.bincount(inv, minlength=G).astype(float)
    obs = d.mean()
    rng = np.random.default_rng(seed)
    pick = rng.integers(G, size=(B, G))
    boot = s[pick].sum(1) / c[pick].sum(1)
    signs = rng.choice([-1.0, 1.0], size=(B, G))
    perm = (signs * s).sum(1) / n
    b = int((np.abs(perm) >= abs(obs) - 1e-15).sum())
    lo, hi = np.percentile(boot, [2.5, 97.5])
    use_exact = (G <= EXACT_MAX_G) if exact is None else exact
    p = exact_signflip_p(s, n) if use_exact else (b + 1) / (B + 1)
    return dict(n=n, n_clusters=int(G), mean=float(obs), lo=float(lo), hi=float(hi), p=p,
                p_method='exact' if use_exact else 'monte_carlo')


def holm(p):
    """Holm step-down adjusted p-values (same order as input)."""
    p = np.asarray(p, dtype=float); m = len(p)
    if m == 0:
        return p
    order = np.argsort(p, kind='stable')
    adj = np.empty(m); run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * p[i]))
        adj[i] = run
    return adj
