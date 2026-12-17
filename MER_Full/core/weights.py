"""Donor weighting shared by E12d and later experiments.

donor_weights(u, T) turns one row of utilities over donors (nan = donor not in the pool) into weights:
  T = 0        Top1: all weight on the first argmax of u among valid donors (np.argmax tie rule of E12, i.e. the
               lowest donor index wins a tie; donors are indexed in client order).
  0 < T < inf  softmax(u / T) over valid donors, max subtracted before exp (identical arithmetic to e12.run).
  T = inf      Uniform over valid donors (utilities ignored).
Returns None when the pool is empty (caller keeps the local block and records a fallback).
"""
import math
import numpy as np

T_GRID = (0.0, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, math.inf)


def parse_temps(spec):
    """'0,.003,inf' -> [0.0, 0.003, inf]. Rejects negative and NaN."""
    out = []
    for tok in str(spec).split(','):
        tok = tok.strip().lower()
        if not tok:
            continue
        t = math.inf if tok in ('inf', '+inf', 'infinity') else float(tok)
        if math.isnan(t) or t < 0:
            raise ValueError(f'Invalid temperature {tok!r}: must be >= 0 or inf')
        out.append(t)
    if not out:
        raise ValueError('Empty temperature list')
    return out


def t_str(T):
    """Stable text form used in file names and JSON ('inf' for infinity)."""
    return 'inf' if math.isinf(T) else f'{T:g}'


def t_from_str(s):
    return math.inf if s == 'inf' else float(s)


def donor_weights(u, T):
    u = np.asarray(u, dtype=float)
    ok = ~np.isnan(u)
    if not ok.any():
        return None
    a = np.zeros(len(u))
    if T == 0:
        a[np.flatnonzero(ok)[np.argmax(u[ok])]] = 1.0
    elif math.isinf(T):
        a[ok] = 1.0 / ok.sum()
    else:
        e = u[ok] / T
        a[ok] = np.exp(e - e.max())
        a /= a.sum()
    return a


def n_eff(w):
    """Effective number of donors 1 / sum w^2 (nan for an empty pool)."""
    if w is None:
        return float('nan')
    return float(1.0 / np.sum(np.square(w)))


def entropy(w, K):
    """Normalised entropy -sum w log w / log K with 0 log 0 = 0; 0 when K = 1, nan when K = 0."""
    if w is None or K == 0:
        return float('nan')
    if K == 1:
        return 0.0
    p = w[w > 0]
    return float(-(p * np.log(p)).sum() / math.log(K))
