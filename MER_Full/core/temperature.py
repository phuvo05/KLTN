"""Temperature policies for E15 (adaptive temperature of the donor softmax).

Every policy returns (T, reason) for one row of utilities u over donors (nan = not in the pool) with sampling
variances v (= SE^2 of each utility, e12f.to_uv), the state name s and the block m. reason is '' when the policy
applied and a fallback tag otherwise ('empty', 'k_le_1', 'tie', 'n_lt_2', 'below', 'above'); fallbacks are logged.

  fixed      T = T_fixed (one value for every (s, m)); the E12d-locked T0 is fixed with T_fixed = T0
  mod        T = T0 * f for block m == mod, T0 otherwise
  ctx        T = T0 * f for missing-modality states (s != 'own'), T0 for own
  unc        T = T0 + gamma * sqrt(mean_j v_j) over valid donors; v undefined (utility sample n < 2) -> T0, 'n_lt_2'
  ent        T such that the normalised entropy H(softmax(u / T)) equals h, found by bisection on log T inside the
             locked range [T_MIN, T_MAX] (H is non-decreasing in T). K <= 1 -> T0 ('k_le_1'); all valid utilities
             equal -> T0 ('tie', H = 1 for every T); h below H(T_MIN) -> T_MIN ('below'); above H(T_MAX) -> T_MAX
             ('above').
gamma = 0 (unc), f = 1 (mod, ctx) and T_fixed = T0 reproduce the baseline exactly (same T for every row).
"""
import math

import numpy as np

from core.weights import donor_weights, entropy

GAMMAS = (0.0, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0)
ENT_TARGETS = (0.1, 0.25, 0.5, 0.75, 0.9)
FACTORS = (0.1, 10.0)
T_MIN, T_MAX = 1e-4, 10.0
BISECT_ITERS = 60


def ent_at(u, T):
    a = donor_weights(u, T)
    return entropy(a, int((~np.isnan(np.asarray(u, float))).sum()))


def ent_temperature(u, h, T0, lo=T_MIN, hi=T_MAX, iters=BISECT_ITERS):
    u = np.asarray(u, dtype=float)
    ok = ~np.isnan(u)
    k = int(ok.sum())
    if k == 0:
        return T0, 'empty'
    if k == 1:
        return T0, 'k_le_1'
    if np.ptp(u[ok]) == 0:
        return T0, 'tie'
    h_lo, h_hi = ent_at(u, lo), ent_at(u, hi)
    if h <= h_lo:
        return lo, 'below' if h < h_lo else ''
    if h >= h_hi:
        return hi, 'above' if h > h_hi else ''
    a, b = math.log(lo), math.log(hi)
    for _ in range(iters):
        mid = 0.5 * (a + b)
        if ent_at(u, math.exp(mid)) < h:
            a = mid
        else:
            b = mid
    return math.exp(0.5 * (a + b)), ''


def unc_temperature(u, v, gamma, T0):
    u = np.asarray(u, dtype=float)
    ok = ~np.isnan(u)
    if not ok.any():
        return T0, 'empty'
    if gamma == 0:
        return T0, ''
    vv = np.asarray(v, dtype=float)[ok]
    if np.isnan(vv).any():
        return T0, 'n_lt_2'
    return T0 + gamma * math.sqrt(float(vv.mean())), ''


def temperature(policy, u, v, s, m, T0):
    """policy: dict(kind=..., value=..., mod=...) as in experiments.e15.SPECS."""
    kind = policy['kind']
    if not (~np.isnan(np.asarray(u, float))).any():
        return T0 if kind != 'fixed' else policy['value'], 'empty'
    if kind == 'fixed':
        return policy['value'], ''
    if kind == 'mod':
        return (T0 * policy['value'] if m == policy['mod'] else T0), ''
    if kind == 'ctx':
        return (T0 * policy['value'] if s != 'own' else T0), ''
    if kind == 'unc':
        return unc_temperature(u, v, policy['value'], T0)
    if kind == 'ent':
        return ent_temperature(u, policy['value'], T0)
    raise ValueError(kind)
