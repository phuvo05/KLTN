"""Shared pieces of E14 (transfer gate on protocol v2).

Action semantics for one block (client i, state s, modality m) in one round:
  A = accept  = the Raw candidate AFTER the E12 EMA:  A = agg (round 1) or beta P_i^s[m] + (1 - beta) agg,
                agg = sum_j w_j w_j^m with w = softmax(U_train / T) over the block-compatible pool (self excluded)
  R = reject  = this round's local upload w_i^m
  new P_i^s[m] = R + g (A - R)          (no second EMA; g = 1 is Raw exactly, g = 0 resets the block to the upload)
With g = 0 in every round the own model restarts every round from its own upload, i.e. plain local training on the
same RNG stream; whether that equals the Local pipeline of E11 is checked empirically, not assumed.
"""
import math

import numpy as np


def apply_gate(R, A, g):
    """R + g (A - R) with exact endpoints (g = 1 -> A, g = 0 -> R, bit for bit)."""
    if g == 1.0:
        return A
    if g == 0.0:
        return R
    return R + g * (A - R)


def hard_gate(u):
    """1[max over valid donors > 0]; None for an empty pool. Strict: max == 0 rejects."""
    u = np.asarray(u, dtype=float)
    ok = ~np.isnan(u)
    if not ok.any():
        return None
    return 1.0 if float(np.max(u[ok])) > 0 else 0.0


def score_gate(score, n, se=None, kappa=0.0):
    """Gate on a single scalar score (aggregate utility): 1[score - kappa se > 0].
    Pre-registered fallback: n < 2 (no score or no variance) -> reject (0); kappa = 0 needs n >= 1 only."""
    if n is None or n < 1 or score is None or not np.isfinite(score):
        return 0.0
    if kappa == 0:
        return 1.0 if score > 0 else 0.0
    if n < 2 or se is None or not np.isfinite(se):
        return 0.0
    return 1.0 if score - kappa * se > 0 else 0.0


def softmax_w(u, T):
    u = np.asarray(u, dtype=float); ok = ~np.isnan(u)
    a = np.zeros(len(u))
    if not ok.any():
        return None
    e = u[ok] / T; a[ok] = np.exp(e - e.max()); a /= a.sum()
    return a


def bias_decomposition(u_ref, u_tr):
    """D_j = u_ref - u_tr over donors valid in both; b = mean D; r = D - b.
    Returns dict(K, b, rmse_resid, share_common = K b^2 / sum D^2, sum_r, identity_err) with NA reasons."""
    u_ref, u_tr = np.asarray(u_ref, float), np.asarray(u_tr, float)
    ok = ~np.isnan(u_ref) & ~np.isnan(u_tr)
    K = int(ok.sum())
    if K == 0:
        return dict(K=0, b=np.nan, rmse_resid=np.nan, share_common=np.nan, sum_r=np.nan, identity_err=np.nan,
                    na_reason='empty pool')
    D = u_ref[ok] - u_tr[ok]; b = float(D.mean()); r = D - b
    ss = float(np.sum(D ** 2))
    out = dict(K=K, b=b, rmse_resid=float(np.sqrt(np.mean(r ** 2))), sum_r=float(r.sum()),
               identity_err=abs(ss - (K * b * b + float(np.sum(r ** 2)))), na_reason='')
    if ss <= 0:
        out.update(share_common=np.nan, na_reason='sum D^2 = 0')
    else:
        out['share_common'] = K * b * b / ss
    return out


def spearman(a, b):
    """Spearman rank correlation (average ranks for ties); nan with reason when undefined."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2:
        return np.nan, 'K < 2'

    def rank(x):
        o = np.argsort(x, kind='stable'); r = np.empty(len(x)); r[o] = np.arange(len(x), dtype=float)
        for v in np.unique(x):
            m = x == v
            if m.sum() > 1:
                r[m] = r[m].mean()
        return r
    ra, rb = rank(a), rank(b)
    if ra.std() == 0 or rb.std() == 0:
        return np.nan, 'constant ranks'
    return float(np.corrcoef(ra, rb)[0, 1]), ''


def topk_set(u, k):
    u = np.asarray(u, float); ok = np.flatnonzero(~np.isnan(u))
    return set(ok[np.argsort(-u[ok], kind='stable')][:k].tolist())


def rank_agreement(u_ref, u_tr, T):
    ok = ~np.isnan(u_ref) & ~np.isnan(u_tr)
    K = int(ok.sum())
    if K == 0:
        return dict(K=0, spearman=np.nan, sp_reason='empty pool', top1=np.nan, top5=np.nan, l1_softmax=np.nan)
    a, b = np.where(ok, u_ref, np.nan), np.where(ok, u_tr, np.nan)
    sp, why = spearman(a[ok], b[ok])
    t1 = float(topk_set(a, 1) == topk_set(b, 1)); k5 = min(5, K)
    t5 = len(topk_set(a, k5) & topk_set(b, k5)) / k5
    l1 = float(np.abs(softmax_w(a, T) - softmax_w(b, T)).sum())
    return dict(K=K, spearman=sp, sp_reason=why, top1=t1, top5=t5, l1_softmax=l1)


def choose_anchors(valid_idx, k, rng):
    """min(K, k) anchor donors drawn without replacement, independently of the utilities (sorted ids)."""
    valid_idx = np.asarray(valid_idx)
    if len(valid_idx) == 0:
        return valid_idx
    return np.sort(rng.choice(valid_idx, size=min(k, len(valid_idx)), replace=False))


def anchor_offset(u_cf, u_tr, anchors):
    """b_hat = mean over anchors of (U_cf2 - U_train); nan when no anchor has both values."""
    if len(anchors) == 0:
        return np.nan
    d = np.asarray(u_cf, float)[anchors] - np.asarray(u_tr, float)[anchors]
    d = d[~np.isnan(d)]
    return float(d.mean()) if len(d) else np.nan


def brier_rows(z, y):
    """Per-sample Brier of softmax(z) (summed over classes)."""
    z = z - z.max(-1, keepdims=True); p = np.exp(z); p /= p.sum(-1, keepdims=True)
    return ((p - np.eye(p.shape[-1])[y]) ** 2).sum(-1)


KAPPAS = (0.0, 0.5, 1.0, 1.64, 1.96, 2.58)
ANCHOR_BUDGETS = (1, 3, 5)
AUDIT_ROUNDS = (1, 5, 10, 25, 50)
INF = math.inf
