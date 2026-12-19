"""E17 controlled label heterogeneity on protocol v2 (see preregistration_e17.json).

Only the LABELLED training samples a client holds change; clients, modality masks, test sets and the unsupervised
feature standardisation are the v2 ones at every level (rows are taken from the v2 client dicts, never recomputed).

Stage a (CREMA-D), K training classes per actor:
  per seed, default_rng(5000 + seed), clients in sorted id order: a permutation pi of the C classes, redrawn until
  C_2 = pi[:2] holds >= 2 fitting and >= 1 validation samples of the client (if it has validation). C_K = pi[:K].
  Budget (constant over K): n_fit = |fit with y in C_2|, n_val = |val with y in C_2|. Level K keeps the first
  n_fit fitting and n_val validation samples, in v2 order, whose label is in C_K.
Stage b, Dirichlet delta with a fixed budget B:
  per seed, default_rng(6000 + seed), clients in v2 order: p = g / sum g with g_k ~ Gamma(delta) (one-hot at a
  random class if every g is 0); nf fitting then nv validation draws (nv, nf as core.budget.cap), each: a class from
  p restricted to classes with samples left in that pool, then the next unused sample of that class in v2 order.

Heterogeneity of a labelled set (fit + val): normalised entropy H / log C, Jensen-Shannon divergence (base 2) to a
fixed reference (pooled v2 fit + val labels of every client of the scenario and seed) and class coverage.
"""
import numpy as np

from core import budget as BU

K_LEVELS = (6, 5, 4, 3, 2)
DELTAS = (10, 1, .5, .3, .1)
B_DIR = {'crema': 20, 'meld': 40}
_get_v2 = BU._get_v2
LOG = []          # (dataset, scenario, seed, level, client, redraws)


def lv_str(level):
    kind, v = level
    if kind == 'full':
        return 'full'
    return f'K{v}' if kind == 'K' else f'd{v:g}'


def _take(y, allowed, n):
    """positions (into the v2 order) of the first n samples with label in allowed."""
    pos = np.flatnonzero(np.isin(y, allowed))
    return pos[:n]


def _slice(c, pf, pv):
    out = dict(c)
    out['x'] = {m: v[pf] for m, v in c['x'].items()}; out['y'] = c['y'][pf]
    out['xv'] = {m: v[pv] for m, v in c['xv'].items()}; out['yv'] = c['yv'][pv]
    out['idx'] = dict(c['idx'], fit=c['idx']['fit'][pf], val=c['idx']['val'][pv])
    return out


def class_orders(clients, seed, C, dataset='', scenario=''):
    rng = np.random.default_rng(5000 + seed)
    out = {}
    for c in sorted(clients, key=lambda c: str(c['id'])):
        need_v = len(c['yv']) > 0
        for r in range(1000):
            pi = rng.permutation(C)
            if np.isin(c['y'], pi[:2]).sum() >= 2 and (not need_v or np.isin(c['yv'], pi[:2]).sum() >= 1):
                break
        else:
            raise RuntimeError(f'no feasible class order for {c["id"]}')
        out[c['id']] = pi
        LOG.append((dataset, scenario, seed, 'order', c['id'], r))
    return out


def restrict_classes(c, pi, K):
    c2 = pi[:2]
    nf, nv = int(np.isin(c['y'], c2).sum()), int(np.isin(c['yv'], c2).sum())
    return _slice(c, _take(c['y'], pi[:K], nf), _take(c['yv'], pi[:K], nv))


def dirichlet_p(rng, delta, C):
    g = rng.gamma(delta, size=C)
    if not np.isfinite(g).all() or g.sum() <= 0:
        p = np.zeros(C); p[rng.integers(C)] = 1.
        return p
    return g / g.sum()


def _draw(rng, p, y, n):
    """positions (into y's order) of n draws: class from p over classes still available, next unused sample."""
    C = len(p)
    queues = {k: list(np.flatnonzero(y == k)) for k in range(C)}
    took = []
    for _ in range(min(n, len(y))):
        avail = np.array([len(queues[k]) > 0 for k in range(C)])
        q = p * avail
        if q.sum() <= 0:                       # p has no mass on any class left: uniform over what is left
            q = avail.astype(float)
        k = int(rng.choice(C, p=q / q.sum()))
        took.append(queues[k].pop(0))
    return np.array(sorted(took), dtype=int)


def dirichlet_sample(c, rng, delta, B, C):
    p = dirichlet_p(rng, delta, C)
    nvf, nff = len(c['yv']), len(c['y'])
    nv = min(nvf, max(1, int(round(BU.VAL_FRAC * B)))) if nvf else 0
    nf = min(nff, max(0, int(B) - nv))
    pf = _draw(rng, p, c['y'], nf)
    pv = _draw(rng, p, c['yv'], nv)
    out = _slice(c, pf, pv)
    out['p_dir'] = p
    return out


def make_getter(level):
    """A get_v2 replacement. level: ('K', k) | ('d', delta) | ('full', None) (= v2 itself)."""
    kind, v = level

    def get(dataset, scenario, seed, d):
        D, mods, C, clients, dims = _get_v2(dataset, scenario, seed, d)
        if kind == 'full':
            return D, mods, C, clients, dims
        if kind == 'K':
            orders = class_orders(clients, seed, C, dataset, scenario)
            clients = [restrict_classes(c, orders[c['id']], v) for c in clients]
        else:
            rng = np.random.default_rng(6000 + seed)
            clients = [dirichlet_sample(c, rng, v, B_DIR[dataset], C) for c in clients]
        return D, mods, C, clients, dims
    return get


def reference(clients, C):
    y = np.concatenate([np.concatenate([c['y'], c['yv']]) for c in clients])
    return np.bincount(y.astype(int), minlength=C) / len(y)


def hetero(y, ref, C):
    y = np.asarray(y, int)
    if not len(y):
        return dict(n=0, H=np.nan, JSD=np.nan, coverage=0.)
    q = np.bincount(y, minlength=C) / len(y)
    nz = q > 0
    H = float(-(q[nz] * np.log(q[nz])).sum() / np.log(C))
    m = .5 * (q + ref)

    def kl(a, b):
        k = a > 0
        return float((a[k] * np.log2(a[k] / b[k])).sum())
    return dict(n=int(len(y)), H=H, JSD=.5 * kl(q, m) + .5 * kl(ref, m), coverage=float(nz.mean()))
