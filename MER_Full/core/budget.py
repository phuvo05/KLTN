"""E16 label budgets on protocol v2.

A budget B caps the number of LABELLED training samples of a client (fitting + validation together). The labelled
set is a prefix of the client's v2 order, so budgets are nested and 'full' is v2 itself:
  * validation: the first nv_B samples of the v2 validation order, nv_B = min(nv_full, max(1, round(.2 B)))
    (0 for a client without test samples, e.g. MELD '_rest');
  * fitting: the first min(n_fit_full, B - nv_B) samples of the v2 fitting order.
Because v2 orders validation and fitting samples by one random permutation, every prefix is a random subset, and
B < B' implies val_B c val_B' and fit_B c fit_B'. Test samples are never touched. Feature standardisation stays the
v2 one (unsupervised: fitting-pool features, no labels), so the feature space is identical across budgets and only
the labels a client may use change. Every label the methods use (local training, utility subsample, early stopping,
alpha, configuration choice) comes from the returned y / yv.

E16b assigns a budget per client (assign_tiers): per seed, clients (MELD '_rest' included) are permuted with
default_rng(4000 + seed); the first 50% (rounded) get a budget drawn uniformly from 5..10, the next 30% get 20, the
rest 'full'.
"""
import numpy as np

from core import protocol

BUDGETS = (5, 10, 20, 40, 'full')
VAL_FRAC = protocol.VAL_FRAC
_get_v2 = protocol.get_v2           # captured before any rebinding by the E16 worker


def b_str(b):
    return 'full' if b == 'full' else f'{int(b)}'


def cap(c, B):
    """Restrict one get_v2 client dict to budget B (int or 'full'); returns a new dict."""
    if B == 'full':
        return c
    nvf, nff = len(c['yv']), len(c['y'])
    nv = min(nvf, max(1, int(round(VAL_FRAC * B)))) if nvf else 0
    nf = min(nff, max(0, int(B) - nv))
    out = dict(c)
    out['x'] = {m: v[:nf] for m, v in c['x'].items()}; out['y'] = c['y'][:nf]
    out['xv'] = {m: v[:nv] for m, v in c['xv'].items()}; out['yv'] = c['yv'][:nv]
    out['idx'] = dict(c['idx'], fit=c['idx']['fit'][:nf], val=c['idx']['val'][:nv])
    return out


def assign_tiers(ids, seed):
    """{client id: budget} for E16b (see module docstring) and {client id: tier name}."""
    rng = np.random.default_rng(4000 + seed)
    order = [ids[k] for k in rng.permutation(len(ids))]
    n = len(order); n1 = int(round(.5 * n)); n2 = int(round(.3 * n))
    bud, tier = {}, {}
    for r, cid in enumerate(order):
        if r < n1:
            bud[cid] = int(rng.integers(5, 11)); tier[cid] = 'low'
        elif r < n1 + n2:
            bud[cid] = 20; tier[cid] = 'mid'
        else:
            bud[cid] = 'full'; tier[cid] = 'full'
    return bud, tier


def make_getter(budget):
    """A get_v2 replacement. budget: int / 'full' for every client, or 'tiers' (E16b, per seed)."""
    def get(dataset, scenario, seed, d):
        D, mods, C, clients, dims = _get_v2(dataset, scenario, seed, d)
        if budget == 'tiers':
            bud, _ = assign_tiers([c['id'] for c in clients], seed)
            clients = [cap(c, bud[c['id']]) for c in clients]
        else:
            clients = [cap(c, budget) for c in clients]
        return D, mods, C, clients, dims
    return get
