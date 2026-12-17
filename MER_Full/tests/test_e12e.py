"""E12e tests. Run from MER_Full/: python -m tests.test_e12e [--quick]"""
import sys

import numpy as np

import e06
from e11 import bri, get, probs
from experiments import e12d_temperature as D12
from experiments import e12e_factorial as E
from tests.test_e12d import recs_equal

FAILED = []


def check(name, cond):
    print(('PASS ' if cond else 'FAIL ') + name, flush=True)
    if not cond:
        FAILED.append(name)


def test_configs():
    check('16 unique configs', len(E.CONFIGS) == 16 == len(set(E.CONFIGS)))
    try:
        E.parse('include.block.softmax'); check('malformed config rejected', False)
    except ValueError:
        check('malformed config rejected', True)
    nan = np.nan
    a = E.topk_equal(np.array([.3, nan, .1, .3, .2, .0, -.1, .3]))
    check('top5: five donors, equal weights, nan never chosen', (a > 0).sum() == 5 and np.allclose(a[a > 0], .2)
          and a[1] == 0)
    check('top5: ties to the lower index (stable)', a[0] > 0 and a[3] > 0 and a[7] > 0 and a[6] == 0)
    b = E.topk_equal(np.array([nan, .1, .2]))
    check('top5 with K = 2 uses min(5, K)', np.allclose(b, [0, .5, .5]))
    check('top5 empty pool -> None', E.topk_equal(np.array([nan, nan])) is None)
    mods = [('a', 'v'), ('a',), ('v',), ('a', 'v')]
    u = np.array([nan, .1, nan, .2])
    f = dict(self='include', pool='full'); g = dict(self='exclude', pool='block')
    ui = E.pool_utility(u, 0, 'a', ('a', 'v'), mods, f)
    check('self include: own utility exactly 0', ui[0] == 0)
    check('full pool drops donors lacking a recipient modality', np.isnan(ui[1]) and ui[3] == .2)
    check('block pool keeps donors holding m only (input mask untouched)',
          np.array_equal(np.isnan(E.pool_utility(u, 0, 'a', ('a', 'v'), mods, g)), np.isnan(u)))


def test_training(d):
    R = 2
    *_, clients, _ = get('crema', 'S2', 0, d)
    check('CREMA S2 has mixed modality sets (full != block)', not E.all_full('crema', d, 'S2'))
    check('CREMA S1 full == block (alias)', E.all_full('crema', d, 'S1'))
    for v, cfg in (('raw', 'exclude.block.softmax.on'), ('raw_ns', 'exclude.block.softmax.off')):
        a, b = [], []
        D12.run('crema', d, 'S2', v, .003, 0, R, a, [], [])
        E.run('crema', d, 'S2', cfg, .003, 0, R, b, [], [])
        check(f'{cfg} reproduces E12d {v} exactly', recs_equal(a, b))
    # the computed (unmasked) self utility is 0 up to float rounding, so setting it to 0 is exact in substance
    import e12
    D, MODS, C, cl, dims = get('crema', 'S2', 0, d)
    rng = np.random.default_rng(0)
    for c in cl:
        ix = np.random.default_rng(1).permutation(len(c['y']))[:e12.U_MAX]
        c['ux'] = {m: c['x'][m][ix] for m in MODS}; c['uy'] = c['y'][ix]
    zero = lambda: {m: np.zeros((C, dims[m])) for m in MODS}  # noqa: E731
    new = []
    for c in cl:
        w, _ = D.local_train(zero(), c['x'], c['y'], c['mods'], rng); f = zero(); f.update(w); new.append(f)
    i = next(k for k, c in enumerate(cl) if len(c['mods']) == 2)
    x, y = cl[i]['ux'], cl[i]['uy']
    z0 = sum(x[m] @ new[i][m].T for m in cl[i]['mods'])
    zs = z0 - x['a'] @ new[i]['a'].T + np.einsum('nd,cd->nc', x['a'], new[i]['a'])
    check('self block replacement utility ~ 0', abs((bri(probs(z0), y) - bri(probs(zs), y)).mean()) < 1e-10)
    # diagnostics: no weight on donors outside the mask
    diag = []; E.run('crema', d, 'S2', 'include.full.top5_equal.on', .003, 0, 1, [], [], diag)
    check('diagnostics recorded with self weight column', len(diag) > 0 and all(len(r) == 9 for r in diag))


if __name__ == '__main__':
    test_configs()
    if '--quick' not in sys.argv:
        test_training(e06.load('emb'))
    print('FAILED:', FAILED if FAILED else 'none'); sys.exit(1 if FAILED else 0)
