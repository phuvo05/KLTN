"""E12f tests. Run from MER_Full/: python -m tests.test_e12f [--quick]"""
import sys

import numpy as np

import e06
from e11 import get
from experiments import e12d_temperature as D12
from experiments import e12f_crossfit as F
from tests.test_e12d import recs_equal

FAILED = []


def check(name, cond):
    print(('PASS ' if cond else 'FAIL ') + name, flush=True)
    if not cond:
        FAILED.append(name)


def test_folds():
    rng = np.random.default_rng(0)
    for n, k in ((60, 5), (60, 2), (7, 5), (4, 5), (3, 2)):
        fs = F.folds(n, k, rng)
        allp = np.concatenate(fs)
        check(f'folds n={n} k={k}: disjoint, cover 0..n-1 once, 2 <= k <= n//2',
              len(allp) == n and len(np.unique(allp)) == n and 2 <= len(fs) <= max(2, min(k, n // 2)))
    check('topk stable, ignores nan', F.topk(np.array([.3, np.nan, .3, .1, .2, .0, .3])) == {0, 2, 6, 4, 3})
    u, v = F.to_uv(np.array([[1., 2.], [3., 5.], [0., 0.]]), 2, np.array([True, False, True]))
    check('to_uv: self and non-holders are nan; var/n with ddof 1',
          np.isnan(u[1]) and np.isnan(u[2]) and u[0] == 1.5 and np.isclose(v[0], .5 / 2))


def test_training(d):
    a, b = [], []
    D12.run('crema', d, 'S1', 'raw', .003, 0, 2, a, [], [])
    F.run('crema', d, 'S1', 'train', .003, 0, 2, b, [], [], [], [])
    check("'train' estimator reproduces E12d raw exactly (audit at round 1 included)", recs_equal(a, b))
    recs, diag, audit, fl = [], [], [], []
    F.run('crema', d, 'S1', 'crossfit5', .003, 0, 1, recs, [], diag, audit, fl)
    check('crossfit5: 5 extra fits per client, every scored sample once', all(r[3] == 5 and r[4] == 5 for r in fl)
          and all(r[2] == min(500, r[5]) for r in fl))
    check('audit has all five estimators', {r[4] for r in audit} == set(F.ESTIMATORS))
    tr = [r for r in audit if r[4] == 'train']
    check("audit: 'train' overlaps itself fully", all(r[5] == 1 for r in tr))
    # validation data never enter the utility: poison validation features, utilities unchanged
    D, MODS, C, cl, dims = get('crema', 'S1', 0, d)
    for c in cl:
        ix = np.random.default_rng(3000).permutation(len(c['y']))[:500]
        c['uix'] = ix; c['ux'] = {m: c['x'][m][ix] for m in MODS}; c['uy'] = c['y'][ix]
    zero = lambda: {m: np.zeros((C, dims[m])) for m in MODS}  # noqa: E731
    rng = np.random.default_rng(0); new = []
    for c in cl:
        w, _ = D.local_train(zero(), c['x'], c['y'], c['mods'], rng); f = zero(); f.update(w); new.append(f)
    P = {'own': zero(), 'miss_v': zero()}
    r1, _ = F.estimate('holdout', 0, cl[0], P, new, D, MODS, zero, np.random.default_rng(1), dict(fits=0))
    cl[0]['xv'] = {m: np.full_like(cl[0]['xv'][m], np.nan) for m in MODS}
    r2, _ = F.estimate('holdout', 0, cl[0], P, new, D, MODS, zero, np.random.default_rng(1), dict(fits=0))
    check('validation features never used by the utility estimate',
          all(np.array_equal(r1[k], r2[k]) for k in r1))


if __name__ == '__main__':
    test_folds()
    if '--quick' not in sys.argv:
        test_training(e06.load('emb'))
    print('FAILED:', FAILED if FAILED else 'none'); sys.exit(1 if FAILED else 0)
