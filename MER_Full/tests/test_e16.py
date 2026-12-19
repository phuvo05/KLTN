"""E16 tests (label budgets on protocol v2). Run from MER_Full/: python -m tests.test_e16 [--quick]"""
import os
import sys

import numpy as np

from core import budget as BU
from core import protocol

FAILED = []
MELD = os.path.join(os.environ.get('KLTN_DATA', '../data'), 'meld_emb.npz')


def check(name, cond):
    print(('PASS ' if cond else 'FAIL ') + name, flush=True)
    if not cond:
        FAILED.append(name)


def same_clients(a, b):
    keys = ('x', 'xv', 'xt')
    return len(a) == len(b) and all(
        ca['id'] == cb['id'] and ca['mods'] == cb['mods'] and ca['states'] == cb['states']
        and all(np.array_equal(ca[k][m], cb[k][m]) for k in keys for m in ca[k])
        and all(np.array_equal(ca[k], cb[k]) for k in ('y', 'yv', 'yt'))
        and all(np.array_equal(ca['idx'][k], cb['idx'][k]) for k in ('fit', 'val', 'test'))
        for ca, cb in zip(a, b))


def test_budget_sets():
    from experiments.e12d_temperature import load
    for ds, sc, seed in (('crema', 'S2', 0), ('crema', 'S3', 3), ('meld', 'I', 1), ('meld', 'F', 0)):
        d = load(ds, MELD)
        full = BU._get_v2(ds, sc, seed, d)[3]
        check(f'{ds} {sc}: budget full == protocol v2 exactly',
              same_clients(full, BU.make_getter('full')(ds, sc, seed, d)[3]))
        prev = None; ok_cap = ok_sub = ok_nest = ok_test = ok_val = ok_x = True
        for B in (5, 10, 20, 40):
            cl = BU.make_getter(B)(ds, sc, seed, d)[3]
            for c, f in zip(cl, full):
                ok_cap &= len(c['y']) + len(c['yv']) <= B
                ok_sub &= set(c['idx']['fit']) <= set(f['idx']['fit']) and set(c['idx']['val']) <= set(f['idx']['val'])
                ok_test &= np.array_equal(c['idx']['test'], f['idx']['test']) and np.array_equal(c['yt'], f['yt']) \
                    and all(np.array_equal(c['xt'][m], f['xt'][m]) for m in c['xt'])
                ok_val &= (len(c['yv']) >= 1) == (len(f['yt']) > 0)
                ok_x &= all(np.array_equal(c['x'][m], f['x'][m][:len(c['y'])]) for m in c['x'])
                ok_x &= np.array_equal(c['y'], f['y'][:len(c['y'])]) and np.array_equal(c['yv'], f['yv'][:len(c['yv'])])
            if prev is not None:
                ok_nest &= all(set(p['idx']['fit']) <= set(c['idx']['fit']) and set(p['idx']['val']) <= set(c['idx']['val'])
                               for p, c in zip(prev, cl))
            prev = cl
        check(f'{ds} {sc}: labelled fit + val <= B for every client and budget', ok_cap)
        check(f'{ds} {sc}: budget sets are subsets of the v2 fit / val sets', ok_sub)
        check(f'{ds} {sc}: budgets nested (5 c 10 c 20 c 40)', ok_nest)
        check(f'{ds} {sc}: test indices, labels and features unchanged', ok_test)
        check(f'{ds} {sc}: every client with test keeps >= 1 validation label', ok_val)
        check(f'{ds} {sc}: features / labels are the v2 rows (prefix)', ok_x)
        b5 = BU.make_getter(5)(ds, sc, seed, d)[3]
        exp = [min(len(f['yv']), 1) for f in full]
        check(f'{ds} {sc}: B = 5 gives exactly 1 validation label (when the client has validation)',
              [len(c['yv']) for c in b5] == exp)


def test_tiers():
    ids = [f'c{k}' for k in range(91)]
    b1, t1 = BU.assign_tiers(ids, 0); b2, t2 = BU.assign_tiers(ids, 0); b3, _ = BU.assign_tiers(ids, 1)
    n = len(ids)
    cnt = {k: sum(v == k for v in t1.values()) for k in ('low', 'mid', 'full')}
    check('tiers deterministic per seed, differ across seeds', b1 == b2 and b1 != b3)
    check('tiers 50 / 30 / 20 %', cnt == dict(low=round(.5 * n), mid=round(.3 * n), full=n - round(.5 * n) - round(.3 * n)))
    check('low tier draws 5..10, mid 20, full full',
          all((t1[c] == 'low' and 5 <= b1[c] <= 10) or (t1[c] == 'mid' and b1[c] == 20)
              or (t1[c] == 'full' and b1[c] == 'full') for c in ids)
          and len({b1[c] for c in ids if t1[c] == 'low'}) > 3)
    from experiments.e12d_temperature import load
    d = load('meld', MELD)
    full = BU._get_v2('meld', 'I', 2, d)[3]
    cl = BU.make_getter('tiers')('meld', 'I', 2, d)[3]
    bud, _ = BU.assign_tiers([c['id'] for c in full], 2)
    check('tiers getter: each client within its assigned budget, full tier == v2',
          all((bud[c['id']] == 'full' and same_clients([c], [f])) or
              (bud[c['id']] != 'full' and len(c['y']) + len(c['yv']) <= bud[c['id']]) for c, f in zip(cl, full)))


def test_runner(quick):
    if quick:
        print('SKIP runner tests (--quick)')
        return
    import e11
    from experiments import e15, e16
    from experiments.e12d_temperature import load
    for ds, sc, T0 in (('crema', 'S1', .001), ('meld', 'F', .03)):
        d = load(ds, MELD)
        protocol.get_v2 = BU._get_v2; e11.get = BU._get_v2
        ref = {}
        r = []; e15.run(ds, d, sc, e15.base_method(T0), T0, 0, 2, r, [], []); ref['base'] = r
        r = []; e11.run(ds, d, sc, 'local', 0, 2, r, []); ref['local'] = r
        for m in ('base', 'local'):
            got = e16.run_one(ds, d, sc, 'full', m, T0, 0, 2)[0]
            check(f'{ds} {sc}: budget full {m} == E15/E13 run bit for bit', len(got) == len(ref[m]) and all(
                np.array_equal(a['es'][s][j], b['es'][s][j]) and a['best_round'] == b['best_round']
                for a, b in zip(ref[m], got) for s in a['es'] for j in (0, 1)))
        # labels outside the budget must not matter
        recs, _, _, split, labels, _ = e16.run_one(ds, d, sc, 5, 'base', T0, 0, 2)
        loc = e16.run_one(ds, d, sc, 5, 'local', T0, 0, 2)[0]
        used = set()
        for ix in split.values():
            used |= set(map(int, ix['fit'])) | set(map(int, ix['val'])) | set(map(int, ix['test']))
        check(f'{ds} {sc}: B = 5 uses <= 5 labels per client', all(v['n_fit'] + v['n_val'] <= 5 for v in labels.values()))
        d2 = dict(d); y = d['y'].copy(); rng = np.random.default_rng(9)
        other = np.array([k for k in range(len(y)) if k not in used])
        C = int(y.max()) + 1
        y[other] = (y[other] + rng.integers(1, C, len(other))) % C
        d2['y'] = y
        rec2 = e16.run_one(ds, d2, sc, 5, 'base', T0, 0, 2)[0]
        loc2 = e16.run_one(ds, d2, sc, 5, 'local', T0, 0, 2)[0]
        check(f'{ds} {sc}: changing every label outside the budget changes nothing (base, local)', all(
            np.array_equal(a['es'][s][j], b['es'][s][j]) for x, z in ((recs, rec2), (loc, loc2))
            for a, b in zip(x, z) for s in a['es'] for j in (0, 1)) and len(other) > 100)
        check(f'{ds} {sc}: probabilities valid at B = 5', all(
            np.isfinite(x['es'][s][j]).all() and np.allclose(x['es'][s][j].sum(1), 1)
            for x in recs + loc for s in x['es'] for j in (0, 1)))


def test_cli():
    from experiments import e16
    check('job keys distinct across budgets / methods',
          len({e16.job_key('crema', 'S1', b, m, 0) for b in (5, 10, 20, 40, 'tiers') for m in e16.METHODS}) == 30)


if __name__ == '__main__':
    q = '--quick' in sys.argv
    test_tiers(); test_budget_sets(); test_cli(); test_runner(q)
    print('ALL PASS' if not FAILED else f'{len(FAILED)} FAILED: {FAILED}')
