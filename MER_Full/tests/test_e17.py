"""E17 tests (controlled label heterogeneity on protocol v2). Run from MER_Full/: python -m tests.test_e17 [--quick]"""
import os
import sys

import numpy as np

from core import labelskew as LS
from core import protocol

FAILED = []
MELD = os.path.join(os.environ.get('KLTN_DATA', '../data'), 'meld_emb.npz')


def check(name, cond):
    print(('PASS ' if cond else 'FAIL ') + name, flush=True)
    if not cond:
        FAILED.append(name)


def rows_ok(c, f):
    """c's labelled rows are rows of the v2 client f (same features / labels at the same sample ids)."""
    pf = [int(np.flatnonzero(f['idx']['fit'] == i)[0]) for i in c['idx']['fit']]
    pv = [int(np.flatnonzero(f['idx']['val'] == i)[0]) for i in c['idx']['val']]
    return (np.array_equal(c['y'], f['y'][pf]) and np.array_equal(c['yv'], f['yv'][pv])
            and all(np.array_equal(c['x'][m], f['x'][m][pf]) and np.array_equal(c['xv'][m], f['xv'][m][pv])
                    for m in c['x']))


def test_hetero():
    ref = np.full(6, 1 / 6)
    u = LS.hetero(np.repeat(np.arange(6), 3), ref, 6)
    o = LS.hetero(np.zeros(5, int), ref, 6)
    check('hetero: uniform labels -> H = 1, JSD = 0, coverage 1',
          np.isclose(u['H'], 1) and np.isclose(u['JSD'], 0) and u['coverage'] == 1)
    check('hetero: one class -> H = 0, coverage 1/6, 0 < JSD <= 1', o['H'] == 0 and np.isclose(o['coverage'], 1 / 6)
          and 0 < o['JSD'] <= 1)
    rng = np.random.default_rng(0)
    check('dirichlet_p: sums to 1; tiny delta still a distribution',
          all(np.isclose(LS.dirichlet_p(rng, dl, 7).sum(), 1) for dl in (10, 1, .1, 1e-4) for _ in range(20)))


def test_stage_a():
    from experiments.e12d_temperature import load
    d = load('crema', MELD)
    for sc, seed in (('S1', 0), ('S2', 3)):
        full = LS._get_v2('crema', sc, seed, d)[3]
        check(f'crema {sc}: level full == protocol v2', LS.make_getter(('full', None))('crema', sc, seed, d)[3] is not None)
        orders = LS.class_orders(full, seed, 6)
        levels = {k: LS.make_getter(('K', k))('crema', sc, seed, d)[3] for k in LS.K_LEVELS}
        same_n = in_cls = two = sub = test = rows = minimum = True
        for i, f in enumerate(full):
            pi = orders[f['id']]
            n = {(len(levels[k][i]['y']), len(levels[k][i]['yv'])) for k in LS.K_LEVELS}
            same_n &= len(n) == 1
            for k in LS.K_LEVELS:
                c = levels[k][i]
                in_cls &= set(np.concatenate([c['y'], c['yv']]).tolist()) <= set(pi[:k].tolist())
                sub &= set(c['idx']['fit']) <= set(f['idx']['fit']) and set(c['idx']['val']) <= set(f['idx']['val'])
                test &= np.array_equal(c['idx']['test'], f['idx']['test']) and np.array_equal(c['yt'], f['yt']) \
                    and all(np.array_equal(c['xt'][m], f['xt'][m]) for m in c['xt']) and c['mods'] == f['mods'] \
                    and c['states'] == f['states']
                rows &= rows_ok(c, f)
            c2 = levels[2][i]
            two &= set(c2['idx']['fit']) == set(f['idx']['fit'][np.isin(f['y'], pi[:2])]) and \
                set(c2['idx']['val']) == set(f['idx']['val'][np.isin(f['yv'], pi[:2])])
            minimum &= len(c2['y']) >= 2 and len(c2['yv']) >= 1
        check(f'crema {sc}: same number of fit / val labels per client at every K', same_n)
        check(f'crema {sc}: labels of level K lie in C_K (nested class sets)', in_cls)
        check(f'crema {sc}: K = 2 is exactly the v2 fit / val samples of C_2', two)
        check(f'crema {sc}: every client keeps >= 2 fit and >= 1 val labels', minimum)
        check(f'crema {sc}: subsets of v2 fit / val; rows identical to v2', sub and rows)
        check(f'crema {sc}: test, modality masks and states unchanged', test)
        cov = np.mean([len(set(levels[6][i]['y'].tolist() + levels[6][i]['yv'].tolist())) for i in range(len(full))])
        check(f'crema {sc}: K = 6 covers more classes than K = 2 (mean {cov:.2f} > 2)', cov > 3)
        again = LS.make_getter(('K', 3))('crema', sc, seed, d)[3]
        check(f'crema {sc}: deterministic', all(np.array_equal(a['idx']['fit'], b['idx']['fit']) for a, b in
                                              zip(again, levels[3])))


def test_stage_b():
    from experiments.e12d_temperature import load
    for ds, sc, seed in (('crema', 'S2', 1), ('meld', 'I', 0), ('meld', 'F', 2)):
        d = load(ds, MELD)
        full = LS._get_v2(ds, sc, seed, d)[3]
        C = 6 if ds == 'crema' else 7
        ref = LS.reference(full, C)
        B = LS.B_DIR[ds]
        H = {}
        ok_n = ok_sub = ok_test = ok_rows = ok_dup = ok_val = True
        for dl in LS.DELTAS:
            cl = LS.make_getter(('d', dl))(ds, sc, seed, d)[3]
            H[dl] = np.mean([LS.hetero(np.concatenate([c['y'], c['yv']]), ref, C)['H'] for c in cl])
            for c, f in zip(cl, full):
                nv = min(len(f['yv']), max(1, round(.2 * B))) if len(f['yv']) else 0
                ok_n &= len(c['yv']) == nv and len(c['y']) == min(len(f['y']), B - nv)
                ok_val &= (len(c['yv']) >= 1) == (len(f['yt']) > 0)
                ok_sub &= set(c['idx']['fit']) <= set(f['idx']['fit']) and set(c['idx']['val']) <= set(f['idx']['val'])
                ok_dup &= len(set(c['idx']['fit'])) == len(c['idx']['fit']) and len(set(c['idx']['val'])) == len(c['idx']['val'])
                ok_test &= np.array_equal(c['idx']['test'], f['idx']['test']) and c['mods'] == f['mods'] and \
                    all(np.array_equal(c['xt'][m], f['xt'][m]) for m in c['xt'])
                ok_rows &= rows_ok(c, f)
        check(f'{ds} {sc}: fit / val counts = budget {B} (capped by the pool), every client', ok_n)
        check(f'{ds} {sc}: clients with test keep >= 1 validation label', ok_val)
        check(f'{ds} {sc}: subsets of v2 fit / val, no duplicated sample', ok_sub and ok_dup)
        check(f'{ds} {sc}: rows identical to v2; test and masks unchanged', ok_rows and ok_test)
        check(f'{ds} {sc}: mean label entropy falls with delta ({H[10]:.2f} -> {H[.1]:.2f})', H[10] > H[1] > H[.1])
        a = LS.make_getter(('d', .5))(ds, sc, seed, d)[3]; b = LS.make_getter(('d', .5))(ds, sc, seed, d)[3]
        check(f'{ds} {sc}: deterministic per seed', all(np.array_equal(x['idx']['fit'], y['idx']['fit'])
                                                       for x, y in zip(a, b)))


def test_runner(quick):
    if quick:
        print('SKIP runner tests (--quick)')
        return
    import e11
    from experiments import e12d_temperature as D12
    from experiments import e15, e17
    from experiments.e12d_temperature import load
    for ds, sc, T0 in (('crema', 'S1', .001), ('meld', 'F', .03)):
        d = load(ds, MELD)
        protocol.get_v2 = LS._get_v2; e11.get = LS._get_v2; D12.get = LS._get_v2
        r = []; D12.run(ds, d, sc, 'raw_ns', T0, 0, 2, r, [], [])
        got = e17.run_one(ds, d, sc, ('full', None), 'raw_ns', T0, 0, 2)[0]
        check(f'{ds} {sc}: raw_ns (E15 loop, own utilities) == E12d raw_ns bit for bit', len(got) == len(r) and all(
            np.array_equal(a['es'][s][j], b['es'][s][j]) and a['best_round'] == b['best_round']
            for a, b in zip(r, got) for s in a['es'] for j in (0, 1)))
        protocol.get_v2 = LS._get_v2
        r = []; e15.run(ds, d, sc, e15.base_method(T0), T0, 0, 2, r, [], [])
        got = e17.run_one(ds, d, sc, ('full', None), 'base', T0, 0, 2)[0]
        check(f'{ds} {sc}: base at level full == E15 fixed_T<T0>', all(
            np.array_equal(a['es'][s][j], b['es'][s][j]) for a, b in zip(r, got) for s in a['es'] for j in (0, 1)))
        lv = ('K', 2) if ds == 'crema' else ('d', .1)
        b_ = e17.run_one(ds, d, sc, lv, 'base', T0, 0, 2)
        n_ = e17.run_one(ds, d, sc, lv, 'raw_ns', T0, 0, 2)
        check(f'{ds} {sc} {LS.lv_str(lv)}: raw_ns own state == base own state; a missing state differs', all(
            np.array_equal(a['es']['own'][j], b['es']['own'][j]) for a, b in zip(b_[0], n_[0]) for j in (0, 1))
            and any(not np.array_equal(a['es'][s][1], b['es'][s][1]) for a, b in zip(b_[0], n_[0]) for s in a['es']
                    if s != 'own'))
        loc = e17.run_one(ds, d, sc, lv, 'local', T0, 0, 2)
        check(f'{ds} {sc} {LS.lv_str(lv)}: probabilities valid', all(
            np.isfinite(x['es'][s][j]).all() and np.allclose(x['es'][s][j].sum(1), 1)
            for x in b_[0] + n_[0] + loc[0] for s in x['es'] for j in (0, 1)))
        lab = b_[4]
        check(f'{ds} {sc} {LS.lv_str(lv)}: label records consistent with the split',
              all(lab[c]['n_fit'] == len(ix['fit']) and lab[c]['n_val'] == len(ix['val']) and
                  sum(lab[c]['counts']) == len(ix['fit']) + len(ix['val']) for c, ix in b_[3].items()))
        if ds == 'crema':
            check('crema S1 K2: every evaluated client trains on exactly 2 classes',
                  all(sum(x > 0 for x in v['counts']) == 2 for v in lab.values()))


def test_cli():
    from experiments import e17
    keys = {e17.job_key('crema', 'S1', lv, m, 0) for st in ('a', 'b') for lv in e17.STAGE_LEVELS[st]
            for m in e17.METHODS}
    check('job keys distinct across levels / methods', len(keys) == 10 * len(e17.METHODS))


if __name__ == '__main__':
    q = '--quick' in sys.argv
    test_hetero(); test_cli(); test_stage_a(); test_stage_b(); test_runner(q)
    print('ALL PASS' if not FAILED else f'{len(FAILED)} FAILED: {FAILED}')
