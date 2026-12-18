"""E15 tests (adaptive temperature on protocol v2). Run from MER_Full/: python -m tests.test_e15 [--quick]"""
import math
import sys

import numpy as np

from core.temperature import (T_MAX, T_MIN, ent_at, ent_temperature, temperature, unc_temperature)
from core.weights import donor_weights

FAILED = []
nan = np.nan


def check(name, cond):
    print(('PASS ' if cond else 'FAIL ') + name, flush=True)
    if not cond:
        FAILED.append(name)


def test_units():
    u = np.array([-.05, -.02, nan, -.08, .01]); v = np.array([1e-4, 4e-4, nan, 9e-4, 1e-4])
    T0 = .001
    check('fixed returns its value; mod/ctx with f on other block/own state return T0',
          temperature(dict(kind='fixed', value=.3), u, v, 'own', 'a', T0) == (.3, '')
          and temperature(dict(kind='mod', value=10., mod='v'), u, v, 'own', 'a', T0) == (T0, '')
          and temperature(dict(kind='mod', value=10., mod='v'), u, v, 'own', 'v', T0)[0] == T0 * 10
          and temperature(dict(kind='ctx', value=.1), u, v, 'own', 'a', T0) == (T0, '')
          and math.isclose(temperature(dict(kind='ctx', value=.1), u, v, 'miss_v', 'a', T0)[0], T0 * .1))
    check('unc: gamma = 0 -> T0 exactly; gamma = 2 -> T0 + 2 sqrt(mean v over valid donors)',
          unc_temperature(u, v, 0., T0) == (T0, '')
          and math.isclose(unc_temperature(u, v, 2., T0)[0], T0 + 2 * math.sqrt(np.nanmean(v))))
    check('unc: undefined variance (n < 2) -> T0 with fallback n_lt_2',
          unc_temperature(u, np.full(5, nan), 1., T0) == (T0, 'n_lt_2'))
    check('empty pool: every policy logs empty and donor_weights gives None',
          all(temperature(dict(kind=k, value=.5, mod='a'), np.full(3, nan), np.full(3, nan), 'own', 'a', T0)[1]
              == 'empty' for k in ('fixed', 'mod', 'ctx', 'unc', 'ent')) and donor_weights(np.full(3, nan), 1.) is None)
    ok = True
    for h in (.1, .25, .5, .75, .9):
        T, why = ent_temperature(u, h, T0)
        ok &= why == '' and abs(ent_at(u, T) - h) < 1e-6 and T_MIN < T < T_MAX
    check('ent: bisection hits the target entropy within 1e-6 for every h', ok)
    check('ent: K = 1 -> T0 (k_le_1); ties -> T0 (tie)',
          ent_temperature([nan, .1, nan], .5, T0) == (T0, 'k_le_1')
          and ent_temperature([.1, .1, nan, .1], .5, T0) == (T0, 'tie'))
    big = np.array([0., -50., -60.])
    check('ent: unattainable low target -> T_MIN (below); high target -> T_MAX (above)',
          ent_temperature(np.array([0., -1e-6, -2e-6]), .1, T0) == (T_MIN, "below")
          and ent_temperature(np.array([0., -1., -2.]), 1.0, T0) == (T_MAX, 'above'))
    Ts = [ent_temperature(u, h, T0)[0] for h in (.1, .25, .5, .75, .9)]
    check('ent: T is non-decreasing in the target', all(a <= b for a, b in zip(Ts, Ts[1:])))
    rng = np.random.default_rng(0); ok = True
    for _ in range(200):
        uu = rng.normal(size=7) * .05; uu[rng.random(7) < .3] = nan
        if (~np.isnan(uu)).sum() < 2:
            continue
        H = [ent_at(uu, T) for T in np.geomspace(T_MIN, T_MAX, 40)]
        ok &= all(a <= b + 1e-12 for a, b in zip(H, H[1:]))
    check('normalised entropy is monotone in T (random rows)', ok)


def test_runner(quick):
    if quick:
        print('SKIP runner tests (--quick)')
        return
    from experiments import e14, e15
    from experiments.e12d_temperature import load
    import os
    meld = os.path.join(os.environ.get('KLTN_DATA', '../data'), 'meld_emb.npz')
    for ds, sc, T0 in (('crema', 'S2', .0003), ('meld', 'I', .03)):
        d = load(ds, meld)
        r14, c14 = [], []
        e14.run(ds, d, sc, 'always', T0, 0, 3, r14, c14, [], {}, [], e14.new_cost())
        outs = {}
        for name, pol in ((e15.base_method(T0), None), ('unc0', dict(kind='unc', value=0.)),
                          ('mod1', dict(kind='mod', value=1., mod='a')), ('ctx1', dict(kind='ctx', value=1.))):
            r, c, dg = [], [], []
            e15.run(ds, d, sc, name, T0, 0, 3, r, c, dg, policy=pol)
            outs[name] = (r, dg)
        r15, dg = outs[e15.base_method(T0)]
        same = len(r14) == len(r15) and all(
            np.array_equal(a['es'][s][j], b['es'][s][j]) and a['best_round'] == b['best_round']
            for a, b in zip(r14, r15) for s in a['es'] for j in (0, 1))
        check(f'{ds} {sc}: fixed_T{T0:g} == E14 always (= E13 Raw) bit for bit', same)
        for name in ('unc0', 'mod1', 'ctx1'):
            r = outs[name][0]
            check(f'{ds} {sc}: {name} reproduces the baseline bit for bit', all(
                np.array_equal(a['es'][s][j], b['es'][s][j]) for a, b in zip(r15, r) for s in a['es'] for j in (0, 1)))
        Ts = {x[5] for x in dg}
        check(f'{ds} {sc}: baseline logs T = T0 only (empty pools excepted)', Ts <= {T0})
        r2 = []
        from experiments import e15 as e
        e.run(ds, d, sc, 'x', T0, 0, 3, r2, [], [], policy=dict(kind='ent', value=.5))
        check(f'{ds} {sc}: ent policy runs, probabilities valid', all(
            np.isfinite(x['es'][s][j]).all() and np.allclose(x['es'][s][j].sum(1), 1) for x in r2 for s in x['es']
            for j in (0, 1)))
        yt_ok = all(np.array_equal(a['yt'], b['yt']) and np.array_equal(a['yv'], b['yv']) for a, b in zip(r15, r2))
        check(f'{ds} {sc}: same validation / test labels across policies', yt_ok)


def test_cli(quick):
    from experiments import e15
    a = e15.stage_methods('a', 'crema'); d_c = e15.stage_methods('d', 'crema'); d_m = e15.stage_methods('d', 'meld')
    check('stage a has the 10 grid temperatures incl. Top1 and Uniform',
          len(a) == 10 and 'fixed_T0' in a and 'fixed_Tinf' in a)
    check('stage d: CREMA has mod a/v (4) + ctx (2); MELD adds text (6 + 2)',
          len(d_c) == 6 and len(d_m) == 8 and 'mod_t_x10' in d_m and 'mod_t_x10' not in d_c)
    check('every locked T0 is on the fixed grid',
          all(e15.base_method(t) in e15.SPECS for t in (.001, .0003, .03)))


if __name__ == '__main__':
    q = '--quick' in sys.argv
    test_units(); test_cli(q); test_runner(q)
    print('ALL PASS' if not FAILED else f'{len(FAILED)} FAILED: {FAILED}')
    sys.exit(1 if FAILED else 0)
