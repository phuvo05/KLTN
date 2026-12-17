"""E12d tests. Run from MER_Full/: python -m tests.test_e12d [--quick]
--quick skips the tests that train on CREMA-D (weights, parser, diagnostics and resume only)."""
import math
import sys
import tempfile
from pathlib import Path

import numpy as np

import e06
import e12
from core.weights import donor_weights, entropy, n_eff, parse_temps, t_from_str, t_str
from experiments import e12d_temperature as E

FAILED = []


def check(name, cond):
    print(('PASS ' if cond else 'FAIL ') + name, flush=True)
    if not cond:
        FAILED.append(name)


def raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False


def test_weights():
    nan = np.nan
    cases = {'equal': [.1, .1, .1, .1], 'extreme': [1e6, -1e6, 0., 3.], 'one donor': [nan, .2, nan],
             'self+missing': [nan, -.4, .3, nan, .3]}
    for T in (0., .003, .1, 1., math.inf):
        for name, u in cases.items():
            w = donor_weights(np.array(u), T)
            ok = ~np.isnan(np.array(u))
            check(f'weights {name} T={t_str(T)}: sum 1, >= 0, finite, 0 outside pool',
                  w is not None and np.isclose(w.sum(), 1) and (w >= 0).all() and np.isfinite(w).all()
                  and (w[~ok] == 0).all())
    check('empty pool -> None (fallback)', donor_weights(np.array([nan, nan]), .01) is None)
    check('T=0 tie -> first valid donor (E12 rule)', donor_weights(np.array([nan, .3, .3]), 0)[1] == 1)
    check('T=inf ignores utilities', np.allclose(donor_weights(np.array([5., -5., nan, 0.]), math.inf),
                                                 [1 / 3, 1 / 3, 0, 1 / 3]))
    u = np.array([.01, .02, nan, -.01]); T = .01
    e = u[~np.isnan(u)] / T; ref = np.exp(e - e.max()); ref /= ref.sum()
    check('softmax equals E12 arithmetic', np.array_equal(donor_weights(u, T)[~np.isnan(u)], ref))


def test_parser_and_diagnostics():
    check('parse 0,.003,inf', parse_temps('0,.003,inf') == [0.0, 0.003, math.inf])
    check('reject negative T', raises(lambda: parse_temps('-.1')))
    check('reject NaN T', raises(lambda: parse_temps('nan')))
    check('inf stored as "inf" and round-trips', t_str(math.inf) == 'inf' and math.isinf(t_from_str('inf')))
    w = donor_weights(np.array([.1, .2, .3, .4]), math.inf)
    check('Uniform: N_eff = K, H = 1', np.isclose(n_eff(w), 4) and np.isclose(entropy(w, 4), 1))
    w = donor_weights(np.array([.1, .2, .3, .4]), 0)
    check('unique Top1: N_eff = 1, H = 0', np.isclose(n_eff(w), 1) and entropy(w, 4) == 0)
    check('K = 1: H = 0; K = 0: NA', entropy(np.array([1.]), 1) == 0 and math.isnan(entropy(None, 0))
          and math.isnan(n_eff(None)))


def test_expand_and_resume():
    class A: dataset = 'all'; scenario = 'all'; variants = 'raw,raw_ns'; temps = ','.join(
        t_str(t) for t in (0, .0003, .001, .003, .01, .03, .1, .3, 1, math.inf)); seeds = 5; seed0 = 0; smoke = False
    pairs, jobs = E.expand(A)
    check('all expands to 5 scenario pairs', pairs == E.PAIRS)
    check('full matrix 5 x (9 x 2 + 1) x 5 = 475 jobs', len(jobs) == 475)
    A.smoke = True
    check('smoke keeps raw_ns at inf', len(E.expand(A)[1]) == 500)
    A.variants = 'ceb'
    check('unknown variant rejected', raises(lambda: E.expand(A)))
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / 'x.pkl'
        import pandas as pd
        pd.to_pickle(dict(cfg_hash='abc'), p)
        check('resume: matching hash is done, other hash is not', E.done(p, 'abc') and not E.done(p, 'xyz'))
        check('resume: missing or broken file is not done', not E.done(Path(d) / 'none.pkl', 'abc'))


def recs_equal(a, b):
    if len(a) != len(b):
        return False
    for r, s in zip(a, b):
        if (r['client'], r['seed'], r['best_round']) != (s['client'], s['seed'], s['best_round']):
            return False
        for st in r['es']:
            if not (np.array_equal(r['es'][st][0], s['es'][st][0]) and np.array_equal(r['es'][st][1], s['es'][st][1])):
                return False
    return True


def test_training(d):
    R = 2
    for v, T in (('raw', .003), ('raw_ns', 0.)):
        a, b, ca, cb = [], [], [], []
        e12.run('crema', d, 'S1', v, T, 0, R, a, ca)
        E.run('crema', d, 'S1', v, T, 0, R, b, cb, [])
        check(f'E12d loop reproduces e12.run exactly ({v}, T={t_str(T)})', recs_equal(a, b)
              and [x[6:] for x in ca] == [x[6:] for x in cb])
    out = {}
    for v in ('raw', 'raw_ns'):
        for T in (.003, math.inf):
            out[(v, T)] = []; E.run('crema', d, 'S1', v, T, 0, R, out[(v, T)], [], [])
    same_own = all(np.allclose(r['es']['own'][1], s['es']['own'][1], atol=1e-6) and r['best_round'] == s['best_round']
                   for r, s in zip(out[('raw', .003)], out[('raw_ns', .003)]))
    check('raw and raw_ns identical in own at the same T', same_own)
    check('raw and raw_ns identical in every state at T = inf', recs_equal(out[('raw', math.inf)],
                                                                          out[('raw_ns', math.inf)]))
    # test labels never enter checkpoint selection: permute y_test, best rounds and val probabilities unchanged
    orig_get = E.get

    def shuffled_get(*a, **k):
        D, MODS, C, clients, dims = orig_get(*a, **k)
        for c in clients:
            c['yt'] = np.random.default_rng(7).permutation(c['yt'])
        return D, MODS, C, clients, dims
    E.get = shuffled_get
    try:
        p = []; E.run('crema', d, 'S1', 'raw', .003, 0, R, p, [], [])
    finally:
        E.get = orig_get
    check('permuting test labels leaves checkpoints and val probabilities unchanged',
          all(r['best_round'] == s['best_round'] and np.array_equal(r['es']['own'][0], s['es']['own'][0])
              for r, s in zip(out[('raw', .003)], p)))


if __name__ == '__main__':
    test_weights(); test_parser_and_diagnostics(); test_expand_and_resume()
    if '--quick' not in sys.argv:
        test_training(e06.load('emb'))
    print('FAILED:', FAILED if FAILED else 'none')
    sys.exit(1 if FAILED else 0)
