"""E14 tests (gates on protocol v2). Run from MER_Full/: python -m tests.test_e14 [--quick]"""
import sys

import numpy as np

from core.gating import (anchor_offset, apply_gate, bias_decomposition, choose_anchors, hard_gate, rank_agreement,
                         score_gate, softmax_w, spearman)

FAILED = []
nan = np.nan


def check(name, cond):
    print(('PASS ' if cond else 'FAIL ') + name, flush=True)
    if not cond:
        FAILED.append(name)


def test_units():
    rng = np.random.default_rng(0)
    R, A = rng.normal(size=(3, 4)), rng.normal(size=(3, 4))
    check('apply_gate: g = 1 -> A, g = 0 -> R bit for bit, g = .3 linear',
          apply_gate(R, A, 1.0) is A and apply_gate(R, A, 0.0) is R and np.allclose(apply_gate(R, A, .3), R + .3 * (A - R)))
    check('hard gate: empty pool -> None', hard_gate([nan, nan]) is None)
    check('hard gate: all negative -> 0, max == 0 -> 0, one positive -> 1',
          hard_gate([-.1, nan, -.2]) == 0 and hard_gate([0., -1.]) == 0 and hard_gate([nan, -1, 1e-9]) == 1)
    check('score gate fallbacks: n = 0 / non-finite -> reject; lcb with n < 2 -> reject',
          score_gate(.1, 0) == 0 and score_gate(nan, 5) == 0 and score_gate(.1, 1, nan, 1.0) == 0
          and score_gate(.1, 1) == 1)
    check('score gate lcb: .1 - 1.96 * .02 > 0 open, .1 - 2.58 * .05 < 0 closed',
          score_gate(.1, 30, .02, 1.96) == 1 and score_gate(.1, 30, .05, 2.58) == 0)
    # constant shift: softmax unchanged, hard gate can flip
    u = np.array([-.05, -.02, nan, -.08]); c = .03
    check('adding a constant to every U leaves softmax weights unchanged',
          np.allclose(softmax_w(u, .01), softmax_w(u + c, .01)))
    check('... but can flip the hard gate', hard_gate(u) == 0 and hard_gate(u + c) == 1)
    # bias decomposition identity
    ok = True
    for _ in range(50):
        a, b = rng.normal(size=8), rng.normal(size=8); a[rng.random(8) < .2] = nan
        bd = bias_decomposition(a, b)
        ok &= bd['K'] == 0 or (abs(bd['sum_r']) < 1e-10 and bd['identity_err'] < 1e-10)
    check('decomposition: sum r = 0 and sum D^2 = K b^2 + sum r^2 (50 random rows)', ok)
    bd = bias_decomposition(np.array([.1, .2, .3]), np.array([.0, .1, .2]))
    check('pure common shift: share_common = 1, residual 0', np.isclose(bd['share_common'], 1) and bd['rmse_resid'] < 1e-12)
    check('identical vectors: share NA with reason', np.isnan(bias_decomposition(np.ones(3), np.ones(3))['share_common'])
          and bias_decomposition(np.ones(3), np.ones(3))['na_reason'] == 'sum D^2 = 0')
    check('spearman undefined for constant ranks / K < 2', np.isnan(spearman([1, 1, 1], [1, 2, 3])[0])
          and spearman([1], [2])[1] == 'K < 2' and np.isclose(spearman([1, 2, 3], [3, 5, 9])[0], 1))
    ra = rank_agreement(np.array([.3, .1, nan, .2]), np.array([.2, .0, nan, .1]), .01)
    check('rank agreement under a pure shift: spearman 1, top1 1, top5 1, softmax L1 0',
          np.isclose(ra['spearman'], 1) and ra['top1'] == 1 and ra['top5'] == 1 and ra['l1_softmax'] < 1e-12)
    # anchor correction
    utr = rng.normal(-.1, .03, 20); ucf = utr + .08
    J = choose_anchors(np.arange(20), 3, np.random.default_rng(1))
    b = anchor_offset(ucf, utr, J)
    check('anchors: min(K, k) distinct ids, k > K returns all', len(J) == 3 and len(set(J)) == 3
          and len(choose_anchors(np.arange(2), 5, rng)) == 2 and len(choose_anchors(np.array([], int), 3, rng)) == 0)
    check('common-offset fixture: b_hat recovers the offset and the sign of max U_cf',
          np.isclose(b, .08) and hard_gate(utr + b) == hard_gate(ucf))
    res = rng.normal(0, .05, 20); ucf2 = utr + .02 + res                   # donor-specific residuals
    errs = [abs(hard_gate(utr + anchor_offset(ucf2, utr, choose_anchors(np.arange(20), 1, np.random.default_rng(s))))
                - hard_gate(ucf2)) for s in range(200)]
    check('residual fixture: one anchor does not always reproduce the cf2 decision (limit of one offset)',
          0 < np.mean(errs) <= 1)
    check('anchor offset undefined -> nan', np.isnan(anchor_offset(utr, utr, np.array([], int))))


def test_runner():
    from collections import defaultdict
    from core import protocol
    from experiments import e12d_temperature as D12
    from experiments import e14 as E
    from experiments.e12f_crossfit import estimate, to_uv
    d = D12.load('crema', None)
    D12.get = protocol.get_v2
    r1, r2, cost = [], [], E.new_cost()
    D12.run('crema', d, 'S2', 'raw', .0003, 0, 3, r1, [], [])
    E.run('crema', d, 'S2', 'always', .0003, 0, 3, r2, [], [], {}, [], cost)
    check('always (with audits) == E13 raw on v2, every state, val and test, same best round',
          len(r1) == len(r2) and all(a['client'] == b['client'] and a['best_round'] == b['best_round']
                                     and all(np.array_equal(a['es'][s][j], b['es'][s][j]) for s in a['es']
                                             for j in (0, 1)) for a, b in zip(r1, r2)))
    rn, gh = [], {}
    E.run('crema', d, 'S2', 'never', .0003, 0, 3, rn, [], [], gh, [], E.new_cost())
    check('never: g = 0 for every block and round', all((np.asarray(v) == 0).all() for v in gh.values()))
    import e11
    rl = []
    e11.get = protocol.get_v2
    e11.run('crema', d, 'S2', 'local', 0, 3, rl, [])
    same = all(np.allclose(a['es']['own'][1], b['es']['own'][1]) for a, b in zip(rl, rn))
    print('INFO never == E11 Local (v2, own test probabilities, 3 rounds):', same)
    # A = R -> zero utility; swapping A and R flips the sign; hidden modality never read
    D_, MODS, C, cl, dims = protocol.get_v2('crema', 'S2', 0, d)
    c = next(x for x in cl if len(x['mods']) == 2 and len(x['yv']))
    rng = np.random.default_rng(3)
    R = {m: rng.normal(size=(C, dims[m])) for m in MODS}; A = {m: rng.normal(size=(C, dims[m])) for m in MODS}
    x, y = c['x'], c['y']
    check('action utility: A = R -> 0', np.allclose(E.action_delta(x, y, R, R, ('a', 'v'), 'a'), 0))
    Av = dict(R); Av['v'] = A['v']                          # differs from R in block v only
    check('action utility: swapping A and R flips the sign (block, other blocks equal; and joint)',
          np.allclose(E.action_delta(x, y, R, Av, ('a', 'v'), 'v'), -E.action_delta(x, y, Av, R, ('a', 'v'), 'v'))
          and np.allclose(E.action_delta(x, y, R, A, ('a', 'v')), -E.action_delta(x, y, A, R, ('a', 'v'))))
    xg = dict(x); xg['v'] = x['v'] + 1e6
    check('state miss_v: video features are never read',
          np.array_equal(E.action_delta(x, y, R, A, ('a',), 'a'), E.action_delta(xg, y, R, A, ('a',), 'a'))
          and np.array_equal(E.action_delta(x, y, R, A, ('a',)), E.action_delta(xg, y, R, A, ('a',))))
    # outer 2-fold: every fitting sample scored exactly once
    sub = np.random.default_rng(3000)
    for q in cl:
        if not len(q['yv']):
            q['states'] = {'own': q['mods']}
        q['uix'] = sub.permutation(len(q['y']))[:500]; q['ux'] = {m: q['x'][m][q['uix']] for m in MODS}
        q['uy'] = q['y'][q['uix']]
    zero = lambda: {m: np.zeros((C, dims[m])) for m in MODS}  # noqa: E731
    new = [zero() for _ in cl]
    for k, q in enumerate(cl):
        w, _ = D_.local_train(zero(), q['x'], q['y'], q['mods'], np.random.default_rng(k)); new[k].update(w)
    P = {s: zero() for s in c['states']}
    has = {m: np.array([m in q['mods'] for q in cl]) for m in MODS}
    i = cl.index(c)
    ag = E.agg_signals(i, c, P, new, D_, MODS, zero, np.random.default_rng(5), .0003, has, 1, defaultdict(float),
                       proxy=True)
    check('aggregate folds: pooled n equals the fitting-set size for every block and state',
          all(v[2] == len(c['y']) for v in ag['block'].values()) and all(v[2] == len(c['y']) for v in ag['joint'].values()))
    check('round 1 at near-Top1 T: aggregate and best-donor scores are finite, SE reported',
          all(np.isfinite(v[0]) and np.isfinite(v[1]) for v in ag['block'].values()))
    # cf_anchor with every pool donor as anchor == e12f crossfit2 utilities (same RNG seed)
    anchors = {(s, m): np.flatnonzero(has[m] & (np.arange(len(cl)) != i)) for s, ctx in c['states'].items()
               for m in ctx}
    ua = E.cf_anchor(i, c, P['own'], new, D_, MODS, zero, np.random.default_rng(9), defaultdict(float), anchors)
    dd, _ = estimate('crossfit2', i, c, P, new, D_, MODS, zero, np.random.default_rng(9), dict(fits=0))
    check('cf_anchor (all donors) == e12f crossfit2 utilities',
          all(np.allclose(ua[k], to_uv(v, i, has[k[1]])[0], equal_nan=True) for k, v in dd.items()))
    # resume: hash mismatch is not 'done'; fresh audit indices disjoint from fit / val / test
    import tempfile
    import pandas as pd
    from pathlib import Path
    tf = Path(tempfile.mkdtemp()) / 'j.pkl'; pd.to_pickle(dict(cfg_hash='a'), tf)
    check('resume: matching hash done, other hash not done', E.done(tf, 'a') and not E.done(tf, 'b')
          and not E.done(tf.with_name('none.pkl'), 'a'))
    ra = []
    split = E.run('crema', d, 'S3', 'audit80', .0003, 1, 1, ra, [], [], {}, [], E.new_cost())
    ok = all(not (set(v['fresh']) & (set(v['fit']) | set(v['val']) | set(v['test']))) for v in split.values()
             if 'fresh' in v)
    check('audit80: fresh audit samples disjoint from training fit, validation and test', ok
          and any('fresh' in v for v in split.values()))


if __name__ == '__main__':
    test_units()
    if '--quick' not in sys.argv:
        test_runner()
    print('FAILED:', FAILED if FAILED else 'none'); sys.exit(1 if FAILED else 0)
