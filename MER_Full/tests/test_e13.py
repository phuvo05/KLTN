"""E13 tests (adaptive mixing, protocol v2). Run from MER_Full/: python -m tests.test_e13 [--quick]"""
import os
import sys

import numpy as np

from core.mixing import adaptive_alpha, bri, pooled_alpha, suff

FAILED = []


def check(name, cond):
    print(('PASS ' if cond else 'FAIL ') + name, flush=True)
    if not cond:
        FAILED.append(name)


def objective(a, pl, pf, Y, prior, lam):
    return ((a * pl + (1 - a) * pf - Y) ** 2).sum() + lam * (a - prior) ** 2


def test_alpha():
    rng = np.random.default_rng(0)
    grid = np.linspace(0, 1, 100001)
    ok = True
    for trial in range(30):
        n, C = rng.integers(2, 40), 6
        pl = rng.dirichlet(np.ones(C), n); pf = rng.dirichlet(np.ones(C), n); Y = np.eye(C)[rng.integers(C, size=n)]
        prior, lam = rng.random(), [0, .1, 3, 100][trial % 4]
        a = adaptive_alpha(pl, pf, Y, prior, lam)
        d = pl - pf
        vals = (grid[:, None] ** 2) * (d ** 2).sum() + 2 * grid[:, None] * (d * (pf - Y)).sum() + lam * (grid[:, None] - prior) ** 2
        ab = grid[np.argmin(vals)]
        ok &= abs(a - ab) < 2e-5 and objective(a, pl, pf, Y, prior, lam) <= objective(ab, pl, pf, Y, prior, lam) + 1e-9
    check('closed form = brute-force dense grid (30 random cases, incl. clipping)', ok)
    p = rng.dirichlet(np.ones(4), 10); Y = np.eye(4)[rng.integers(4, size=10)]
    check('d = 0 -> prior', adaptive_alpha(p, p, Y, .37, 0.) == .37)
    pl = rng.dirichlet(np.ones(4), 10)
    check('lambda large -> prior', abs(adaptive_alpha(pl, p, Y, .37, 1e9) - .37) < 1e-6)
    check('alpha clipped to [0, 1]', adaptive_alpha(Y, p, Y, .5, 0) == 1.0 and adaptive_alpha(p, Y, Y, .5, 0) == 0.0)
    perm = rng.permutation(10)
    check('invariant to sample order', np.isclose(adaptive_alpha(pl, p, Y, .2, .3),
                                                   adaptive_alpha(pl[perm], p[perm], Y[perm], .2, .3)))
    for bad in ((-.1, .5), (.1, 1.5)):
        try:
            adaptive_alpha(pl, p, Y, bad[1], bad[0]); check(f'invalid {bad} rejected', False)
        except ValueError:
            check(f'invalid {bad} rejected', True)
    y = rng.integers(4, size=10); y2 = rng.integers(4, size=7)
    pl2, p2 = rng.dirichlet(np.ones(4), 7), rng.dirichlet(np.ones(4), 7)
    pooled = pooled_alpha([suff(pl, p, y), suff(pl2, p2, y2)])
    whole = adaptive_alpha(np.vstack([pl, pl2]), np.vstack([p, p2]), np.eye(4)[np.r_[y, y2]], .5, 0)
    check('pooled sufficient statistics = closed form on concatenated data', np.isclose(pooled, whole))


def test_protocol():
    import e06
    from core import protocol
    from e11 import get
    d = e06.load('emb')
    sids = None
    for sc in ('S2', 'S3'):
        D1, M1, C1, c1, _ = get('crema', sc, 0, d)
        D2, M2, C2, c2, _ = protocol.get_v2('crema', sc, 0, d)
        same = all(a['id'] == b['id'] and a['mods'] == b['mods'] and np.array_equal(a['y'], b['y'])
                   and np.array_equal(a['yv'], b['yv']) and np.array_equal(a['yt'], b['yt'])
                   and a['states'] == b['states'] for a, b in zip(c1, c2))
        check(f'CREMA {sc}: v2 clients, modalities, labels, val and test identical to v1', same and len(c1) == len(c2))
        # v1 features are clip((raw - mu_v1) / sd_v1) of the same sample indices -> index mapping is correct
        test = np.isin(d['phrase'], e06.TEST) & (d['level'] == 'XX')
        mu, sd = d['a'][~test].mean(0), np.maximum(d['a'][~test].std(0), 1e-6)
        ok = all(np.allclose(a['x']['a'], np.clip((d['a'][b['idx']['fit']] - mu) / sd, -4, 4), atol=1e-4)
                 and np.allclose(a['xv']['a'], np.clip((d['a'][b['idx']['val']] - mu) / sd, -4, 4), atol=1e-4)
                 for a, b in zip(c1, c2))
        check(f'CREMA {sc}: v2 sample indices map onto the v1 features', ok)
    # statistics use fitting samples of holders only
    D2, M2, C2, c2, _ = protocol.get_v2('crema', 'S2', 0, d)
    vt = np.concatenate([np.r_[c['idx']['val'], c['idx']['test']] for c in c2])
    nonholder = np.concatenate([c['idx']['fit'] for c in c2 if 'a' not in c['mods']])
    for name, rows in (('validation and test', vt), ('non-holders of audio', nonholder)):
        dd = dict(d); dd['a'] = d['a'].copy(); dd['a'][rows] += 1000.0
        _, _, _, c3, _ = protocol.get_v2('crema', 'S2', 0, dd)
        check(f'audio statistics unaffected by {name}',
              all(np.array_equal(a['x']['a'], b['x']['a']) for a, b in zip(c2, c3) if 'a' in a['mods']))
    alls = [set(map(int, c['idx']['fit'])) | set(map(int, c['idx']['val'])) for c in c2]
    check('fit / val / test disjoint per client', all(not (set(map(int, c['idx']['fit'])) & set(map(int, c['idx']['val'])))
                                                     and not (s & set(map(int, c['idx']['test'])))
                                                     for c, s in zip(c2, alls)))
    meld = os.path.join(os.environ.get('KLTN_DATA', '../data'), 'meld_emb.npz')
    m = dict(np.load(meld, allow_pickle=True))
    D1, _, _, c1, _ = get('meld', 'I', 0, m); D2, _, _, c2, _ = protocol.get_v2('meld', 'I', 0, m)
    check('MELD I: v2 clients, modalities, labels, val and test identical to v1',
          all(a['id'] == b['id'] and a['mods'] == b['mods'] and np.array_equal(a['yv'], b['yv'])
              and np.array_equal(a['yt'], b['yt']) for a, b in zip(c1, c2)))


if __name__ == '__main__':
    test_alpha()
    if '--quick' not in sys.argv:
        test_protocol()
    print('FAILED:', FAILED if FAILED else 'none'); sys.exit(1 if FAILED else 0)
