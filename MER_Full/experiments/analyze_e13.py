"""E13 stage 2: Adaptive Local-Federated mixing on the protocol-v2 cache (post-processing only).

For every federated base method A (fedavg, fedmsplit, yin, ours, raw, raw_ns) and client i, mix
p = alpha p_local + (1 - alpha) p_A with alpha from the client's validation set only. Rules:
  fed_only (0), local_only (1), fixed_0.5, global (E11 grid alpha_g pooled over the clients of the seed),
  client_grid (E11 alpha_c), sample_shrink (E11 alpha_s = (n alpha_c + 20 alpha_g)/(n + 20), the baseline),
  closed_form (ridge with lambda = 0: continuous per-client optimum), ridge (lambda selected below),
  sample_shrink_lp (alpha_s with the ridge prior, isolates the ridge form from the prior),
  ridge_state (ridge per test state on that state's simulated-mask validation predictions; same lambda).
Prior for ridge: alpha_g^LOCO = sample-pooled closed-form alpha over the OTHER clients of the same
(dataset, scenario, seed, method) on own-state validation (no copy of client i in any seed is used: priors are
pooled within one seed only). lambda in [0, .01, .03, .1, .3, 1, 3, 10, 30, 100] is selected per
(dataset, scenario, method) by inner 2-fold validation: each client's validation set is halved (fixed RNG), alpha is
fitted on one half and scored on the other; summed Brier over clients, seeds and both folds; ties -> larger lambda.
Test labels are used only for reporting. Contrast families (Holm within each, delta = candidate - reference):
  P   ridge - sample_shrink on base raw                    [primary]
  P2  ridge - sample_shrink on the other bases
  R   ridge - sample_shrink_lp (all bases)
  S   ridge_state - ridge, missing-modality states (all bases)
Outputs (in --out): alpha_by_client.csv, lambda.csv, summary.csv, contrasts.csv, base_v2.csv, checks.json
Usage: python -m experiments.analyze_e13 --base results_e13/base --out results_e13/mix
"""
import argparse
import json
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from core.mixing import GRID, N0, adaptive_alpha, bri, pooled_alpha, suff, val_curve
from core.results import index, invalid_probabilities, load_jobs
from core.stats import holm, paired_test

LAMBDAS = [0, .01, .03, .1, .3, 1, 3, 10, 30, 100]
FED = ('fedavg', 'fedmsplit', 'yin', 'ours', 'raw', 'raw_ns')
RULES = ('fed_only', 'local_only', 'fixed_0.5', 'global', 'client_grid', 'sample_shrink', 'closed_form', 'ridge',
         'sample_shrink_lp', 'ridge_state')


def halves(key, n):
    rng = np.random.default_rng(zlib.crc32(repr(key).encode()))
    p = rng.permutation(n)
    return np.sort(p[:n // 2]), np.sort(p[n // 2:])


def loco_prior(st, cl):
    return pooled_alpha([v for k, v in st.items() if k != cl])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', default='results_e13/base'); ap.add_argument('--out', default='results_e13/mix')
    ap.add_argument('--B', type=int, default=10000)
    args = ap.parse_args(argv)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    man, jobs, missing = load_jobs(args.base)
    recs = [r for o in jobs for r in o['recs']]
    checks = dict(jobs_expected=len(man['jobs_expected']), jobs_found=len(jobs), missing=missing,
                  status='complete' if not missing else 'partial', invalid_probability_arrays=invalid_probabilities(recs))
    # split sanity: fit / val / test sample indices disjoint for every client and seed
    overlap = 0
    for o in jobs:
        for cid, ix in o['split'].items():
            a, b, c = (set(map(int, ix[k])) for k in ('fit', 'val', 'test'))
            overlap += len(a & b) + len(a & c) + len(b & c)
    checks['split_overlap_samples'] = overlap
    by = index(recs)
    # identical validation labels for local and every base method
    checks['yv_mismatch'] = sum(1 for ms in by.values() for r in ms.values()
                                if 'local' in ms and not np.array_equal(ms['local']['yv'], r['yv']))

    # ------------------------------------------------------------------ base methods on v2 (no mixing)
    rows = []
    for (ds, sc, seed, cl), ms in by.items():
        for m, r in ms.items():
            for s, (pv, pt) in r['es'].items():
                rows.append((ds, sc, seed, cl, m, s, bri(pt, r['yt']).mean()))
    b2 = pd.DataFrame(rows, columns=['dataset', 'scenario', 'seed', 'client', 'method', 'state', 'brier'])
    (b2.groupby(['dataset', 'scenario', 'state', 'method', 'client']).brier.mean()
       .groupby(['dataset', 'scenario', 'state', 'method']).agg(['size', 'mean']).reset_index()
       .rename(columns={'size': 'n', 'mean': 'brier'}).to_csv(out / 'base_v2.csv', index=False))

    # ------------------------------------------------------------------ per (ds, sc, seed, method) groups
    groups = defaultdict(dict)                    # (ds, sc, seed, m) -> {client: (L, A)}
    for (ds, sc, seed, cl), ms in by.items():
        if 'local' not in ms:
            continue
        for m in FED:
            if m in ms:
                groups[(ds, sc, seed, m)][cl] = (ms['local'], ms[m])

    # lambda by inner 2-fold validation, per (ds, sc, method)
    lam_score = defaultdict(lambda: np.zeros(len(LAMBDAS)))
    for (ds, sc, seed, m), cls in groups.items():
        st = {cl: suff(L['es']['own'][0], A['es']['own'][0], A['yv']) for cl, (L, A) in cls.items()}
        for cl, (L, A) in cls.items():
            n = len(A['yv'])
            if n < 2:
                continue
            prior = loco_prior(st, cl)
            pl, pa, y = L['es']['own'][0], A['es']['own'][0], A['yv']; Y = np.eye(pa.shape[1])[y]
            for fit, ev in (halves((ds, sc, seed, m, cl), n), halves((ds, sc, seed, m, cl), n)[::-1]):
                for li, lam in enumerate(LAMBDAS):
                    a = adaptive_alpha(pl[fit], pa[fit], Y[fit], prior, lam)
                    lam_score[(ds, sc, m)][li] += bri(a * pl[ev] + (1 - a) * pa[ev], y[ev]).sum()
    lam_sel = {}
    lrows = []
    for k, v in lam_score.items():
        best = v.min(); li = max(i for i in range(len(LAMBDAS)) if v[i] <= best + 1e-9)
        lam_sel[k] = LAMBDAS[li]
        for i, lam in enumerate(LAMBDAS):
            lrows.append((*k, lam, v[i], i == li))
    pd.DataFrame(lrows, columns=['dataset', 'scenario', 'method', 'lambda', 'inner_val_brier', 'chosen']).to_csv(
        out / 'lambda.csv', index=False)

    # ------------------------------------------------------------------ alphas and mixed predictions
    arows, rows = [], []
    for (ds, sc, seed, m), cls in groups.items():
        lam = lam_sel[(ds, sc, m)]
        curves = {cl: val_curve(L['es']['own'][0], A['es']['own'][0], A['yv']) for cl, (L, A) in cls.items()}
        ag_grid = GRID[np.argmin(sum(curves.values()))]
        st = {cl: suff(L['es']['own'][0], A['es']['own'][0], A['yv']) for cl, (L, A) in cls.items()}
        states = sorted({s for _, (L, A) in cls.items() for s in A['es']})
        st_s = {s: {cl: suff(L['es'][s][0], A['es'][s][0], A['yv']) for cl, (L, A) in cls.items() if s in A['es']}
                for s in states}
        for cl, (L, A) in cls.items():
            n = len(A['yv']); y = A['yv']; Y = np.eye(A['es']['own'][0].shape[1])[y]
            pl, pa = L['es']['own'][0], A['es']['own'][0]
            ac = GRID[np.argmin(curves[cl])]
            prior = loco_prior(st, cl)
            al = {'fed_only': 0., 'local_only': 1., 'fixed_0.5': .5, 'global': ag_grid, 'client_grid': ac,
                  'sample_shrink': (n * ac + N0 * ag_grid) / (n + N0),
                  'closed_form': adaptive_alpha(pl, pa, Y, prior, 0.),
                  'ridge': adaptive_alpha(pl, pa, Y, prior, lam),
                  'sample_shrink_lp': (n * ac + N0 * prior) / (n + N0)}
            info = float(np.sum((pl - pa) ** 2))
            for rule, a in al.items():
                arows.append((ds, sc, seed, cl, m, rule, n, info, prior if rule in ('ridge', 'closed_form',
                              'sample_shrink_lp') else (ag_grid if rule in ('global', 'sample_shrink') else np.nan),
                              lam if rule == 'ridge' else (0. if rule == 'closed_form' else np.nan), a,
                              bri(a * pl + (1 - a) * pa, y).mean()))
            for s, (pv, pt) in A['es'].items():
                yt = A['yt']; lt = L['es'][s][1]
                lb = bri(lt, yt).mean()
                for rule, a in al.items():
                    p = a * lt + (1 - a) * pt
                    rows.append((ds, sc, seed, cl, m, rule, s, bri(p, yt).mean(), (p.argmax(1) == yt).mean(), lb, a))
                # ridge_state: alpha fitted on this state's validation predictions (simulated mask), same lambda
                ps_prior = loco_prior(st_s[s], cl) if s in st_s else prior
                plv, pav = L['es'][s][0], A['es'][s][0]
                a_s = adaptive_alpha(plv, pav, Y, ps_prior, lam)
                p = a_s * lt + (1 - a_s) * pt
                rows.append((ds, sc, seed, cl, m, 'ridge_state', s, bri(p, yt).mean(), (p.argmax(1) == yt).mean(),
                             lb, a_s))
    al_df = pd.DataFrame(arows, columns=['dataset', 'scenario', 'seed', 'client', 'method', 'rule', 'n_val', 'info',
                                         'prior', 'lambda', 'alpha', 'val_brier'])
    mx = pd.DataFrame(rows, columns=['dataset', 'scenario', 'seed', 'client', 'method', 'rule', 'state', 'brier', 'acc',
                                     'local_brier', 'alpha'])
    cm = mx.groupby(['dataset', 'scenario', 'state', 'method', 'rule', 'client'])[
        ['brier', 'acc', 'local_brier', 'alpha']].mean().reset_index()
    cm['worse'] = (cm.brier > cm.local_brier + 1e-12).astype(float); cm['harm'] = np.maximum(0, cm.brier - cm.local_brier)
    summ = cm.groupby(['dataset', 'scenario', 'state', 'method', 'rule']).agg(
        n=('client', 'size'), brier=('brier', 'mean'), acc=('acc', 'mean'), NTR=('worse', 'mean'),
        Harm=('harm', 'mean'), alpha=('alpha', 'mean')).reset_index()
    summ.to_csv(out / 'summary.csv', index=False)
    tb = cm[cm.state == 'own'].groupby(['dataset', 'scenario', 'method', 'rule', 'client'])[['brier', 'worse']].mean()
    al_df = al_df.merge(tb.groupby(['dataset', 'scenario', 'method', 'rule', 'client']).mean().reset_index().rename(
        columns={'brier': 'test_brier_own', 'worse': 'NTR_own'}), on=['dataset', 'scenario', 'method', 'rule', 'client'],
        how='left')
    al_df.to_csv(out / 'alpha_by_client.csv', index=False)

    # ------------------------------------------------------------------ contrasts
    FAM = [('P', 'ridge', 'sample_shrink', ('raw',), False),
           ('P2', 'ridge', 'sample_shrink', tuple(m for m in FED if m != 'raw'), False),
           ('R', 'ridge', 'sample_shrink_lp', FED, False),
           ('S', 'ridge_state', 'ridge', FED, True)]
    res = []
    for fam, a, b, bases, miss_only in FAM:
        for (ds, sc, s, m), g in cm.groupby(['dataset', 'scenario', 'state', 'method']):
            if m not in bases or (miss_only and s == 'own'):
                continue
            piv = g.pivot(index='client', columns='rule', values='brier')
            dl = (piv[a] - piv[b]).dropna()
            cl = [str(c).split('|')[0] for c in dl.index] if ds == 'meld' else None
            r = paired_test(dl.to_numpy(), cl, B=args.B) if not np.allclose(dl, 0) else dict(
                n=len(dl), n_clusters=len(set(cl)) if cl else len(dl), mean=0., lo=0., hi=0., p=1.)
            res.append(dict(family=fam, dataset=ds, scenario=sc, state=s, base=m, candidate=a, reference=b, **r))
    con = pd.DataFrame(res); con['p_holm'] = np.nan
    for f, idx in con.groupby('family').groups.items():
        con.loc[idx, 'p_holm'] = holm(con.loc[idx, 'p'].to_numpy())
    con.to_csv(out / 'contrasts.csv', index=False)
    checks['lambda_selected'] = {f'{k[0]}_{k[1]}_{k[2]}': v for k, v in lam_sel.items()}
    (out / 'checks.json').write_text(json.dumps(checks, indent=1, default=str))
    pd.set_option('display.width', 250); pd.set_option('display.max_rows', 400)
    print(json.dumps(checks, indent=1, default=str))
    print(con[con.family == 'P'].round(4).to_string(index=False))


if __name__ == '__main__':
    main()
