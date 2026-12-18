"""Analyse E12e (2^4 donor-pool factorial) on the E12d split, with E11 Local and Ours as references.

Pre-registered contrasts (delta = Brier(first level) - Brier(second level), test Brier at the validation-early-stopped
checkpoint, seeds averaged within client, client-balanced; MELD clustered by speaker; B = 10000):
  main effect of a factor = per client, the mean over the 8 combinations of the other three factors of the paired
  difference include-exclude / full-block / top5_equal-softmax / on-off. One family per factor (Holm over cells).
  interactions context x pool and context x weighting = per client, mean over the other two factors of
  (on - off | level 1) - (on - off | level 2). Context effects use missing-modality states only (own: identical).
  Where full == block (aliased scenarios) the pool effect is 0 by construction and not tested.
Descriptive: each config vs E11 Ours and vs E11 Local (NTR, Harm), pool size K, N_eff, fallback rate, self weight.
Outputs (in --runs): factorial.csv, factor_effects.csv, interactions.csv, coverage.csv, checks.json.
Usage: python -m experiments.analyze_e12e --runs results_e12e/full
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from core.mixing import bri
from core.results import e11_records, index, invalid_probabilities, load_jobs
from core.stats import holm, paired_test
from experiments.e12e_factorial import CONFIGS, FACTORS


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', default='results_e12e/full'); ap.add_argument('--e11', default='results_e11')
    ap.add_argument('--B', type=int, default=10000); ap.add_argument('--out', default=None, help='output directory (default: --runs)')
    args = ap.parse_args(argv)
    runs = Path(args.runs); dst = Path(args.out) if args.out else runs; dst.mkdir(parents=True, exist_ok=True)
    man, jobs, missing = load_jobs(runs)
    recs = [r for o in jobs for r in o['recs']]
    checks = dict(jobs_expected=len(man['jobs_expected']), jobs_found=len(jobs), missing=missing,
                  status='complete' if not missing else 'partial', invalid_probability_arrays=invalid_probabilities(recs),
                  aliases=man['aliases'])
    by = index(recs)
    ref = e11_records(args.e11, ('local', 'ours'))
    rows = []
    for k, ms in by.items():
        ds, sc, seed, cl = k
        for cfg in CONFIGS:
            src = man['aliases'].get(f'{ds}_{sc}_{cfg}', cfg)
            r = ms.get(src)
            if r is None:
                continue
            if k in ref and not np.array_equal(ref[k]['local']['yv'], r['yv']):
                raise ValueError('E11 and E12e splits differ')
            for s, (pv, pt) in r['es'].items():
                rows.append((ds, sc, seed, cl, s, cfg, bri(pt, r['yt']).mean(), (pt.argmax(1) == r['yt']).mean()))
        for m in ('local', 'ours'):
            r = ref.get(k, {}).get(m)
            if r is not None:
                for s, (pv, pt) in r['es'].items():
                    rows.append((ds, sc, seed, cl, s, m, bri(pt, r['yt']).mean(), (pt.argmax(1) == r['yt']).mean()))
    df = pd.DataFrame(rows, columns=['dataset', 'scenario', 'seed', 'client', 'state', 'method', 'brier', 'acc'])
    cm = df.groupby(['dataset', 'scenario', 'state', 'method', 'client'])[['brier', 'acc']].mean().reset_index()
    loc = cm[cm.method == 'local'].set_index(['dataset', 'scenario', 'state', 'client']).brier
    cm['local'] = cm.set_index(['dataset', 'scenario', 'state', 'client']).index.map(loc)
    cm['worse'] = (cm.brier > cm.local).astype(float); cm['harm'] = np.maximum(0, cm.brier - cm.local)
    fac = cm.groupby(['dataset', 'scenario', 'state', 'method']).agg(
        n=('client', 'size'), brier=('brier', 'mean'), acc=('acc', 'mean'), NTR=('worse', 'mean'),
        Harm=('harm', 'mean')).reset_index()

    # coverage diagnostics (all rounds; final round separately)
    dg = []
    for o in jobs:
        d = o['diag']
        for last, g in ((False, d), (True, d[d['round'] == d['round'].max()])):
            a = g.groupby(['state', 'mod'], observed=True).agg(K=('K', 'mean'), n_eff=('n_eff', 'mean'),
                                                                fallback=('fallback', 'mean'),
                                                                w_self=('w_self', 'mean'), rows=('K', 'size'))
            a = a.reset_index(); a['final_round'] = last
            for c, v in o['job'].items():
                a[c] = v
            dg.append(a)
    cov = pd.concat(dg)
    cov = cov.groupby(['dataset', 'scenario', 'config', 'final_round', 'state', 'mod'], observed=True).apply(
        lambda x: pd.Series({c: np.average(x[c], weights=x.rows) for c in ('K', 'n_eff', 'fallback', 'w_self')}),
        include_groups=False).reset_index()
    cov.to_csv(dst / 'coverage.csv', index=False)
    fac.to_csv(dst / 'factorial.csv', index=False)
    checks['fallback_rate_max'] = float(cov.fallback.max())

    # ------------------------------------------------------------------ factor main effects
    names = list(FACTORS)
    eff = []
    for (ds, sc, s), g in cm.groupby(['dataset', 'scenario', 'state']):
        piv = g.pivot(index='client', columns='method', values='brier')
        aliased = any(k.startswith(f'{ds}_{sc}_') for k in man['aliases'])
        for fi, f in enumerate(names):
            if f == 'context' and s == 'own':
                continue
            if f == 'pool' and aliased:
                continue
            others = [FACTORS[x] for x in names if x != f]
            diffs = []
            for combo in itertools.product(*others):
                lv = list(combo)
                c1 = '.'.join(lv[:fi] + [FACTORS[f][0]] + lv[fi:]); c2 = '.'.join(lv[:fi] + [FACTORS[f][1]] + lv[fi:])
                if c1 in piv and c2 in piv:
                    diffs.append(piv[c1] - piv[c2])
            if len(diffs) != 8:
                continue
            dl = pd.concat(diffs, axis=1).mean(1).dropna()
            cl = [str(c).split('|')[0] for c in dl.index] if ds == 'meld' else None
            r = paired_test(dl.to_numpy(), cl, B=args.B) if not np.allclose(dl, 0) else dict(
                n=len(dl), n_clusters=len(set(cl)) if cl else len(dl), mean=0., lo=0., hi=0., p=1.)
            eff.append(dict(family=f, dataset=ds, scenario=sc, state=s, contrast=f'{FACTORS[f][0]} - {FACTORS[f][1]}',
                            **r))
    eff = pd.DataFrame(eff)
    eff['p_holm'] = np.nan
    for f, idx in eff.groupby('family').groups.items():
        eff.loc[idx, 'p_holm'] = holm(eff.loc[idx, 'p'].to_numpy())
    eff.to_csv(dst / 'factor_effects.csv', index=False)

    # ------------------------------------------------------------------ interactions with context
    inter = []
    for (ds, sc, s), g in cm.groupby(['dataset', 'scenario', 'state']):
        if s == 'own':
            continue
        piv = g.pivot(index='client', columns='method', values='brier')
        aliased = any(k.startswith(f'{ds}_{sc}_') for k in man['aliases'])
        for other in ('pool', 'weighting'):
            if other == 'pool' and aliased:
                continue
            rest = [x for x in names if x not in ('context', other)]
            parts = []
            for combo in itertools.product(*[FACTORS[x] for x in rest]):
                lv = dict(zip(rest, combo))
                def cfg(ctx, o):
                    d = dict(lv); d['context'] = ctx; d[other] = o
                    return '.'.join(d[x] for x in names)
                a, b = FACTORS[other]
                if all(cfg(c, o) in piv for c in ('on', 'off') for o in (a, b)):
                    parts.append((piv[cfg('on', a)] - piv[cfg('off', a)]) - (piv[cfg('on', b)] - piv[cfg('off', b)]))
            if len(parts) != 4:
                continue
            dl = pd.concat(parts, axis=1).mean(1).dropna()
            cl = [str(c).split('|')[0] for c in dl.index] if ds == 'meld' else None
            r = paired_test(dl.to_numpy(), cl, B=args.B)
            inter.append(dict(family=f'context x {other}', dataset=ds, scenario=sc, state=s,
                              contrast=f'(on-off | {a}) - (on-off | {b})', **r))
    inter = pd.DataFrame(inter)
    if len(inter):
        inter['p_holm'] = np.nan
        for f, idx in inter.groupby('family').groups.items():
            inter.loc[idx, 'p_holm'] = holm(inter.loc[idx, 'p'].to_numpy())
    inter.to_csv(dst / 'interactions.csv', index=False)

    # independent re-check of one main effect
    if len(eff):
        e0 = eff.iloc[0]; g = cm[(cm.dataset == e0.dataset) & (cm.scenario == e0.scenario) & (cm.state == e0.state)]
        f = e0.family; fi = names.index(f); per = []
        for cl_, h in g.groupby('client'):
            v = h.set_index('method').brier; ds_ = []
            for c in CONFIGS:
                p = c.split('.')
                if p[fi] == FACTORS[f][0]:
                    p2 = list(p); p2[fi] = FACTORS[f][1]; ds_.append(v[c] - v['.'.join(p2)])
            per.append(np.mean(ds_))
        checks['recheck_first_effect'] = dict(table=float(e0['mean']), manual=float(np.mean(per)))
    (dst / 'checks.json').write_text(json.dumps(checks, indent=1, default=str))
    pd.set_option('display.width', 250); pd.set_option('display.max_rows', 400)
    print(json.dumps(checks, indent=1, default=str))
    print(eff.round(4).to_string(index=False)); print(inter.round(4).to_string(index=False))


if __name__ == '__main__':
    main()
