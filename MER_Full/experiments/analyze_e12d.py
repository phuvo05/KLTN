"""Analyse E12d (temperature sweep, Top1, Uniform) against the same split and the E11 Local model.

Pre-registered rules (fixed before the full run was read):
  * Selection score = client-balanced own-state validation Brier at the early-stopped checkpoint (seeds averaged
    within client first, then clients averaged), per dataset/scenario/variant. Test data are never used.
  * raw_sel   = raw at the best finite positive T (0 < T < inf). Tie (|diff| <= 1e-9): the larger T.
  * raw_grid  = raw at the best T over the whole grid including 0 (Top1) and inf (Uniform); same tie rule.
  * raw_ns_lk = raw_ns at the T locked by raw_sel (same T for both sides of the context contrast).
  * uniform   = raw at T = inf (identical to raw_ns at inf, checked in the smoke run and tests).
  * top1      = raw at T = 0 (descriptive only).
  * '+local_s' = mixing with E11 Local, alpha_s chosen on validation (core.mixing).
Families (Holm within each; delta = Brier(candidate) - Brier(reference), negative = candidate better):
  A  raw_sel vs uniform, every (dataset, scenario, state)       [primary]
  A+ raw_sel+local_s vs uniform+local_s
  B  raw_grid vs uniform
  C  raw_sel vs raw_ns_lk, missing-modality states only        (own is identical by construction)
  C+ raw_sel+local_s vs raw_ns_lk+local_s
  D  top1 vs uniform                                           (descriptive)
Clients: seeds averaged within client; CREMA-D clients are actors; MELD clients (speaker|season) are resampled
and sign-flipped by speaker cluster. B = 10000, p = (b + 1) / (B + 1).
Outputs (in --runs): temperature_curve.csv, tsel.csv, summary.csv, contrasts.csv, per_client.csv,
effective_donors.csv, entropy.csv, checks.json.
Usage: python -m experiments.analyze_e12d --runs results_e12d/full [--e12c raw_ns_check.*/results_e12]
"""
import argparse
import glob
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from core.mixing import alpha_s, bri, val_curve
from core.stats import holm, paired_test
from core.weights import t_from_str

TIE = 1e-9


def load_jobs(runs):
    man = json.loads((runs / 'manifest.json').read_text())
    jobs, seen = [], set()
    for key in man['jobs_expected']:
        f = runs / 'jobs' / f'{key}.pkl'
        if not f.exists():
            continue
        o = pd.read_pickle(f)
        if o['cfg_hash'] != man['config']['hash']:
            raise ValueError(f'{f.name}: config hash differs from manifest')
        if o['key'] in seen:
            raise ValueError(f'duplicate job {o["key"]}')
        seen.add(o['key']); jobs.append(o)
    missing = sorted(set(man['jobs_expected']) - seen)
    return man, jobs, missing


def client_mean(df, val):
    """seed-average within client, then client-balanced mean."""
    return df.groupby('client')[val].mean().mean()


def choose(tv, allowed):
    """tv: DataFrame T, val (client-balanced). Min val; ties -> larger T."""
    g = tv[tv['T'].map(allowed)].sort_values('T')
    best = g['val'].min()
    return g[g['val'] <= best + TIE]['T'].max()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', default='results_e12d/full'); ap.add_argument('--e11', default='results_e11')
    ap.add_argument('--e12c', default=None, help='raw_ns_check.*/results_e12 to verify v1 reproduction')
    ap.add_argument('--B', type=int, default=10000); ap.add_argument('--out', default=None, help='output directory (default: --runs)')
    args = ap.parse_args(argv)
    runs = Path(args.runs); dst = Path(args.out) if args.out else runs; dst.mkdir(parents=True, exist_ok=True)
    man, jobs, missing = load_jobs(runs)
    checks = dict(jobs_expected=len(man['jobs_expected']), jobs_found=len(jobs), missing=missing,
                  status='complete' if not missing else 'partial')

    # ------------------------------------------------------------------ records and validity
    recs = [r for o in jobs for r in o['recs']]
    bad = 0
    for r in recs:
        for s, (pv, pt) in r['es'].items():
            for p in (pv, pt):
                if not (np.isfinite(p).all() and (p >= 0).all() and np.allclose(p.sum(1), 1, atol=1e-6)):
                    bad += 1
    checks['invalid_probability_arrays'] = bad
    by = defaultdict(dict)
    for r in recs:
        k = (r['dataset'], r['scenario'], r['seed'], r['client'])
        if r['method'] in by[k]:
            raise ValueError(f'duplicate record {k} {r["method"]}')
        by[k][r['method']] = r
    e11 = {}
    for f in sorted(Path(args.e11).glob('*_*.pkl')):
        for r in pd.read_pickle(f):
            if r['method'] == 'local':
                e11[(r['dataset'], r['scenario'], r['seed'], r['client'])] = r
    mism = sum(1 for k, ms in by.items() for r in ms.values()
               if k in e11 and not np.array_equal(e11[k]['yv'], r['yv']))
    checks['local_split_mismatch'] = mism
    if mism:
        raise ValueError('E11 Local and E12d use different validation splits')

    # ------------------------------------------------------------------ E12c reproduction (v1)
    if args.e12c:
        old = defaultdict(dict)
        for f in sorted(glob.glob(str(Path(args.e12c) / '*.pkl'))):
            for r in pd.read_pickle(f):
                old[(r['dataset'], r['scenario'], r['seed'], r['client'])][r['method']] = r
        same = tot = 0
        for k, ms in by.items():
            for m, r in ms.items():
                o = old.get(k, {}).get(m)
                if o is None:
                    continue
                tot += 1
                same += int(o['best_round'] == r['best_round'] and all(
                    np.array_equal(o['es'][s][1], r['es'][s][1]) for s in r['es']))
        checks['e12c_reproduction'] = dict(compared=tot, identical=same)

    # ------------------------------------------------------------------ per-client table
    rows = []
    for (ds, sc, seed, cl), ms in by.items():
        for m, r in ms.items():
            var, ts = m.rsplit('_T', 1)
            for s, (pv, pt) in r['es'].items():
                rows.append((ds, sc, seed, cl, var, ts, s, bri(r['es']['own'][0], r['yv']).mean(),
                             bri(pt, r['yt']).mean(), (pt.argmax(1) == r['yt']).mean(), r['best_round']))
    pc = pd.DataFrame(rows, columns=['dataset', 'scenario', 'seed', 'client', 'variant', 'T', 'state', 'val_own',
                                     'brier', 'acc', 'best_round'])
    pc['Tnum'] = pc['T'].map(t_from_str)

    # temperature curve (validation drives selection; test columns are reported only)
    tc = (pc.groupby(['dataset', 'scenario', 'variant', 'T', 'Tnum', 'state', 'client'])[['val_own', 'brier']].mean()
          .groupby(['dataset', 'scenario', 'variant', 'T', 'Tnum', 'state']).mean().reset_index()
          .sort_values(['dataset', 'scenario', 'variant', 'state', 'Tnum']))
    tc.to_csv(dst / 'temperature_curve.csv', index=False)

    # ------------------------------------------------------------------ T selection
    own = tc[tc.state == 'own'][['dataset', 'scenario', 'variant', 'T', 'Tnum', 'val_own']].rename(
        columns={'val_own': 'val', 'Tnum': 'Tn'})
    fin = lambda t: 0 < t < math.inf  # noqa: E731
    anyT = lambda t: True  # noqa: E731
    sel, trows = {}, []
    for (ds, sc), g in own.groupby(['dataset', 'scenario']):
        raw = g[g.variant == 'raw'].rename(columns={'Tn': 'T_', 'T': 'Ts'}).rename(columns={'T_': 'T'})
        t_fin = choose(raw, fin); t_all = choose(raw, anyT)
        sel[(ds, sc)] = dict(raw_sel=t_fin, raw_grid=t_all)
        for _, x in raw.iterrows():
            trows.append((ds, sc, 'raw', x['Ts'], x['val'], x['T'] == t_fin, x['T'] == t_all))
        ns = g[g.variant == 'raw_ns']
        for _, x in ns.iterrows():
            trows.append((ds, sc, 'raw_ns', x['T'], x['val'], x['Tn'] == t_fin, False))
    tsel = pd.DataFrame(trows, columns=['dataset', 'scenario', 'variant', 'T', 'val_own', 'chosen_finite',
                                        'chosen_grid'])
    tsel.to_csv(dst / 'tsel.csv', index=False)

    def tname(t):
        return 'inf' if math.isinf(t) else f'{t:g}'

    # ------------------------------------------------------------------ methods + mixing with Local
    meth = {}                                          # (ds, sc, seed, client) -> {label: record}
    for k, ms in by.items():
        ds, sc = k[:2]; s = sel[(ds, sc)]
        lab = {'raw_sel': f'raw_T{tname(s["raw_sel"])}', 'raw_grid': f'raw_T{tname(s["raw_grid"])}',
               'raw_ns_lk': f'raw_ns_T{tname(s["raw_sel"])}', 'uniform': 'raw_Tinf', 'top1': 'raw_T0'}
        meth[k] = {a: ms[b] for a, b in lab.items() if b in ms}
    curves, nval = defaultdict(dict), {}
    for k, ms in meth.items():
        L = e11.get(k)
        if L is None:
            continue
        for a, r in ms.items():
            curves[k[:3] + (a,)][k[3]] = val_curve(L['es']['own'][0], r['es']['own'][0], r['yv'])
            nval[k[3]] = len(r['yv'])
    alph = {}
    for (ds, sc, seed, a), cv in curves.items():
        for cl, v in alpha_s(cv, nval).items():
            alph[(ds, sc, seed, cl, a)] = v
    rows = []
    for k, ms in meth.items():
        ds, sc, seed, cl = k; L = e11.get(k)
        for a, r in ms.items():
            for s, (pv, pt) in r['es'].items():
                lb = bri(L['es'][s][1], r['yt']).mean() if L is not None else np.nan
                rows.append((ds, sc, seed, cl, s, a, bri(pt, r['yt']).mean(), (pt.argmax(1) == r['yt']).mean(), lb,
                             np.nan))
                if L is not None:
                    al = alph[(ds, sc, seed, cl, a)][2]
                    p = al * L['es'][s][1] + (1 - al) * pt
                    rows.append((ds, sc, seed, cl, s, a + '+local_s', bri(p, r['yt']).mean(),
                                 (p.argmax(1) == r['yt']).mean(), lb, al))
    mdf = pd.DataFrame(rows, columns=['dataset', 'scenario', 'seed', 'client', 'state', 'method', 'brier', 'acc',
                                      'local_brier', 'alpha'])
    mdf.to_csv(dst / 'per_client.csv', index=False)

    # summary: client-balanced means, NTR and Harm against Local on identical client/seed/state
    cm = mdf.groupby(['dataset', 'scenario', 'state', 'method', 'client'])[
        ['brier', 'acc', 'local_brier', 'alpha']].mean().reset_index()
    cm['worse'] = (cm.brier > cm.local_brier).astype(float)
    cm['harm'] = np.maximum(0, cm.brier - cm.local_brier)
    summ = cm.groupby(['dataset', 'scenario', 'state', 'method']).agg(
        n=('client', 'size'), brier=('brier', 'mean'), acc=('acc', 'mean'), NTR=('worse', 'mean'),
        Harm=('harm', 'mean'), alpha=('alpha', 'mean')).reset_index()
    summ['T_sel'] = summ.apply(lambda x: tname(sel[(x.dataset, x.scenario)]['raw_grid' if x.method.startswith(
        'raw_grid') else 'raw_sel']) if x.method.split('+')[0] in ('raw_sel', 'raw_grid', 'raw_ns_lk') else
        {'uniform': 'inf', 'top1': '0'}.get(x.method.split('+')[0], ''), axis=1)
    summ.to_csv(dst / 'summary.csv', index=False)

    # ------------------------------------------------------------------ contrasts
    FAM = [('A', 'raw_sel', 'uniform', False), ('A+', 'raw_sel+local_s', 'uniform+local_s', False),
           ('B', 'raw_grid', 'uniform', False), ('C', 'raw_sel', 'raw_ns_lk', True),
           ('C+', 'raw_sel+local_s', 'raw_ns_lk+local_s', True), ('D', 'top1', 'uniform', False)]
    out = []
    for fam, a, b, miss_only in FAM:
        for (ds, sc, s), g in cm.groupby(['dataset', 'scenario', 'state']):
            if miss_only and s == 'own':
                continue
            piv = g.pivot(index='client', columns='method', values='brier')
            if a not in piv or b not in piv:
                continue
            dl = (piv[a] - piv[b]).dropna()
            if len(dl) == 0:
                continue
            clusters = [str(c).split('|')[0] for c in dl.index] if ds == 'meld' else None
            if np.allclose(dl.to_numpy(), 0):
                r = dict(n=len(dl), n_clusters=len(set(clusters)) if clusters else len(dl), mean=0.0, lo=0.0, hi=0.0,
                         p=1.0)
            else:
                r = paired_test(dl.to_numpy(), clusters, B=args.B, seed=0)
            out.append(dict(family=fam, dataset=ds, scenario=sc, state=s, candidate=a, reference=b, **r))
    con = pd.DataFrame(out)
    con['p_holm'] = np.nan
    for fam, idx in con.groupby('family').groups.items():
        con.loc[idx, 'p_holm'] = holm(con.loc[idx, 'p'].to_numpy())
    con.to_csv(dst / 'contrasts.csv', index=False)

    # ------------------------------------------------------------------ weight diagnostics
    dg = []
    for o in jobs:
        d = o['diag']
        g = d.groupby(['state', 'mod', 'round'], observed=True).agg(
            K=('K', 'mean'), n_eff=('n_eff', 'mean'), H=('H', 'mean'), fallback=('fallback', 'mean'),
            n=('K', 'size')).reset_index()
        for c, v in o['job'].items():
            g[c] = v
        dg.append(g)
    dg = pd.concat(dg)
    keys = ['dataset', 'scenario', 'variant', 'T', 'state', 'mod', 'round']
    agg = dg.groupby(keys, observed=True).apply(lambda x: pd.Series(dict(
        K=np.average(x.K, weights=x.n), n_eff=np.average(x.n_eff, weights=x.n), H=np.average(x.H, weights=x.n),
        fallback=np.average(x.fallback, weights=x.n), rows=x.n.sum())), include_groups=False).reset_index()
    agg.drop(columns=['H']).to_csv(dst / 'effective_donors.csv', index=False)
    agg.drop(columns=['n_eff']).to_csv(dst / 'entropy.csv', index=False)
    checks['fallback_rate_max'] = float(agg.fallback.max())

    # ------------------------------------------------------------------ independent re-check of one contrast
    r0 = con[(con.family == 'A')].iloc[0]
    sub = mdf[(mdf.dataset == r0.dataset) & (mdf.scenario == r0.scenario) & (mdf.state == r0.state)]
    man_d = []
    for cl, g in sub.groupby('client'):
        a = g[g.method == r0.candidate].brier.mean(); b = g[g.method == r0.reference].brier.mean()
        man_d.append(a - b)
    checks['recheck_first_A_contrast'] = dict(table=float(r0['mean']), manual=float(np.mean(man_d)))
    # independent Brier of one record (explicit loop over samples and classes)
    k0 = next(iter(by)); r = next(iter(by[k0].values())); pt = r['es']['own'][1]; y = r['yt']
    loop = np.mean([sum((pt[i, c] - (c == y[i])) ** 2 for c in range(pt.shape[1])) for i in range(len(y))])
    checks['recheck_brier'] = dict(vectorised=float(bri(pt, y).mean()), loop=float(loop))
    (dst / 'checks.json').write_text(json.dumps(checks, indent=1, default=str))

    pd.set_option('display.width', 250); pd.set_option('display.max_rows', 400)
    print(json.dumps(checks, indent=1, default=str))
    print(tsel[tsel.chosen_finite | tsel.chosen_grid].to_string(index=False))
    print(con.round(4).to_string(index=False))


if __name__ == '__main__':
    main()
