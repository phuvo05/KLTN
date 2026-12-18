"""E15 analysis (preregistration_e15.json): adaptive temperature.

Inputs: results_e15/{a,b,c,d}/jobs (one trajectory per policy), results_e13/base (v2 Local, FedMSplit, Yin) and
results_e14a/full (E14 'always' = E13 Raw, bridge check). The baseline 'base' of a scenario is fixed_T<T0>.
Every outcome is the test Brier at the validation-early-stopped checkpoint, before and after mixing with v2 Local by
sample_shrink (E11/E13/E14).

Selection (no test data): clients are split into two folds of speaker / actor clusters, balanced on client count
(greedy, largest cluster first, tie by crc32). For a target fold the configuration of a family is the one with the
lowest client-balanced, seed-averaged own-state validation Brier after mixing over the OTHER fold; ties (1e-12) go to
the baseline, then to the configuration listed first. Families:
  T_scn   fixed grid, chosen per scenario            T_glob  one fixed T for all 5 scenarios (mean over scenarios)
  unc     base + unc_g*                              ent     base + ent_h*
  mod     base + mod_<m>_x<f> of the dataset         ctx     base + ctx_x*
  T_client  per client from the fixed grid on the client's OWN validation (exploratory: not independent)
Outputs (results_e15/): outcome.csv, selection.csv, contrasts.csv, adaptive_temperature.csv, decision.csv,
checks.json.
Usage: python -m experiments.analyze_e15
"""
import argparse
import json
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from core.mixing import bri
from core.results import index, invalid_probabilities, load_jobs
from core.stats import holm, paired_test
from core.weights import T_GRID, t_str
from experiments.analyze_e14 import cluster, outcome_frame, summarize
from experiments.e12e_factorial import read_tsel
from experiments.e15 import SPECS, base_method

FIXED = [f'fixed_T{t_str(t)}' for t in T_GRID]
FAMS = ['T_scn', 'T_glob', 'unc', 'ent', 'mod', 'ctx']
EXPLORATORY = ['T_client']
TOL = 1e-12


def family_members(fam, ds, base):
    if fam in ('T_scn', 'T_glob', 'T_client'):
        return [base] + [m for m in FIXED if m != base]
    pre = {'unc': 'unc_g', 'ent': 'ent_h', 'mod': 'mod_', 'ctx': 'ctx_x'}[fam]
    return [base] + [m for m, s in SPECS.items() if m.startswith(pre) and ds in s.get('datasets', (ds,))]


def make_folds(clients_by_ds):
    """{(ds, client): fold}: clusters greedily to the fold with fewer clients, largest cluster first."""
    out = {}
    for ds, cls in clients_by_ds.items():
        size = defaultdict(int)
        for c in cls:
            size[cluster(ds, c)] += 1
        order = sorted(size, key=lambda k: (-size[k], zlib.crc32(k.encode())))
        tot, fk = [0, 0], {}
        for k in order:
            f = 0 if tot[0] <= tot[1] else 1
            fk[k] = f; tot[f] += size[k]
        for c in cls:
            out[(ds, c)] = fk[cluster(ds, c)]
    return out


def pick(scores, members, base):
    best = min(scores[m] for m in members if m in scores)
    cand = [m for m in members if m in scores and scores[m] <= best + TOL]
    return base if base in cand else cand[0]


def select(cm, temps, folds):
    """selection.csv rows and the composite rows sel_<fam> (method renamed) for every target fold."""
    own = cm[cm.state == 'own']
    val = own.groupby(['dataset', 'scenario', 'client', 'method']).val_mix.mean().reset_index()
    val['fold'] = [folds[(d, c)] for d, c in zip(val.dataset, val.client)]
    rows, comp = [], []
    glob_scores = {}
    for f in (0, 1):                                          # T_glob: one T for every scenario
        oth = val[val.fold != f]
        per = oth.groupby(['dataset', 'scenario', 'method']).val_mix.mean().unstack('method')
        glob_scores[f] = per[FIXED].mean().to_dict()
    for (ds, sc), g in val.groupby(['dataset', 'scenario']):
        base = base_method(temps[(ds, sc)])
        for fam in FAMS:
            mem = family_members(fam, ds, base)
            for f in (0, 1):
                oth = g[g.fold != f]
                sc_ = oth.groupby('method').val_mix.mean().to_dict()
                if fam == 'T_glob':
                    gm = min(glob_scores[f].values())
                    ch = next(m for m in FIXED if glob_scores[f][m] <= gm + TOL)
                else:
                    ch = pick(sc_, mem, base)
                rows.append(dict(dataset=ds, scenario=sc, family=fam, target_fold=f, chosen=ch, base=base,
                                 n_select_clients=int(oth.client.nunique()),
                                 dev_chosen=sc_.get(ch), dev_base=sc_.get(base),
                                 dev_gain=(sc_.get(ch) - sc_.get(base)) if ch in sc_ else np.nan,
                                 grid=json.dumps({m: round(float(sc_[m]), 6) for m in mem if m in sc_})))
                tgt = cm[(cm.dataset == ds) & (cm.scenario == sc) & (cm.method == ch)]
                tgt = tgt[[folds[(ds, c)] == f for c in tgt.client]]
                comp.append(tgt.assign(method='sel_' + fam))
        # exploratory: per client on its own validation
        own_g = g[g.method.isin(FIXED)]
        for cl, gc in own_g.groupby('client'):
            s_ = gc.set_index('method').val_mix.to_dict()
            ch = pick(s_, family_members('T_client', ds, base), base)
            tgt = cm[(cm.dataset == ds) & (cm.scenario == sc) & (cm.client == cl) & (cm.method == ch)]
            comp.append(tgt.assign(method='sel_T_client'))
            rows.append(dict(dataset=ds, scenario=sc, family='T_client', target_fold=-1, chosen=ch, base=base,
                             n_select_clients=1, dev_chosen=s_.get(ch), dev_base=s_.get(base),
                             dev_gain=s_.get(ch) - s_.get(base), grid=''))
    return pd.DataFrame(rows), pd.concat([cm] + comp, ignore_index=True)


def contrasts(cm, B):
    res = []
    for stage, col, suf in (('mixed', 'brier_mix', ''), ('unmixed', 'brier_un', '_U')):
        piv = cm.pivot_table(index=['dataset', 'scenario', 'state', 'client'], columns='method', values=col)
        for (ds, sc, s), g in piv.groupby(level=[0, 1, 2]):
            fam0 = 'E15' if s == 'own' else 'E15_miss'
            pairs = [(f'sel_{f}', 'base', fam0) for f in FAMS] + [('sel_T_client', 'base', 'E15_expl')] + \
                    [(f'sel_{f}', r, 'REF') for f in FAMS for r in ('local', 'fedmsplit')] + \
                    [('base', r, 'REF') for r in ('local', 'fedmsplit')]
            for a, b, fam in pairs:
                if fam == 'REF' and s != 'own':
                    continue
                if a not in g or b not in g:
                    continue
                dl = (g[a] - g[b]).dropna()
                cls = [cluster(ds, c) for c in dl.index.get_level_values('client')]
                r = (paired_test(dl.to_numpy(), cls if ds == 'meld' else None, B=B) if not np.allclose(dl, 0)
                     else dict(n=len(dl), n_clusters=len(set(cls)), mean=0., lo=0., hi=0., p=1., p_method='zero'))
                res.append(dict(family=fam + suf, stage=stage, dataset=ds, scenario=sc, state=s, candidate=a,
                                reference=b, **r))
    con = pd.DataFrame(res)
    con['p_holm'] = np.nan
    for f, idx in con.groupby('family').groups.items():
        con.loc[idx, 'p_holm'] = holm(con.loc[idx, 'p'].to_numpy())
    return con


def decision(sel, con):
    rows = []
    own = con[(con.family == 'E15') & (con.stage == 'mixed')]
    for fam in FAMS + EXPLORATORY:
        s = sel[sel.family == fam].groupby(['dataset', 'scenario']).dev_gain.mean()
        c = own[own.candidate == f'sel_{fam}'].set_index(['dataset', 'scenario'])['mean'] if fam in FAMS else \
            con[(con.family == 'E15_expl') & (con.stage == 'mixed') & (con.state == 'own')].set_index(
                ['dataset', 'scenario'])['mean']
        dev_wins = int((s < -TOL).sum()); test_wins = int((c <= -.002).sum()); worse = int((c > .002).sum())
        rows.append(dict(family=fam, eligible=fam in FAMS, dev_better_scenarios=dev_wins,
                         test_better_002=test_wins, test_worse_002=worse, test_mean_delta=float(c.mean()),
                         keep=bool(fam in FAMS and dev_wins >= 3 and test_wins >= 3 and worse == 0)))
    return pd.DataFrame(rows)


def adaptive_table(jobs):
    fr = []
    for o in jobs:
        d = o['diag'].copy()
        d['bin'] = pd.cut(d['round'], [0, 1, 10, 25, 50], labels=['1', '2-10', '11-25', '26-50']).astype(str)
        for k in ('dataset', 'scenario', 'method', 'seed'):
            d[k] = o['job'][k]
        fr.append(d)
    d = pd.concat(fr)
    w = d.n
    num = [c for c in d.columns if c in ('T_med', 'T_q10', 'T_q90', 'K', 'n_eff', 'H') or c.startswith('fb_')]
    g = d.assign(**{c: d[c] * w for c in num}).groupby(['dataset', 'scenario', 'method', 'missing', 'mod', 'bin'])
    t = g[num + ['n']].sum()
    for c in num:
        t[c] = t[c] / t['n']
    return t.reset_index()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', default='results_e15'); ap.add_argument('--base', default='results_e13/base')
    ap.add_argument('--bridge', default='results_e14a/full'); ap.add_argument('--tsel', default='results_e12d/full/tsel.csv')
    ap.add_argument('--out', default='results_e15'); ap.add_argument('--B', type=int, default=10000)
    args = ap.parse_args(argv)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    temps = read_tsel(args.tsel)
    checks, recs, jobs = {}, [], []
    for st in 'abcd':
        man, js, missing = load_jobs(Path(args.runs) / st)
        checks[st] = dict(jobs_expected=len(man['jobs_expected']), jobs_found=len(js), missing=missing)
        jobs += js
        recs += [r for o in js for r in o['recs']]
    _, bj, _ = load_jobs(args.base)
    base_recs = [r for o in bj for r in o['recs'] if r['method'] in ('local', 'fedmsplit', 'yin')]
    _, aj, _ = load_jobs(args.bridge)
    e14 = [dict(r, method='e14_always') for o in aj if o['job']['method'] == 'always' for r in o['recs']]
    for r in recs:                                      # alias of the scenario baseline
        if r['method'] == base_method(temps[(r['dataset'], r['scenario'])]):
            recs.append(dict(r, method='base'))
    by = index(base_recs + e14 + recs)
    checks['invalid_probability_arrays'] = invalid_probabilities(recs)
    checks['split_overlap_samples'] = sum(len(set(map(int, ix['fit'])) & set(map(int, ix['val'])))
                                          + len(set(map(int, ix['fit'])) & set(map(int, ix['test'])))
                                          + len(set(map(int, ix['val'])) & set(map(int, ix['test'])))
                                          for o in jobs for ix in o['split'].values())
    checks['yv_yt_mismatch_vs_local'] = sum(
        1 for ms in by.values() for r in ms.values() if 'local' in ms and not (
            np.array_equal(ms['local']['yv'], r['yv']) and np.array_equal(ms['local']['yt'], r['yt'])))
    diff = [max(float(np.abs(ms['base']['es'][s][j] - ms['e14_always']['es'][s][j]).max())
                for s in ms['base']['es'] for j in (0, 1)) for ms in by.values() if 'base' in ms and 'e14_always' in ms]
    checks['base_vs_e14_always'] = dict(n=len(diff), max_abs_diff=max(diff) if diff else None)
    cm = outcome_frame(by)
    cm = cm[cm.method != 'e14_always'].assign(g_open=1.0)
    folds = make_folds({ds: sorted(cm[cm.dataset == ds].client.unique()) for ds in cm.dataset.unique()})
    checks['fold_sizes'] = {ds: [sum(1 for (d, c), f in folds.items() if d == ds and f == k) for k in (0, 1)]
                            for ds in ('crema', 'meld')}
    sel, cm2 = select(cm, temps, folds)
    sel.to_csv(out / 'selection.csv', index=False)
    methods = sorted(cm2.method.unique())
    outc = summarize(cm2, methods)
    outc.to_csv(out / 'outcome.csv', index=False)
    con = contrasts(cm2, args.B)
    con.to_csv(out / 'contrasts.csv', index=False)
    dec = decision(sel, con)
    dec.to_csv(out / 'decision.csv', index=False)
    adaptive_table(jobs).to_csv(out / 'adaptive_temperature.csv', index=False)
    # independent manual checks
    r = next(r for o in jobs for r in o['recs'])
    checks['manual_brier_check'] = bool(np.isclose(
        ((r['es']['own'][1] - np.eye(r['es']['own'][1].shape[1])[r['yt']]) ** 2).sum(1).mean(),
        bri(r['es']['own'][1], r['yt']).mean()))
    row = con[(con.family == 'E15') & (con.stage == 'mixed')].iloc[0]
    g = cm2[(cm2.dataset == row.dataset) & (cm2.scenario == row.scenario) & (cm2.state == 'own')]
    p = g.pivot_table(index='client', columns='method', values='brier_mix')
    checks['manual_contrast_check'] = bool(np.isclose((p[row.candidate] - p[row.reference]).dropna().mean(),
                                                      row['mean']))
    (out / 'checks.json').write_text(json.dumps(checks, indent=1, default=str))
    print(json.dumps(checks, indent=1, default=str)[:3000])
    pd.set_option('display.width', 250)
    print(dec.to_string())


if __name__ == '__main__':
    main()
