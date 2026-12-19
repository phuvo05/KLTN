"""E16 analysis (preregistration_e16.json): label scarcity.

Inputs: results_e16/a (budgets 5, 10, 20, 40), results_e16/b (mixed tiers), and for budget 'full' the existing
protocol-v2 runs: results_e13/base (local, fedmsplit, yin), results_e15/a (fixed_T<T0> -> base) and results_e15/c
(ent_h0.25, ent_h0.5). Outcomes are test Brier at the validation-early-stopped checkpoint before and after mixing
with the Local run OF THE SAME BUDGET by sample_shrink (analyze_e14.outcome_frame, unchanged).

Locked method 'sel_ent' (E15): for every (scenario, budget) and target fold, h in {base, ent_h0.25, ent_h0.5} with
the lowest seed-averaged own-state mixed validation Brier over the other fold's clients (folds of analyze_e15;
ties -> base). Validation labels are those of the budget.

Outputs (results_e16/): outcome.csv, scarcity_curve.csv, selection.csv, contrasts.csv, hypothesis.csv,
labels.csv, checks.json.
Usage: python -m experiments.analyze_e16
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from core.mixing import bri
from core.results import index, invalid_probabilities, load_jobs
from core.stats import holm, paired_test
from experiments.analyze_e14 import cluster, outcome_frame, summarize, worst10
from experiments.analyze_e15 import make_folds, pick
from experiments.e12e_factorial import read_tsel
from experiments.e15 import base_method

BUDGETS = ['5', '10', '20', '40', 'full']
ENT = ['base', 'ent_h0.25', 'ent_h0.5']
REFS = ['base', 'fedmsplit', 'yin']
TIERS = ['low', 'mid', 'full']


def collect(args, temps):
    """records (scenario re-keyed '<sc>@<budget>'), jobs per source, tier map, label counts."""
    recs, checks, tiers, lab, splits = [], {}, {}, [], defaultdict(dict)

    def add(js, budget_of, method_of):
        for o in js:
            j = o['job']; b = budget_of(o)
            m = method_of(o)
            if m is None:
                continue
            for r in o['recs']:
                recs.append(dict(r, scenario=f"{j['scenario']}@{b}", method=m, budget=b))
            for cid, ix in o['split'].items():
                lab.append(dict(dataset=j['dataset'], scenario=j['scenario'], budget=b, seed=j['seed'], method=m,
                                client=cid, n_fit=len(ix['fit']), n_val=len(ix['val']), n_test=len(ix['test'])))
                if m == 'local':
                    splits[(j['dataset'], j['scenario'], j['seed'], cid)][b] = ix
            if o.get('tiers'):
                for cid, t in o['tiers'].items():
                    tiers[(j['dataset'], j['scenario'], j['seed'], cid)] = t
    for st in ('a', 'b'):
        man, js, miss = load_jobs(Path(args.runs) / st)
        checks[f'stage_{st}'] = dict(jobs_expected=len(man['jobs_expected']), jobs_found=len(js), missing=miss)
        add(js, lambda o: o['job']['budget'], lambda o: o['job']['method'])
        checks.setdefault('invalid_probability_arrays', 0)
        checks['invalid_probability_arrays'] += invalid_probabilities([r for o in js for r in o['recs']])
        if st == 'a':
            cap = [len(ix['fit']) + len(ix['val']) <= int(o['job']['budget']) for o in js for ix in o['split'].values()]
        else:
            cap = [(o['tiers'][cid]['budget'] == 'full') or (len(ix['fit']) + len(ix['val']) <= int(o['tiers'][cid]['budget']))
                   for o in js for cid, ix in o['split'].items()]
        checks[f'stage_{st}_label_cap_ok'] = bool(all(cap)); checks[f'stage_{st}_label_cap_n'] = len(cap)
    _, bj, _ = load_jobs(args.base)
    bj = [o for o in bj if o['job']['method'] in ('local', 'fedmsplit', 'yin')]
    add(bj, lambda o: 'full', lambda o: o['job']['method'])
    _, aj, _ = load_jobs(Path(args.e15) / 'a')
    aj = [o for o in aj if o['job']['method'] == base_method(temps[(o['job']['dataset'], o['job']['scenario'])])]
    add(aj, lambda o: 'full', lambda o: 'base')
    _, cj, _ = load_jobs(Path(args.e15) / 'c')
    cj = [o for o in cj if o['job']['method'] in ('ent_h0.25', 'ent_h0.5')]
    add(cj, lambda o: 'full', lambda o: o['job']['method'])
    checks['full_sources'] = dict(e13_base=len(bj), e15_base=len(aj), e15_ent=len(cj))
    checks['invalid_probability_arrays'] += invalid_probabilities([r for o in bj + aj + cj for r in o['recs']])
    # nesting of labelled sets and identical test sets across budgets (local runs)
    nest = test_same = True; n_chain = 0
    for key, bs in splits.items():
        chain = [b for b in BUDGETS if b in bs]
        for b1, b2 in zip(chain, chain[1:]):
            for part in ('fit', 'val'):
                nest &= set(map(int, bs[b1][part])) <= set(map(int, bs[b2][part]))
            test_same &= np.array_equal(bs[b1]['test'], bs[b2]['test'])
        n_chain += len(chain) == len(BUDGETS)
    checks['labelled_sets_nested_across_budgets'] = bool(nest)
    checks['test_identical_across_budgets'] = bool(test_same)
    checks['clients_with_full_budget_chain'] = n_chain
    checks['split_overlap_samples'] = sum(
        len(set(map(int, ix['fit'])) & set(map(int, ix['val']))) + len(set(map(int, ix['fit'])) & set(map(int, ix['test'])))
        + len(set(map(int, ix['val'])) & set(map(int, ix['test'])))
        for bs in splits.values() for ix in bs.values())
    return recs, checks, tiers, pd.DataFrame(lab)


def select_ent(cm, folds):
    own = cm[(cm.state == 'own') & cm.method.isin(ENT)]
    val = own.groupby(['dataset', 'scenario', 'client', 'method']).val_mix.mean().reset_index()
    val['fold'] = [folds[(d, c)] for d, c in zip(val.dataset, val.client)]
    rows, comp = [], []
    for (ds, sc), g in val.groupby(['dataset', 'scenario']):
        for f in (0, 1):
            oth = g[g.fold != f]
            s_ = oth.groupby('method').val_mix.mean().to_dict()
            ch = pick(s_, ENT, 'base')
            rows.append(dict(dataset=ds, scenario=sc, target_fold=f, chosen=ch, n_select_clients=int(oth.client.nunique()),
                             dev_chosen=s_.get(ch), dev_base=s_.get('base'),
                             grid=json.dumps({m: round(float(s_[m]), 6) for m in ENT if m in s_})))
            tgt = cm[(cm.dataset == ds) & (cm.scenario == sc) & (cm.method == ch)]
            tgt = tgt[[folds[(ds, c)] == f for c in tgt.client]]
            comp.append(tgt.assign(method='sel_ent'))
    return pd.DataFrame(rows), pd.concat([cm] + comp, ignore_index=True)


def test_delta(dl, ds, B):
    dl = dl.dropna()
    cls = [cluster(ds, c) for c in dl.index.get_level_values('client')]
    if np.allclose(dl, 0):
        return dict(n=len(dl), n_clusters=len(set(cls)), mean=0., lo=0., hi=0., p=1., p_method='zero')
    return paired_test(dl.to_numpy(), cls if ds == 'meld' else None, B=B)


def contrasts(cm, B):
    res = []
    for stage, col, suf in (('mixed', 'brier_mix', ''), ('unmixed', 'brier_un', '_U')):
        piv = cm.pivot_table(index=['dataset', 'sc', 'budget', 'tier', 'state', 'client'], columns='method', values=col)
        for (ds, sc, b, tier, s), g in piv.groupby(level=[0, 1, 2, 3, 4]):
            g = g.droplevel([0, 1, 2, 3, 4])
            if b == 'tiers':
                fams = [('sel_ent', 'local', 'E16b' if s == 'own' else 'E16b_miss')] + \
                       ([(r, 'local', 'E16b_ref') for r in REFS] + [('sel_ent', 'base', 'E16b_ent')] if s == 'own' else [])
            else:
                fams = [('sel_ent', 'local', 'E16' if s == 'own' else 'E16_miss')] + \
                       ([(r, 'local', 'REF') for r in REFS] + [('sel_ent', 'base', 'E16_ent')] if s == 'own' else [])
            for a, r, fam in fams:
                if a in g and r in g:
                    res.append(dict(family=fam + suf, stage=stage, dataset=ds, scenario=sc, budget=b, tier=tier,
                                    state=s, candidate=a, reference=r, **test_delta(g[a] - g[r], ds, B)))
        # gain at a low budget minus gain at full, same clients (common cohort)
        own = cm[(cm.state == 'own') & (cm.budget != 'tiers')]
        gp = own.pivot_table(index=['dataset', 'sc', 'client'], columns=['method', 'budget'], values=col)
        for (ds, sc), g in gp.groupby(level=[0, 1]):
            g = g.droplevel([0, 1])
            for b in ('5', '10'):
                try:
                    d = (g[('sel_ent', b)] - g[('local', b)]) - (g[('sel_ent', 'full')] - g[('local', 'full')])
                except KeyError:
                    continue
                res.append(dict(family='E16_diff' + suf, stage=stage, dataset=ds, scenario=sc, budget=f'{b}-full',
                                tier='', state='own', candidate=f'gain@{b}', reference='gain@full', **test_delta(d, ds, B)))
    con = pd.DataFrame(res)
    con['p_holm'] = np.nan
    for f, idx in con.groupby('family').groups.items():
        con.loc[idx, 'p_holm'] = holm(con.loc[idx, 'p'].to_numpy())
    return con


def curve(cm, lab):
    rows = []
    own = cm[(cm.state == 'own') & (cm.budget != 'tiers')]
    for stage, col in (('mixed', 'brier_mix'), ('unmixed', 'brier_un')):
        per = own.groupby(['dataset', 'sc', 'budget', 'method', 'client']).agg(
            b=(col, 'mean'), L=('local_brier', 'mean')).reset_index()
        for (ds, sc, b, m), g in per.groupby(['dataset', 'sc', 'budget', 'method']):
            g = g.set_index('client')
            ci = paired_test(g.b.to_numpy(), [cluster(ds, c) for c in g.index] if ds == 'meld' else None, B=2000)
            d = g.b - g.L
            gl = paired_test(d.to_numpy(), [cluster(ds, c) for c in g.index] if ds == 'meld' else None, B=2000) \
                if not np.allclose(d, 0) else dict(mean=0., lo=0., hi=0.)
            rows.append(dict(dataset=ds, scenario=sc, budget=b, method=m, stage=stage, n_clients=len(g),
                             brier=g.b.mean(), lo=ci['lo'], hi=ci['hi'], worst10=worst10(g.b),
                             NTR=float((d > 1e-12).mean()), Harm=float(np.maximum(0, d).mean()),
                             gain_vs_local=gl['mean'], gain_lo=gl['lo'], gain_hi=gl['hi']))
    cur = pd.DataFrame(rows)
    ev = lab[lab.n_test > 0].groupby(['dataset', 'scenario', 'budget']).agg(
        n_fit_mean=('n_fit', 'mean'), n_val_mean=('n_val', 'mean'),
        n_label_min=('n_fit', lambda x: int((x + lab.loc[x.index, 'n_val']).min())),
        n_label_max=('n_fit', lambda x: int((x + lab.loc[x.index, 'n_val']).max()))).reset_index()
    ev['budget'] = ev.budget.astype(str)
    cur['order'] = cur.budget.map({b: k for k, b in enumerate(BUDGETS)})
    return cur.merge(ev, on=['dataset', 'scenario', 'budget'], how='left').sort_values(
        ['dataset', 'scenario', 'stage', 'method', 'order']).drop(columns='order')


def hypothesis(con):
    rows = []
    e = con[(con.family == 'E16') & (con.stage == 'mixed')]
    dd = con[(con.family == 'E16_diff') & (con.stage == 'mixed')]
    en = con[(con.family == 'E16_ent') & (con.stage == 'mixed')]
    for (ds, sc), g in e.groupby(['dataset', 'scenario']):
        gain = g.set_index('budget')['mean']
        d5 = dd[(dd.dataset == ds) & (dd.scenario == sc) & (dd.budget == '5-full')]
        d10 = dd[(dd.dataset == ds) & (dd.scenario == sc) & (dd.budget == '10-full')]
        ent = en[(en.dataset == ds) & (en.scenario == sc)].set_index('budget')['mean']
        row = dict(dataset=ds, scenario=sc, **{f'gain_{b}': gain.get(b, np.nan) for b in BUDGETS},
                   diff_5_full=float(d5['mean'].iloc[0]), p_holm_5=float(d5.p_holm.iloc[0]),
                   diff_10_full=float(d10['mean'].iloc[0]), p_holm_10=float(d10.p_holm.iloc[0]),
                   **{f'ent_vs_base_{b}': ent.get(b, np.nan) for b in BUDGETS})
        row['scarcity_raises_gain'] = bool(row['diff_5_full'] <= -.01 and row['diff_10_full'] <= -.01)
        row['scarcity_lowers_gain'] = bool(row['diff_5_full'] >= .01 and row['diff_10_full'] >= .01)
        row['lock_worse_budgets'] = int(sum(ent.get(b, 0) > .002 for b in BUDGETS[:-1]))
        rows.append(row)
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', default='results_e16'); ap.add_argument('--base', default='results_e13/base')
    ap.add_argument('--e15', default='results_e15'); ap.add_argument('--tsel', default='results_e12d/full/tsel.csv')
    ap.add_argument('--out', default='results_e16'); ap.add_argument('--B', type=int, default=10000)
    args = ap.parse_args(argv)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    temps = read_tsel(args.tsel)
    recs, checks, tiers, lab = collect(args, temps)
    lab.to_csv(out / 'labels.csv', index=False)
    by = index(recs)
    checks['yv_yt_mismatch_vs_local'] = sum(
        1 for ms in by.values() for r in ms.values() if 'local' in ms and not (
            np.array_equal(ms['local']['yv'], r['yv']) and np.array_equal(ms['local']['yt'], r['yt'])))
    cm = outcome_frame(by).assign(g_open=1.0)
    cm['sc'] = cm.scenario.str.split('@').str[0]; cm['budget'] = cm.scenario.str.split('@').str[1]
    cm['tier'] = [tiers[(d, s, int(e), c)]['tier'] if b == 'tiers' else b
                  for d, s, e, c, b in zip(cm.dataset, cm.sc, cm.seed, cm.client, cm.budget)]
    folds = make_folds({ds: sorted(cm[cm.dataset == ds].client.unique()) for ds in cm.dataset.unique()})
    checks['fold_sizes'] = {ds: [sum(1 for (d, c), f in folds.items() if d == ds and f == k) for k in (0, 1)]
                            for ds in ('crema', 'meld')}
    sel, cm2 = select_ent(cm, folds)
    sel.to_csv(out / 'selection.csv', index=False)
    outc = summarize(cm2.assign(scenario=cm2.scenario + '|' + cm2.tier), sorted(cm2.method.unique()))
    outc.to_csv(out / 'outcome.csv', index=False)
    curve(cm2, lab).to_csv(out / 'scarcity_curve.csv', index=False)
    con = contrasts(cm2, args.B)
    con.to_csv(out / 'contrasts.csv', index=False)
    hyp = hypothesis(con)
    hyp.to_csv(out / 'hypothesis.csv', index=False)
    r = next(r for r in recs if r['budget'] == '5')
    checks['manual_brier_check'] = bool(np.isclose(
        ((r['es']['own'][1] - np.eye(r['es']['own'][1].shape[1])[r['yt']]) ** 2).sum(1).mean(),
        bri(r['es']['own'][1], r['yt']).mean()))
    row = con[(con.family == 'E16') & (con.stage == 'mixed')].iloc[0]
    g = cm2[(cm2.dataset == row.dataset) & (cm2.sc == row.scenario) & (cm2.budget == row.budget) & (cm2.state == 'own')]
    p = g.pivot_table(index='client', columns='method', values='brier_mix')
    checks['manual_contrast_check'] = bool(np.isclose((p[row.candidate] - p[row.reference]).dropna().mean(), row['mean']))
    (out / 'checks.json').write_text(json.dumps(checks, indent=1, default=str))
    print(json.dumps(checks, indent=1, default=str)[:3000])
    pd.set_option('display.width', 250)
    print(hyp.round(4).to_string())


if __name__ == '__main__':
    main()
