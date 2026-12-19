"""E17 analysis (preregistration_e17.json): controlled label heterogeneity.

Inputs: results_e17/a (CREMA S1/S2, K = 6..2 classes per actor) and results_e17/b (CREMA S1/S2, MELD F/I,
Dirichlet delta 10..0.1). Outcomes are test Brier at the validation-early-stopped checkpoint before and after mixing
with the Local run OF THE SAME LEVEL by sample_shrink (analyze_e14.outcome_frame, unchanged). Scenario keys are
re-keyed '<sc>@<level>'.

sel_ent (E15 lock): per (scenario, level) and target fold, h in {base, ent_h0.25, ent_h0.5} by the other fold's
seed-averaged own mixed validation Brier (analyze_e16.select_ent, unchanged).

Sign convention of E17: gains are reference minus candidate, POSITIVE = candidate better:
  fed_gain = local - sel_ent (own), ctx_gain = raw_ns - base (missing-modality states), ref gains local - X.
  ent check: sel_ent - base (positive = worse, lock failure if > +0.002); yin_gap = sel_ent - yin (positive = Yin
  better).

Outputs (results_e17/): outcome.csv, curve.csv, heterogeneity.csv, selection.csv, contrasts.csv, hypothesis.csv,
correlation.csv, labels.csv, checks.json.
Usage: python -m experiments.analyze_e17
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from core.mixing import bri
from core.results import index, invalid_probabilities, load_jobs
from core.stats import holm, paired_test
from experiments.analyze_e14 import cluster, outcome_frame, summarize, worst10
from experiments.analyze_e15 import make_folds
from experiments.analyze_e16 import select_ent, test_delta

LEVELS = {'a': ['K6', 'K5', 'K4', 'K3', 'K2'], 'b': ['d10', 'd1', 'd0.5', 'd0.3', 'd0.1']}
PAIRS = {'a': ('K2', 'K6'), 'b': ('d0.1', 'd10')}          # (most heterogeneous, least)
REFS = ['base', 'raw_ns', 'fedmsplit', 'yin']
STAGE_OF = {lv: st for st, ls in LEVELS.items() for lv in ls}


def collect(args):
    recs, checks, lab, splits = [], {}, [], defaultdict(dict)
    for st in ('a', 'b'):
        man, js, miss = load_jobs(Path(args.runs) / st)
        checks[f'stage_{st}'] = dict(jobs_expected=len(man['jobs_expected']), jobs_found=len(js), missing=miss)
        checks.setdefault('invalid_probability_arrays', 0)
        checks['invalid_probability_arrays'] += invalid_probabilities([r for o in js for r in o['recs']])
        for o in js:
            j = o['job']; lv = j['level']
            for r in o['recs']:
                recs.append(dict(r, scenario=f"{j['scenario']}@{lv}", method=j['method']))
            if j['method'] != 'local':
                continue
            for cid, ix in o['split'].items():
                L = o['labels'][cid]
                lab.append(dict(dataset=j['dataset'], scenario=j['scenario'], stage=st, level=lv, seed=j['seed'],
                                client=cid, n_fit=L['n_fit'], n_val=L['n_val'], n_test=L['n_test'], H=L['H'],
                                JSD=L['JSD'], coverage=L['coverage'], n_classes=int(sum(x > 0 for x in L['counts'])),
                                counts=json.dumps(L['counts']),
                                p_dir=json.dumps(L['p_dir']) if L['p_dir'] is not None else ''))
                splits[(j['dataset'], j['scenario'], st, j['seed'], cid)][lv] = ix
    lab = pd.DataFrame(lab)
    # label constraints
    a = lab[lab.stage == 'a']
    checks['stage_a_same_n_across_K'] = bool((a.groupby(['scenario', 'seed', 'client'])[['n_fit', 'n_val']].nunique()
                                              == 1).all().all())
    checks['stage_a_classes_le_K'] = bool((a.n_classes <= a.level.str[1:].astype(int)).all())
    checks['stage_a_K2_exactly_2_classes_eval_clients'] = bool((a[(a.level == 'K2') & (a.n_test > 0)].n_classes == 2).all())
    b = lab[lab.stage == 'b']
    bud = np.where(b.dataset == 'crema', 20, 40)
    checks['stage_b_label_le_budget'] = bool(((b.n_fit + b.n_val) <= bud).all())
    test_same = True; ov = 0
    for key, lv in splits.items():
        ixs = list(lv.values())
        for x in ixs[1:]:
            test_same &= np.array_equal(x['test'], ixs[0]['test'])
        for ix in ixs:
            f, v, t = (set(map(int, ix[k])) for k in ('fit', 'val', 'test'))
            ov += len(f & v) + len(f & t) + len(v & t)
    checks['test_identical_across_levels'] = bool(test_same)
    checks['split_overlap_samples'] = ov
    return recs, checks, lab


def contrasts(cm, B):
    res = []
    for stage, col, suf in (('mixed', 'brier_mix', ''), ('unmixed', 'brier_un', '_U')):
        piv = cm.pivot_table(index=['dataset', 'sc', 'level', 'state', 'client'], columns='method', values=col)
        for (ds, sc, lv, s), g in piv.groupby(level=[0, 1, 2, 3]):
            g = g.droplevel([0, 1, 2, 3]); st = STAGE_OF[lv]
            if s == 'own':
                fams = [('local', 'sel_ent', f'E17{st}_fed'), ('sel_ent', 'base', 'E17_ent'), ('sel_ent', 'yin', 'E17_yin')]
                fams += [('local', r, 'REF') for r in REFS]
            else:
                fams = [('raw_ns', 'base', f'E17{st}_ctx'), ('local', 'sel_ent', f'E17{st}_fed_miss')]
            for a, r, fam in fams:
                if a in g and r in g:
                    res.append(dict(family=fam + suf, stage=stage, dataset=ds, scenario=sc, level=lv, state=s,
                                    contrast=f'{a} - {r}', **test_delta(g[a] - g[r], ds, B)))
        # most minus least heterogeneous, same clients
        gp = cm.pivot_table(index=['dataset', 'sc', 'state', 'client'], columns=['method', 'level'], values=col)
        for (ds, sc, s), g in gp.groupby(level=[0, 1, 2]):
            g = g.droplevel([0, 1, 2])
            for st, (hi, lo) in PAIRS.items():
                if s == 'own':
                    a_, r_, fam = 'local', 'sel_ent', 'E17_fed_diff'
                else:
                    a_, r_, fam = 'raw_ns', 'base', 'E17_ctx_diff'
                try:
                    d = (g[(a_, hi)] - g[(r_, hi)]) - (g[(a_, lo)] - g[(r_, lo)])
                except KeyError:
                    continue
                if d.dropna().empty:
                    continue
                res.append(dict(family=fam + suf, stage=stage, dataset=ds, scenario=sc, level=f'{hi}-{lo}', state=s,
                                contrast=f'({a_} - {r_})@{hi} - @{lo}', **test_delta(d, ds, B)))
    con = pd.DataFrame(res)
    con['p_holm'] = np.nan
    for f, idx in con.groupby('family').groups.items():
        con.loc[idx, 'p_holm'] = holm(con.loc[idx, 'p'].to_numpy())
    return con


def curve(cm):
    rows = []
    for stage, col in (('mixed', 'brier_mix'), ('unmixed', 'brier_un')):
        per = cm.groupby(['dataset', 'sc', 'level', 'state', 'method', 'client']).agg(
            b=(col, 'mean'), L=('local_brier', 'mean')).reset_index()
        for (ds, sc, lv, s, m), g in per.groupby(['dataset', 'sc', 'level', 'state', 'method']):
            g = g.set_index('client'); cl = [cluster(ds, c) for c in g.index] if ds == 'meld' else None
            ci = paired_test(g.b.to_numpy(), cl, B=2000)
            d = g.b - g.L
            rows.append(dict(dataset=ds, scenario=sc, level=lv, state=s, method=m, stage=stage, n_clients=len(g),
                             brier=g.b.mean(), lo=ci['lo'], hi=ci['hi'], worst10=worst10(g.b),
                             NTR=float((d > 1e-12).mean()), Harm=float(np.maximum(0, d).mean())))
    cur = pd.DataFrame(rows)
    cur['order'] = cur.level.map({lv: k for ls in LEVELS.values() for k, lv in enumerate(ls)})
    return cur.sort_values(['dataset', 'scenario', 'stage', 'state', 'method', 'order']).drop(columns='order')


def heterogeneity(lab, con):
    ev = lab[lab.n_test > 0]
    h = ev.groupby(['dataset', 'scenario', 'stage', 'level']).agg(
        n_clients=('client', 'nunique'), n_labels=('n_fit', lambda x: float((x + ev.loc[x.index, 'n_val']).mean())),
        H=('H', 'mean'), JSD=('JSD', 'mean'), coverage=('coverage', 'mean'), n_classes=('n_classes', 'mean')).reset_index()
    g = con[con.stage == 'mixed']
    fed = g[g.family.str.match(r'E17[ab]_fed$')][['dataset', 'scenario', 'level', 'mean', 'lo', 'hi', 'p_holm']]
    fed.columns = ['dataset', 'scenario', 'level', 'fed_gain', 'fed_lo', 'fed_hi', 'fed_p_holm']
    ctx = g[g.family.str.match(r'E17[ab]_ctx$')][['dataset', 'scenario', 'level', 'state', 'mean', 'lo', 'hi', 'p_holm']]
    ctx.columns = ['dataset', 'scenario', 'level', 'state', 'ctx_gain', 'ctx_lo', 'ctx_hi', 'ctx_p_holm']
    out = h.merge(fed, on=['dataset', 'scenario', 'level'], how='left').merge(ctx, on=['dataset', 'scenario', 'level'],
                                                                              how='left')
    out['order'] = out.level.map({lv: k for ls in LEVELS.values() for k, lv in enumerate(ls)})
    return out.sort_values(['stage', 'dataset', 'scenario', 'state', 'order']).drop(columns='order')


def correlation(cm, lab):
    """Stage b: across (client, seed, delta), Spearman between realised heterogeneity and fed_gain (mixed, own)."""
    own = cm[(cm.state == 'own')]
    p = own.pivot_table(index=['dataset', 'sc', 'level', 'seed', 'client'], columns='method', values='brier_mix')
    p = (p['local'] - p['sel_ent']).rename('fed_gain').reset_index()
    p['seed'] = p.seed.astype(int)
    m = p.merge(lab.rename(columns={'scenario': 'sc'}), on=['dataset', 'sc', 'level', 'seed', 'client'])
    rows = []
    for (ds, sc, st), g in m.groupby(['dataset', 'sc', 'stage']):
        for v in ('H', 'JSD', 'coverage'):
            r = spearmanr(g[v], g.fed_gain)
            rows.append(dict(dataset=ds, scenario=sc, stage=st, variable=v, n=len(g), spearman=r.statistic,
                             p_naive=r.pvalue))
    return pd.DataFrame(rows)


def hypothesis(con):
    rows = []
    g = con[con.stage == 'mixed']
    for fam, kind, thr in (('E17_ctx_diff', 'ctx', .005), ('E17_fed_diff', 'fed', .01)):
        for _, r in g[g.family == fam].iterrows():
            sig = r.dataset == 'meld' or r.p_holm < .05
            raises = r['mean'] >= thr and (r.lo > 0 if r.dataset == 'meld' else sig)
            lowers = r['mean'] <= -thr and (r.hi < 0 if r.dataset == 'meld' else sig)
            rows.append(dict(hypothesis='H1' if kind == 'ctx' else 'H2', dataset=r.dataset, scenario=r.scenario,
                             state=r.state, pair=r.level, diff=r['mean'], lo=r.lo, hi=r.hi, p_holm=r.p_holm,
                             verdict='raises' if raises else ('lowers' if lowers else 'inconclusive')))
    en = g[g.family == 'E17_ent']
    for (ds, sc), e in en.groupby(['dataset', 'scenario']):
        rows.append(dict(hypothesis='H3', dataset=ds, scenario=sc, state='own', pair='',
                         diff=float(e['mean'].max()), lo=np.nan, hi=np.nan, p_holm=np.nan,
                         verdict='lock fails at ' + ','.join(e[e['mean'] > .002].level) if (e['mean'] > .002).any()
                         else 'lock holds'))
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', default='results_e17'); ap.add_argument('--out', default='results_e17')
    ap.add_argument('--B', type=int, default=10000)
    args = ap.parse_args(argv)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    recs, checks, lab = collect(args)
    lab.to_csv(out / 'labels.csv', index=False)
    by = index(recs)
    checks['yv_yt_mismatch_vs_local'] = sum(
        1 for ms in by.values() for r in ms.values() if 'local' in ms and not (
            np.array_equal(ms['local']['yv'], r['yv']) and np.array_equal(ms['local']['yt'], r['yt'])))
    cm = outcome_frame(by).assign(g_open=1.0)
    cm['sc'] = cm.scenario.str.split('@').str[0]; cm['level'] = cm.scenario.str.split('@').str[1]
    folds = make_folds({ds: sorted(cm[cm.dataset == ds].client.unique()) for ds in cm.dataset.unique()})
    checks['fold_sizes'] = {ds: [sum(1 for (d, c), f in folds.items() if d == ds and f == k) for k in (0, 1)]
                            for ds in sorted(cm.dataset.unique())}
    sel, cm2 = select_ent(cm, folds)
    sel.to_csv(out / 'selection.csv', index=False)
    summarize(cm2, sorted(cm2.method.unique())).to_csv(out / 'outcome.csv', index=False)
    curve(cm2).to_csv(out / 'curve.csv', index=False)
    con = contrasts(cm2, args.B)
    con.to_csv(out / 'contrasts.csv', index=False)
    heterogeneity(lab, con).to_csv(out / 'heterogeneity.csv', index=False)
    correlation(cm2, lab).to_csv(out / 'correlation.csv', index=False)
    hyp = hypothesis(con)
    hyp.to_csv(out / 'hypothesis.csv', index=False)
    r = recs[0]
    checks['manual_brier_check'] = bool(np.isclose(
        ((r['es']['own'][1] - np.eye(r['es']['own'][1].shape[1])[r['yt']]) ** 2).sum(1).mean(),
        bri(r['es']['own'][1], r['yt']).mean()))
    row = con[(con.family == 'E17_ctx_diff') & (con.stage == 'mixed')].iloc[0]
    hi, lo = row.level.split('-')
    g = cm2[(cm2.dataset == row.dataset) & (cm2.sc == row.scenario) & (cm2.state == row.state)]
    p = g.pivot_table(index='client', columns=['method', 'level'], values='brier_mix')
    man = ((p[('raw_ns', hi)] - p[('base', hi)]) - (p[('raw_ns', lo)] - p[('base', lo)])).dropna().mean()
    checks['manual_contrast_check'] = bool(np.isclose(man, row['mean']))
    (out / 'checks.json').write_text(json.dumps(checks, indent=1, default=str))
    print(json.dumps(checks, indent=1, default=str)[:3000])
    pd.set_option('display.width', 250)
    print(hyp.round(4).to_string())


if __name__ == '__main__':
    main()
