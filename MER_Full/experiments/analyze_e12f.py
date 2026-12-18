"""Analyse E12f (utility estimators). Decision rule fixed in advance: an estimator replaces 'train' only if its
client-balanced own-state validation Brier is lower (validation decides; test is reported). Contrasts: each
estimator - train on test Brier per (dataset, scenario, state), one Holm family over all cells and estimators.
Outputs (in --runs): utility_reliability.csv, fold_audit.csv, agreement.csv, outcome.csv, contrasts.csv, checks.json
Usage: python -m experiments.analyze_e12f --runs results_e12f/full
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from core.mixing import bri
from core.results import index, invalid_probabilities, load_jobs
from core.stats import holm, paired_test
from experiments.e12f_crossfit import ESTIMATORS


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', default='results_e12f/full'); ap.add_argument('--B', type=int, default=10000); ap.add_argument('--out', default=None, help='output directory (default: --runs)')
    args = ap.parse_args(argv)
    runs = Path(args.runs); dst = Path(args.out) if args.out else runs; dst.mkdir(parents=True, exist_ok=True)
    man, jobs, missing = load_jobs(runs)
    recs = [r for o in jobs for r in o['recs']]
    checks = dict(jobs_expected=len(man['jobs_expected']), jobs_found=len(jobs), missing=missing,
                  status='complete' if not missing else 'partial', invalid_probability_arrays=invalid_probabilities(recs))
    by = index(recs)

    def tag(df, o):
        for c, v in o['job'].items():
            df[c] = v
        return df
    dg = pd.concat([tag(o['diag'].copy(), o) for o in jobs])
    rel = dg.groupby(['dataset', 'scenario', 'estimator']).agg(
        U_mean=('U_mean', 'mean'), U_var=('U_var', 'mean'), U_pos=('U_pos', 'mean'), sigma2=('sigma2_mean', 'mean'),
        util_seconds_per_round=('util_seconds', 'mean'), extra_fits_per_round=('extra_fits', 'mean')).reset_index()
    fo = pd.concat([tag(o['folds'].copy(), o) for o in jobs])
    fold = fo.groupby(['dataset', 'scenario', 'estimator']).agg(
        clients=('client', 'size'), n_scored_mean=('n_scored', 'mean'), n_scored_min=('n_scored', 'min'),
        folds_mean=('folds', 'mean'), folds_min=('folds', 'min'), extra_fits=('extra_fits', 'mean'),
        n_fit_mean=('n_fit', 'mean')).reset_index()
    cf = fo[fo.estimator.str.startswith('crossfit')]
    checks['crossfit_scored_equals_subset'] = bool((cf.n_scored == np.minimum(500, cf.n_fit)).all())
    au = pd.concat([tag(o['audit'].rename(columns={'estimator': 'scored_by'}), o) for o in jobs])
    au = au.rename(columns={'estimator': 'driver'})
    checks['audit_train_self_overlap'] = float(au[au.scored_by == 'train'].top5_vs_train.mean())
    agree = au.groupby(['dataset', 'scenario', 'round', 'scored_by']).agg(
        top5_vs_train=('top5_vs_train', 'mean'), top5_vs_crossfit5=('top5_vs_crossfit5', 'mean'),
        U_mean=('U_mean', 'mean'), U_pos=('U_pos', 'mean')).reset_index()
    rel.to_csv(dst / 'utility_reliability.csv', index=False); fold.to_csv(dst / 'fold_audit.csv', index=False)
    agree.to_csv(dst / 'agreement.csv', index=False)

    rows = []
    for (ds, sc, seed, cl), ms in by.items():
        for e, r in ms.items():
            v = bri(r['es']['own'][0], r['yv']).mean()
            for s, (pv, pt) in r['es'].items():
                rows.append((ds, sc, seed, cl, e, s, v, bri(pt, r['yt']).mean()))
    df = pd.DataFrame(rows, columns=['dataset', 'scenario', 'seed', 'client', 'estimator', 'state', 'val_own',
                                     'brier'])
    cm = df.groupby(['dataset', 'scenario', 'state', 'estimator', 'client'])[['val_own', 'brier']].mean().reset_index()
    outc = cm.groupby(['dataset', 'scenario', 'state', 'estimator'])[['val_own', 'brier']].mean().reset_index()
    own = outc[outc.state == 'own']
    choice = own.loc[own.groupby(['dataset', 'scenario']).val_own.idxmin()][['dataset', 'scenario', 'estimator']]
    outc['chosen_on_validation'] = outc.set_index(['dataset', 'scenario', 'estimator']).index.isin(
        choice.set_index(['dataset', 'scenario', 'estimator']).index)
    outc.to_csv(dst / 'outcome.csv', index=False)
    out = []
    for (ds, sc, s), g in cm.groupby(['dataset', 'scenario', 'state']):
        piv = g.pivot(index='client', columns='estimator', values='brier')
        for e in ESTIMATORS:
            if e == 'train' or e not in piv or 'train' not in piv:
                continue
            dl = (piv[e] - piv['train']).dropna()
            cl = [str(c).split('|')[0] for c in dl.index] if ds == 'meld' else None
            out.append(dict(dataset=ds, scenario=sc, state=s, candidate=e, reference='train',
                            **paired_test(dl.to_numpy(), cl, B=args.B)))
    con = pd.DataFrame(out); con['p_holm'] = holm(con.p.to_numpy()) if len(con) else []
    con.to_csv(dst / 'contrasts.csv', index=False)
    (dst / 'checks.json').write_text(json.dumps(checks, indent=1, default=str))
    pd.set_option('display.width', 250); pd.set_option('display.max_rows', 300)
    print(json.dumps(checks, indent=1)); print(rel.round(5).to_string(index=False))
    print(agree[agree['round'] == agree['round'].max()].round(3).to_string(index=False))
    print(choice.to_string(index=False)); print(con.round(4).to_string(index=False))


if __name__ == '__main__':
    main()
