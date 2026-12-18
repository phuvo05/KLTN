"""Re-run the E12d/E12e/E12f/E13 analyzers with the exact sign-flip (core.stats, G <= 12) into results_exact/,
leaving the committed Monte Carlo outputs untouched, and tabulate old vs new p and p_holm per contrast.
Holm is recomputed by each analyzer on its complete family from the paired rows.
Usage: python -m experiments.recheck_exact [--out results_exact]
"""
import argparse
from pathlib import Path

import pandas as pd

from experiments import analyze_e12d, analyze_e12e, analyze_e12f, analyze_e13

RUNS = {'e12d': ('results_e12d/full', analyze_e12d), 'e12e': ('results_e12e/full', analyze_e12e),
        'e12f': ('results_e12f/full', analyze_e12f), 'e13': ('results_e13/base', analyze_e13)}
OLD = {'e12d': ['results_e12d/full/contrasts.csv'],
       'e12e': ['results_e12e/full/factor_effects.csv', 'results_e12e/full/interactions.csv'],
       'e12f': ['results_e12f/full/contrasts.csv'], 'e13': ['results_e13/mix/contrasts.csv']}


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('--out', default='results_exact')
    args = ap.parse_args(argv)
    rows = []
    for name, (runs, mod) in RUNS.items():
        dst = Path(args.out) / name
        if name == 'e13':
            mod.main(['--base', runs, '--out', str(dst)])
        else:
            mod.main(['--runs', runs, '--out', str(dst)])
        for oldf in OLD[name]:
            old, new = pd.read_csv(oldf), pd.read_csv(dst / Path(oldf).name)
            keys = [c for c in old.columns if c in new.columns and c not in (
                'n', 'n_clusters', 'mean', 'lo', 'hi', 'p', 'p_holm', 'p_method') and old[c].dtype == object]
            m = old.merge(new, on=keys, suffixes=('_mc', '_exact'), how='outer', indicator=True)
            m.insert(0, 'file', Path(oldf).name); m.insert(0, 'experiment', name)
            rows.append(m)
    allm = pd.concat(rows, ignore_index=True)
    allm.to_csv(Path(args.out) / 'p_mc_vs_exact.csv', index=False)
    print('rows', len(allm), 'exact rows', int((allm.p_method == 'exact').sum()),
          'unmatched', int((allm._merge != 'both').sum()))
    sig_mc = (allm.p_holm_mc < .05).sum(); sig_ex = (allm.p_holm_exact < .05).sum()
    print('p_holm < .05: Monte Carlo', int(sig_mc), 'exact', int(sig_ex))


if __name__ == '__main__':
    main()
