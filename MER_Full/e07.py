"""E07: Conditional Empirical Bayes donor selection (post hoc on results/{kind}/donors.csv of E04/E05).

No paper defines this; our definition. For recipient i, state s and donor d the support gives a noisy loss
cal(d, s). Decompose it into a state-free part and a state-specific deviation:
    pc(d)     = mean_s cal(d, s)            (what 'pooled' ranks by)
    dc(d, s)  = cal(d, s) - pc(d)           (the extra information 'context' uses)
both centred over donors within (i, s). Under a normal model with independent support and query noise the
posterior mean of the query loss is linear in these, r(d, s) ~ b1_s pc(d) + b2_s dc(d, s); the slopes are the
reliability ratios tau^2 / (tau^2 + sigma^2 / n), i.e. empirical-Bayes shrinkage factors. They are estimated
by least squares across recipients of the other folds (same mode and seed: cross-fitted, so a recipient's own
query never enters its choice), separately per state ('conditional'). The CEB selector picks argmin of the fit.
  pooled  = b2 forced to 0; context = b2 = b1 (no shrinkage); ceb = estimated b2_s / b1_s in between.
Output: results_e07/{scores,shrinkage,contrasts}.csv
"""
from pathlib import Path
import numpy as np
import pandas as pd


def stats(diff, rng):
    boot = diff[rng.integers(len(diff), size=(10000, len(diff)))].mean(1)
    perm = np.abs((rng.choice([-1, 1], size=(10000, len(diff))) * diff).mean(1))
    return (*np.quantile(boot, [.025, .975]), (1 + (perm >= abs(diff.mean()) - 1e-12).sum()) / 10001)


out = Path('results_e07'); out.mkdir(exist_ok=True)
scores, shrink, contrasts = [], [], []
for kind in ['hand', 'emb']:
    d = pd.read_csv(f'results/{kind}/donors.csv')
    key = ['mode', 'seed', 'fold', 'person']
    d['pc'] = d.groupby(key + ['donor']).cal.transform('mean')
    d['dc'] = d.cal - d.pc
    g = d.groupby(key + ['state'])
    for col in ['pc', 'dc', 'risk']:
        d[col + '_c'] = d[col] - g[col].transform('mean')
    for (mode, seed, state), part in d.groupby(['mode', 'seed', 'state']):
        for fold in sorted(part.fold.unique()):
            fit, use = part[part.fold != fold], part[part.fold == fold].copy()
            X = fit[['pc_c', 'dc_c']].to_numpy(); b = np.linalg.lstsq(X, fit.risk_c.to_numpy(), rcond=None)[0]
            shrink.append(dict(kind=kind, mode=mode, seed=seed, state=state, fold=fold, b1=b[0], b2=b[1],
                               B=b[1] / b[0]))
            use['ceb_score'] = b[0] * use.pc_c + b[1] * use.dc_c
            for person, p in use.groupby('person'):
                pick = lambda col: p.risk.to_numpy()[p[col].to_numpy().argmin()]  # noqa: E731
                scores.append(dict(kind=kind, mode=mode, seed=seed, fold=fold, person=person, state=state,
                                   base=p.risk.to_numpy()[p.donor.to_numpy() == 0][0], pooled=pick('pc'),
                                   context=pick('cal'), ceb=pick('ceb_score'), oracle=p.risk.min()))
s = pd.DataFrame(scores); s.to_csv(out / 'scores.csv', index=False)
sh = pd.DataFrame(shrink); sh.to_csv(out / 'shrinkage.csv', index=False)
for (kind, mode, state), part in s.groupby(['kind', 'mode', 'state']):
    rng = np.random.default_rng(7)
    for a, b in [('ceb', 'pooled'), ('ceb', 'context'), ('context', 'pooled'), ('ceb', 'base'), ('pooled', 'base')]:
        diff = (part[a] - part[b]).groupby(part.person).mean().to_numpy()
        lo, hi, p = stats(diff, rng)
        contrasts.append(dict(kind=kind, mode=mode, state=state, A=a, B=b, delta=diff.mean(), lo=lo, hi=hi,
                              p_perm=p, lower=int((diff < -1e-9).sum()), higher=int((diff > 1e-9).sum())))
c = pd.DataFrame(contrasts); c.to_csv(out / 'contrasts.csv', index=False)
pd.set_option('display.width', 200)
print(s.groupby(['kind', 'mode', 'state'])[['base', 'pooled', 'context', 'ceb', 'oracle']].mean().round(4))
print(sh.groupby(['kind', 'mode', 'state'])[['b1', 'b2', 'B']].agg(['mean', 'min', 'max']).round(3))
print(c.round(5).to_string(index=False))
