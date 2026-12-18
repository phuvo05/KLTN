"""E14 analysis (preregistration_e14.json). Stages:
  a  audit vectors of results_e14a/full (always = Raw trajectory, audit80 = Raw with 20% fresh fitting samples):
     bias_decomposition.csv, rank_agreement.csv, gate_disagreement.csv (+ audit_rows.csv.gz, local only)
  b/c/d  downstream outcomes of each trajectory (test Brier at the validation-early-stopped checkpoint, before and
     after mixing with v2 Local by sample_shrink), NTR / Harm vs Local, worst 10%, gate open rates, Holm families:
     outcome.csv, gate_decisions.csv, contrasts.csv; c adds aggregate_utility.csv, proxy_vs_direct.csv,
     fold_audit.csv; d adds bias_correction.csv, anchor_budget.csv, ablation.csv, kappa_selection.csv
  e  reliability.csv (gate decisions vs fresh action utility on audit80), cost.csv, pareto.csv
The always trajectory of results_e14a is the reference for b-d; Local, FedMSplit, Yin and Raw come from
results_e13/base (same v2 split); bridge.csv checks always == E13 raw.
Usage: python -m experiments.analyze_e14 --stage all     (or a / b / c / d / e)
"""
import argparse
import json
import math
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from core.gating import (ANCHOR_BUDGETS, KAPPAS, anchor_offset, bias_decomposition, choose_anchors, hard_gate,
                         rank_agreement, score_gate)
from core.mixing import GRID, N0, bri, val_curve
from core.results import index, invalid_probabilities, load_jobs
from core.stats import holm, paired_test

E13 = ('local', 'fedmsplit', 'yin', 'raw')
STAGE_METHODS = {'b': ['always', 'never', 'hard_train', 'hard_cf2', 'hard_cf5', 'hard_previous', 'self'],
                 'c': ['always', 'agg_block', 'agg_joint', 'best_oof'],
                 'd': ['always', 'hard_train', 'hard_cf2', 'agg_block', 'corr_k1', 'corr_k3', 'corr_k5',
                       'agg_lcb_sel']}
LCB = ['agg_block'] + [f'agg_lcb_k{k:g}' for k in KAPPAS[1:]]
KAPPA_OF = dict(zip(LCB, KAPPAS))
FAMILIES = {
    'b': [('B', 'own', [('hard_cf2', 'hard_train'), ('hard_cf2', 'always')]),
          ('B_sec', 'own', [(m, 'always') for m in ('hard_train', 'hard_cf5', 'hard_previous', 'never', 'self')]),
          ('B_miss', 'missing', [('hard_cf2', 'always'), ('hard_cf2', 'hard_train')])],
    'c': [('C', 'own', [('agg_block', 'always')]), ('C_mech', 'own', [('agg_block', 'best_oof')]),
          ('C_miss', 'missing', [('agg_block', 'always')]), ('C_sec', 'own', [('agg_joint', 'agg_block')])],
    'd': [('D', 'own', [(f'corr_k{k}', r) for k in ANCHOR_BUDGETS for r in ('hard_train', 'hard_cf2')]),
          ('D_lcb', 'own', [('agg_lcb_sel', 'agg_block')])]}
REF = [('REF', 'own', None)]          # every method vs local and vs fedmsplit, descriptive


def cluster(ds, cl):
    return str(cl).split('|')[0] if ds == 'meld' else str(cl)


def fold(ds, cl):
    return zlib.crc32(cluster(ds, cl).encode()) % 2


def worst10(x):
    x = np.sort(np.asarray(x))[::-1]
    return float(x[:max(1, math.ceil(.1 * len(x)))].mean())


# ------------------------------------------------------------------------------------------------ stage a
def audit_rows(runs):
    man, jobs, missing = load_jobs(runs)
    T = {k: v for k, v in man['config']['temps'].items()}
    rows, dec = [], []
    for o in jobs:
        j = o['job']; t = T[f"{j['dataset']}_{j['scenario']}"]
        for r in o['audit']:
            base = dict(dataset=j['dataset'], scenario=j['scenario'], traj=j['method'], seed=j['seed'],
                        round=r['round'], client=r['client'], state=r['state'], kind='own' if r['state'] == 'own'
                        else 'missing', mod=r['mod'], K=len(r['pool']))
            ests = {'train': r['U_tr'], 'cf2': r['U_cf2'], 'cf5': r['U_cf5'], 'previous': r['U_prev']}
            if 'U_fresh' in r:
                ests['fresh'] = r['U_fresh']
            comps = [('cf5', 'train'), ('cf2', 'train'), ('previous', 'train'), ('cf2', 'cf5')]
            if 'fresh' in ests:
                comps += [('fresh', 'train'), ('fresh', 'cf2'), ('fresh', 'cf5')]
            for a, b in comps:
                bd = bias_decomposition(ests[a].astype(float), ests[b].astype(float))
                ra = rank_agreement(ests[a].astype(float), ests[b].astype(float), t)
                rows.append(dict(base, comparison=f'{a}-{b}', **{k: v for k, v in bd.items() if k != 'K'},
                                 **{k: v for k, v in ra.items() if k != 'K'}))
            d = dict(base)
            for e, u in ests.items():
                u = u.astype(float); ok = ~np.isnan(u)
                d[f'pos_{e}'] = float((u[ok] > 0).mean()) if ok.any() else np.nan
                d[f'open_{e}'] = hard_gate(u)
            for k in ('agg_U', 'agg_se', 'agg_n', 'joint_U', 'best_U', 'proxy', 'insample_max', 'aggfresh_U',
                      'jointfresh_U', 'fresh_n'):
                d[k] = r.get(k, np.nan)
            # anchor-corrected decisions (offline, independent RNG per row)
            rng = np.random.default_rng(zlib.crc32(repr((j['dataset'], j['scenario'], j['method'], j['seed'],
                                                         r['round'], str(r['client']), r['state'], r['mod'])).encode()))
            utr, ucf = ests['train'].astype(float), ests['cf2'].astype(float)
            valid = np.flatnonzero(~np.isnan(utr))
            for k in ANCHOR_BUDGETS:
                J = choose_anchors(valid, k, rng); bh = anchor_offset(ucf, utr, J)
                d[f'bhat_k{k}'] = bh
                d[f'open_corr_k{k}'] = hard_gate(utr + bh) if np.isfinite(bh) else 0.0
                out = np.setdiff1d(valid, J)
                d[f'corr_rmse_out_k{k}'] = (float(np.sqrt(np.mean((utr[out] + bh - ucf[out]) ** 2)))
                                            if len(out) and np.isfinite(bh) else np.nan)
                d[f'train_rmse_out_k{k}'] = float(np.sqrt(np.mean((utr[out] - ucf[out]) ** 2))) if len(out) else np.nan
            dec.append(d)
    return pd.DataFrame(rows), pd.DataFrame(dec), dict(jobs_expected=len(man['jobs_expected']), jobs_found=len(jobs),
                                                       missing=missing)


def kbin(k):
    return pd.cut(k, [0, 5, 15, 40, 1000], labels=['1-5', '6-15', '16-40', '>40'])


def stage_a(args, out):
    rows, dec, chk = audit_rows(args.a)
    # single-block contexts: replacing the only block replaces the whole model, so U_a - U_b is the own-loss
    # difference, identical for every donor (pure common shift by construction); reported separately
    ck = ['dataset', 'scenario', 'traj', 'seed', 'round', 'client', 'state']
    dec['ctx'] = np.where(dec.groupby(ck)['mod'].transform('size') > 1, 'multi', 'single')
    rows = rows.merge(dec[ck + ['mod', 'ctx']].drop_duplicates(), on=ck + ['mod'], how='left')
    dec.to_csv(out / 'audit_decisions.csv.gz', index=False)
    keys = ['dataset', 'scenario', 'traj', 'comparison', 'ctx']
    g1 = rows.groupby(keys + ['kind', 'round'])
    bd = g1.agg(n=('b', 'size'), b_mean=('b', 'mean'), abs_b=('b', lambda x: x.abs().mean()),
                rmse_resid=('rmse_resid', 'mean'), share_common_median=('share_common', 'median'),
                share_na=('share_common', lambda x: x.isna().mean()), max_sum_r=('sum_r', lambda x: x.abs().max()),
                max_identity_err=('identity_err', 'max')).reset_index()
    bd_all = rows.groupby(keys).agg(n=('b', 'size'), b_mean=('b', 'mean'), abs_b=('b', lambda x: x.abs().mean()),
                                    rmse_resid=('rmse_resid', 'mean'),
                                    share_common_median=('share_common', 'median'),
                                    share_na=('share_common', lambda x: x.isna().mean())).reset_index()
    bd_all['kind'] = 'all'; bd_all['round'] = 'all'
    pd.concat([bd_all, bd], ignore_index=True).to_csv(out / 'bias_decomposition.csv', index=False)
    rows['Kbin'] = kbin(rows.K)
    ra = rows.groupby(keys + ['kind', 'mod', 'Kbin'], observed=True).agg(
        n=('spearman', 'size'), spearman=('spearman', 'mean'), spearman_na=('spearman', lambda x: x.isna().mean()),
        top1=('top1', 'mean'), top5=('top5', 'mean'), l1_softmax=('l1_softmax', 'mean')).reset_index()
    ra_all = rows.groupby(keys).agg(n=('spearman', 'size'), spearman=('spearman', 'mean'),
                                    spearman_na=('spearman', lambda x: x.isna().mean()), top1=('top1', 'mean'),
                                    top5=('top5', 'mean'), l1_softmax=('l1_softmax', 'mean')).reset_index()
    ra_all[['kind', 'mod', 'Kbin']] = 'all'
    pd.concat([ra_all, ra], ignore_index=True).to_csv(out / 'rank_agreement.csv', index=False)
    dec['Kbin'] = kbin(dec.K)
    ests = [e for e in ('train', 'cf2', 'cf5', 'previous', 'fresh') if f'open_{e}' in dec]
    agg = {f'pos_{e}': (f'pos_{e}', 'mean') for e in ests}
    agg.update({f'open_{e}': (f'open_{e}', 'mean') for e in ests})
    dec['flip_train_cf5'] = (dec.open_train != dec.open_cf5).astype(float)
    dec['flip_train_cf2'] = (dec.open_train != dec.open_cf2).astype(float)
    agg.update(n=('K', 'size'), flip_train_cf5=('flip_train_cf5', 'mean'), flip_train_cf2=('flip_train_cf2', 'mean'))
    gd = []
    for by in (['dataset', 'scenario', 'traj'], ['dataset', 'scenario', 'traj', 'kind'],
               ['dataset', 'scenario', 'traj', 'round'], ['dataset', 'scenario', 'traj', 'Kbin'],
               ['dataset', 'scenario', 'traj', 'mod']):
        x = dec.groupby(by, observed=True).agg(**agg).reset_index()
        x['by'] = '+'.join(by[3:]) or 'all'; gd.append(x)
    pd.concat(gd, ignore_index=True).to_csv(out / 'gate_disagreement.csv', index=False)
    chk.update(audit_rows=len(dec), decomposition_rows=len(rows), max_sum_r=float(rows.sum_r.abs().max()),
               max_identity_err=float(rows.identity_err.max()))
    return chk, dec


# ------------------------------------------------------------------------------------------------ outcomes
def load_outcomes(dirs, base_dir):
    recs, chk, jobs_all = [], {}, []
    for name, d in dirs.items():
        man, jobs, missing = load_jobs(d)
        chk[name] = dict(jobs_expected=len(man['jobs_expected']), jobs_found=len(jobs), missing=missing)
        for o in jobs:
            if o['job']['method'] == 'audit80':
                continue
            jobs_all.append(o); recs += o['recs']
    _, bj, _ = load_jobs(base_dir)
    base = [r for o in bj for r in o['recs'] if r['method'] in E13]
    by = index(                                          # E13 raw kept as 'e13_raw' (bridge to always)
[dict(r, method='e13_' + r['method']) if r['method'] == 'raw' else r for r in base] + recs)
    chk['invalid_probability_arrays'] = invalid_probabilities(recs)
    chk['split_overlap_samples'] = sum(len(set(map(int, ix['fit'])) & set(map(int, ix['val'])))
                                       + len(set(map(int, ix['fit'])) & set(map(int, ix['test'])))
                                       + len(set(map(int, ix['val'])) & set(map(int, ix['test'])))
                                       for o in jobs_all for ix in o['split'].values())
    chk['yv_yt_mismatch_vs_local'] = sum(
        1 for ms in by.values() for r in ms.values() if 'local' in ms and not (
            np.array_equal(ms['local']['yv'], r['yv']) and np.array_equal(ms['local']['yt'], r['yt'])))
    diff = [max(float(np.abs(ms['always']['es'][s][j] - ms['e13_raw']['es'][s][j]).max()) for s in ms['always']['es']
                for j in (0, 1)) for ms in by.values() if 'always' in ms and 'e13_raw' in ms]
    chk['always_vs_e13_raw'] = dict(n=len(diff), max_abs_diff=max(diff) if diff else None)
    return by, jobs_all, chk


def outcome_frame(by):
    groups = defaultdict(dict)
    for (ds, sc, seed, cl), ms in by.items():
        if 'local' not in ms:
            continue
        for m, r in ms.items():
            groups[(ds, sc, seed, m)][cl] = (ms['local'], r)
    rows = []
    for (ds, sc, seed, m), cls in groups.items():
        curves = {cl: val_curve(L['es']['own'][0], r['es']['own'][0], r['yv']) for cl, (L, r) in cls.items()}
        ag = GRID[np.argmin(sum(curves.values()))]
        for cl, (L, r) in cls.items():
            n = len(r['yv']); a = (n * GRID[np.argmin(curves[cl])] + N0 * ag) / (n + N0)
            pv = a * L['es']['own'][0] + (1 - a) * r['es']['own'][0]
            v_un, v_mx = bri(r['es']['own'][0], r['yv']).mean(), bri(pv, r['yv']).mean()
            for s, (_, pt) in r['es'].items():
                lt = L['es'][s][1]; yt = r['yt']; pm = a * lt + (1 - a) * pt
                rows.append((ds, sc, seed, cl, m, s, v_un, v_mx, a, bri(pt, yt).mean(), bri(pm, yt).mean(),
                             (pt.argmax(1) == yt).mean(), (pm.argmax(1) == yt).mean(), bri(lt, yt).mean(),
                             r['best_round']))
    return pd.DataFrame(rows, columns=['dataset', 'scenario', 'seed', 'client', 'method', 'state', 'val_un', 'val_mix',
                                       'alpha', 'brier_un', 'brier_mix', 'acc_un', 'acc_mix', 'local_brier',
                                       'best_round'])


def add_lcb_sel(cm, out):
    own = cm[(cm.state == 'own') & cm.method.isin(LCB)].copy()
    own['fold'] = [fold(d, c) for d, c in zip(own.dataset, own.client)]
    pick, rows = {}, []
    for (ds, sc), g in own.groupby(['dataset', 'scenario']):
        for f in (0, 1):
            sc_ = g[g.fold != f].groupby('method').val_mix.mean().reindex(LCB)
            best = sc_.min(); cand = [m for m in LCB if sc_[m] <= best + 1e-12]
            ch = max(cand, key=lambda m: KAPPA_OF[m])                    # tie -> larger kappa
            pick[(ds, sc, f)] = ch
            rows.append((ds, sc, f, ch, KAPPA_OF[ch], int(g[g.fold != f].client.nunique()),
                         json.dumps({m: round(float(v), 6) for m, v in sc_.items()})))
    pd.DataFrame(rows, columns=['dataset', 'scenario', 'target_fold', 'chosen', 'kappa', 'n_select_clients',
                                'val_mix_by_config']).to_csv(out / 'kappa_selection.csv', index=False)
    sub = cm[cm.method.isin(LCB)].copy()
    sub['fold'] = [fold(d, c) for d, c in zip(sub.dataset, sub.client)]
    keep = [pick[(d, s, f)] == m for d, s, f, m in zip(sub.dataset, sub.scenario, sub.fold, sub.method)]
    return pd.concat([cm, sub[keep].drop(columns='fold').assign(method='agg_lcb_sel')], ignore_index=True)


def summarize(cm, methods):
    rows = []
    for stage, col in (('mixed', 'brier_mix'), ('unmixed', 'brier_un')):
        acc = 'acc_mix' if stage == 'mixed' else 'acc_un'
        t = cm[cm.method.isin(methods)].assign(b=lambda x: x[col], a=lambda x: x[acc])
        t = t.assign(d=t.b - t.local_brier)
        for (ds, sc, s, m), g in t.groupby(['dataset', 'scenario', 'state', 'method']):
            rows.append(dict(dataset=ds, scenario=sc, state=s, stage=stage, method=m, n=len(g),
                             n_clusters=len({cluster(ds, c) for c in g.client}), brier=g.b.mean(), acc=g.a.mean(),
                             worst10=worst10(g.b), local=g.local_brier.mean(), NTR=float((g.d > 1e-12).mean()),
                             Harm=float(np.maximum(0, g.d).mean()), alpha=g.alpha.mean(), g_open=g.g_open.mean()))
    return pd.DataFrame(rows)


def contrasts(cm, fams, B):
    res = []
    for stage, col, suf in (('mixed', 'brier_mix', ''), ('unmixed', 'brier_un', '_U')):
        piv = cm.pivot_table(index=['dataset', 'scenario', 'state', 'client'], columns='method', values=col)
        for fam, kind, pairs in fams:
            for (ds, sc, s), g in piv.groupby(level=[0, 1, 2]):
                if (kind == 'own') != (s == 'own'):
                    continue
                prs = pairs if pairs is not None else [(m, r) for m in g.columns.dropna()
                                                       if not m.startswith(('local', 'fedmsplit', 'yin'))
                                                       for r in ('local', 'fedmsplit')]
                for a, b in prs:
                    if a not in g or b not in g:
                        continue
                    dl = (g[a] - g[b]).dropna()
                    if not len(dl):
                        continue
                    cls = [cluster(ds, c) for c in dl.index.get_level_values('client')]
                    r = (paired_test(dl.to_numpy(), cls if ds == 'meld' else None, B=B) if not np.allclose(dl, 0)
                         else dict(n=len(dl), n_clusters=len(set(cls)), mean=0., lo=0., hi=0., p=1., p_method='zero'))
                    res.append(dict(family=fam + suf, stage=stage, dataset=ds, scenario=sc, state=s, candidate=a,
                                    reference=b, **r))
    con = pd.DataFrame(res)
    if len(con):
        con['p_holm'] = np.nan
        for f, idx in con.groupby('family').groups.items():
            con.loc[idx, 'p_holm'] = holm(con.loc[idx, 'p'].to_numpy())
    return con


def gate_frame(jobs):
    rows, cl_rows = [], []
    for o in jobs:
        j = o['job']; dg = o['diag']
        if not len(dg):
            continue
        dg = dg.assign(rb=pd.cut(dg['round'], [0, 1, 10, 25, 50], labels=['1', '2-10', '11-25', '26-50']))
        for (miss, mod, rb), g in dg.groupby(['missing', 'mod', 'rb'], observed=True):
            rows.append((j['dataset'], j['scenario'], j['method'], j['seed'], 'missing' if miss else 'own', mod, rb,
                         g.g.mean(), g.fallback.mean(), len(g)))
        for (cl, s, m), g in o['ghist'].items():
            cl_rows.append((j['dataset'], j['scenario'], j['seed'], cl, j['method'], s, float(np.mean(g))))
    gd = pd.DataFrame(rows, columns=['dataset', 'scenario', 'method', 'seed', 'kind', 'mod', 'rounds', 'open',
                                     'fallback', 'n'])
    gc = pd.DataFrame(cl_rows, columns=['dataset', 'scenario', 'seed', 'client', 'method', 'state', 'g_open'])
    return gd, gc.groupby(['dataset', 'scenario', 'seed', 'client', 'method', 'state']).g_open.mean().reset_index()


def stage_outcome(st, args, out, B):
    dirs = {'a': args.a, st: getattr(args, st)} if st != 'd' else {'a': args.a, 'b': args.b, 'c': args.c, 'd': args.d}
    by, jobs, chk = load_outcomes(dirs, args.base)
    df = outcome_frame(by)
    gd, gc = gate_frame(jobs)
    df = df.merge(gc, on=['dataset', 'scenario', 'seed', 'client', 'method', 'state'], how='left')
    cm = df.groupby(['dataset', 'scenario', 'state', 'method', 'client'])[
        ['val_un', 'val_mix', 'alpha', 'brier_un', 'brier_mix', 'acc_un', 'acc_mix', 'local_brier', 'g_open',
         'best_round']].mean().reset_index()
    if st == 'd':
        cm = add_lcb_sel(cm, out)
    methods = STAGE_METHODS[st] + ['local', 'fedmsplit', 'yin', 'e13_raw']
    if st == 'd':
        methods += LCB[1:]
    summ = summarize(cm, methods)
    summ.to_csv(out / 'outcome.csv', index=False)
    gsel = gd[gd.method.isin(methods)]
    (gsel.groupby(['dataset', 'scenario', 'method', 'kind', 'mod', 'rounds'], observed=True)
         .agg(open=('open', 'mean'), fallback=('fallback', 'mean'), n_blocks=('n', 'sum')).reset_index()
         .to_csv(out / 'gate_decisions.csv', index=False))
    con = contrasts(cm[cm.method.isin(methods)], FAMILIES[st], B)
    ref = contrasts(cm[cm.method.isin(methods)], REF, B)
    con = pd.concat([con, ref], ignore_index=True)
    con.to_csv(out / 'contrasts.csv', index=False)
    # independent checks: one Brier from the raw records, one contrast from paired rows
    k0 = next(k for k, ms in by.items() if 'always' in ms)
    r = by[k0]['always']; pt = r['es']['own'][1]
    man = float(np.mean([((pt[i] - np.eye(pt.shape[1])[r['yt'][i]]) ** 2).sum() for i in range(len(pt))]))
    got = df[(df.dataset == k0[0]) & (df.scenario == k0[1]) & (df.seed == k0[2]) & (df.client == k0[3])
             & (df.method == 'always') & (df.state == 'own')].brier_un.iloc[0]
    chk['manual_brier_check'] = abs(man - got) < 1e-12
    fam0, (a0, b0) = FAMILIES[st][0][0], FAMILIES[st][0][2][0]
    row = con[(con.family == fam0) & (con.dataset == k0[0]) & (con.scenario == k0[1]) & (con.state == 'own')
              & (con.candidate == a0) & (con.reference == b0)]
    sub = df[(df.dataset == k0[0]) & (df.scenario == k0[1]) & (df.state == 'own')]
    pc = sub.pivot_table(index=['client', 'seed'], columns='method', values='brier_mix')
    manual = (pc[a0] - pc[b0]).groupby(level=0).mean().mean()
    chk['manual_contrast_check'] = bool(len(row) and abs(row['mean'].iloc[0] - manual) < 1e-12)
    return chk, cm, df, jobs


def stage_c_extra(dec, out):
    d = dec[dec.traj == 'always'].copy()
    d['open_agg'] = (d.agg_U > 0).astype(float); d['open_best'] = (d.best_U > 0).astype(float)
    d['open_insample'] = (d.insample_max > 0).astype(float); d['open_proxy'] = (d.proxy > 0).astype(float)
    (d.groupby(['dataset', 'scenario', 'kind', 'round']).agg(
        n=('agg_U', 'size'), agg_U=('agg_U', 'mean'), agg_se=('agg_se', 'mean'), open_agg=('open_agg', 'mean'),
        joint_U=('joint_U', 'mean'), best_U=('best_U', 'mean'), open_best_oof=('open_best', 'mean'),
        insample_max=('insample_max', 'mean'), open_insample=('open_insample', 'mean'),
        open_train=('open_train', 'mean'), open_cf2=('open_cf2', 'mean')).reset_index()
     .to_csv(out / 'aggregate_utility.csv', index=False))
    rows = []
    for (ds, sc, kind), g in d.groupby(['dataset', 'scenario', 'kind']):
        g = g.dropna(subset=['proxy', 'agg_U'])
        rows.append(dict(dataset=ds, scenario=sc, kind=kind, n=len(g),
                         pearson=float(np.corrcoef(g.proxy, g.agg_U)[0, 1]) if len(g) > 2 else np.nan,
                         sign_agree=float(((g.proxy > 0) == (g.agg_U > 0)).mean()),
                         mean_proxy=g.proxy.mean(), mean_direct=g.agg_U.mean(),
                         mean_gap=(g.proxy - g.agg_U).mean(),
                         insample_minus_bestoof=(g.insample_max - g.best_U).mean()))
    pd.DataFrame(rows).to_csv(out / 'proxy_vs_direct.csv', index=False)
    (dec.groupby(['dataset', 'scenario', 'traj']).agg(rows=('agg_n', 'size'), agg_n_mean=('agg_n', 'mean'),
                                                       agg_n_min=('agg_n', 'min'),
                                                       missing_agg=('agg_U', lambda x: x.isna().mean()))
        .reset_index().to_csv(out / 'fold_audit.csv', index=False))


def stage_d_extra(dec, cm, out):
    rows = []
    for (ds, sc, traj), g in dec.groupby(['dataset', 'scenario', 'traj']):
        for k in ANCHOR_BUDGETS:
            rows.append(dict(dataset=ds, scenario=sc, traj=traj, k=k, n=len(g),
                             bhat_mean=g[f'bhat_k{k}'].mean(),
                             agree_corr_vs_cf2=float((g[f'open_corr_k{k}'] == g.open_cf2).mean()),
                             agree_train_vs_cf2=float((g.open_train == g.open_cf2).mean()),
                             open_corr=g[f'open_corr_k{k}'].mean(), open_cf2=g.open_cf2.mean(),
                             rmse_out_corrected=g[f'corr_rmse_out_k{k}'].mean(),
                             rmse_out_uncorrected=g[f'train_rmse_out_k{k}'].mean()))
    bc = pd.DataFrame(rows); bc.to_csv(out / 'bias_correction.csv', index=False)
    bc.groupby(['traj', 'k'])[['agree_corr_vs_cf2', 'agree_train_vs_cf2', 'rmse_out_corrected',
                               'rmse_out_uncorrected']].mean().reset_index().to_csv(out / 'anchor_budget.csv',
                                                                                     index=False)
    own = cm[cm.state == 'own']
    (own[own.method.isin(LCB + ['agg_lcb_sel', 'hard_train', 'hard_cf2', 'always'] + [f'corr_k{k}' for k in
                                                                                       ANCHOR_BUDGETS])]
        .groupby(['dataset', 'scenario', 'method'])[['val_mix', 'brier_mix', 'brier_un', 'g_open']].mean()
        .reset_index().to_csv(out / 'ablation.csv', index=False))


# ------------------------------------------------------------------------------------------------ stage e
def stage_e(args, dec, out):
    f = dec[(dec.traj == 'audit80') & (dec.fresh_n >= 2)].copy()
    truth = f.aggfresh_U > 0
    srcs = {'hard_train': f.open_train, 'hard_cf2': f.open_cf2, 'hard_cf5': f.open_cf5,
            'hard_previous': f.open_previous, 'agg_block': (f.agg_U > 0).astype(float),
            'best_oof': (f.best_U > 0).astype(float), 'always': pd.Series(1.0, index=f.index),
            'never': pd.Series(0.0, index=f.index)}
    for k in ANCHOR_BUDGETS:
        srcs[f'corr_k{k}'] = f[f'open_corr_k{k}']
    for k in KAPPAS[1:]:
        srcs[f'agg_lcb_k{k:g}'] = pd.Series([score_gate(u, n, se, k) for u, n, se in zip(f.agg_U, f.agg_n, f.agg_se)],
                                            index=f.index)
    rows = []
    for name, dsc in srcs.items():
        for (ds, sc, kind), idx in f.groupby(['dataset', 'scenario', 'kind']).groups.items():
            a = dsc.loc[idx] > .5; t = truth.loc[idx]
            na, nr = int(a.sum()), int((~a).sum())
            rows.append(dict(source=name, dataset=ds, scenario=sc, kind=kind, n=len(idx), accept=na, reject=nr,
                             harmful_accept=int((a & ~t).sum()), missed_benefit=int((~a & t).sum()),
                             harmful_accept_rate=(a & ~t).sum() / na if na else np.nan,
                             missed_benefit_rate=(~a & t).sum() / nr if nr else np.nan,
                             fresh_positive=float(t.mean()), fresh_n_median=float(f.loc[idx, 'fresh_n'].median())))
    pd.DataFrame(rows).to_csv(out / 'reliability.csv', index=False)
    jobs = []
    for d in (args.a, args.b, args.c, args.d):
        man, js, _ = load_jobs(d)
        for o in js:
            jobs.append(dict(o['job'], workers=man.get('workers'), **{k: v for k, v in o['cost'].items()}))
    cj = pd.DataFrame(jobs)
    cost = (cj.groupby(['dataset', 'scenario', 'method'])[
        ['fits_official', 'fits_aux', 'fwd', 'donor_blocks', 'bytes', 'cpu', 'wall', 'peak_rss_mb']].mean()
        .reset_index())
    cost.to_csv(out / 'cost.csv', index=False)
    return cost


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', default='all', choices=['a', 'b', 'c', 'd', 'e', 'all'])
    ap.add_argument('--a', default='results_e14a/full'); ap.add_argument('--b', default='results_e14b/full')
    ap.add_argument('--c', default='results_e14c/full'); ap.add_argument('--d', default='results_e14d/full')
    ap.add_argument('--base', default='results_e13/base'); ap.add_argument('--out', default='results_e14')
    ap.add_argument('--B', type=int, default=10000)
    args = ap.parse_args(argv)
    stages = 'abcde' if args.stage == 'all' else args.stage
    root = Path(args.out); checks = {}
    pd.set_option('display.width', 250); pd.set_option('display.max_rows', 500)
    dec = None
    if set(stages) & set('acde'):
        o = root / 'a'; o.mkdir(parents=True, exist_ok=True)
        checks['a'], dec = stage_a(args, o)
    cms = {}
    for st in 'bcd':
        if st in stages:
            o = root / st; o.mkdir(parents=True, exist_ok=True)
            checks[st], cms[st], _, _ = stage_outcome(st, args, o, args.B)
            if st == 'c':
                stage_c_extra(dec, o)
            if st == 'd':
                stage_d_extra(dec, cms[st], o)
    if 'e' in stages:
        o = root / 'e'; o.mkdir(parents=True, exist_ok=True)
        cost = stage_e(args, dec, o)
        summ = pd.concat([pd.read_csv(root / s / 'outcome.csv') for s in 'bcd' if (root / s / 'outcome.csv').exists()])
        summ = summ[(summ.state == 'own')].drop_duplicates(['dataset', 'scenario', 'stage', 'method'])
        par = summ.merge(cost, on=['dataset', 'scenario', 'method'], how='left')
        par.to_csv(o / 'pareto.csv', index=False)
    (root / 'checks.json').write_text(json.dumps(checks, indent=1, default=str))
    print(json.dumps(checks, indent=1, default=str)[:4000])


if __name__ == '__main__':
    main()
