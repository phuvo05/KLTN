"""E12f: reliability of the donor utility estimate (protocol v1, raw variant, T from E12d validation).

The utility of donor j for block m in state s is always the paired mean of
  delta(x) = Brier(own model of i on x) - Brier(same model with block m replaced by j's upload)
over a sample set of client i; the estimators differ only in which own model and which samples:
  train     own = this round's upload, scored on (at most 500) fitting samples it was trained on      (E12 default)
  holdout   own = an extra local fit on 80% of the fitting set, scored on the other 20% (capped at 500)
  crossfit2 / crossfit5   the scored subset (the same <= 500 samples as 'train') is split in k folds; for fold f the
            own model is an extra local fit, from the same round-start checkpoint, on all fitting samples outside
            fold f, and it scores fold f only. Every scored sample is scored exactly once; deltas are pooled over
            folds per sample (U = mean, sigma2 = var / n). k = min(k, n_scored // 2), at least 2 folds.
  previous  own = the round-start personalised model P_i(own) (before the local update), scored on the 'train'
            subset; no extra fit.
Donor blocks are always this round's official uploads, which are fit on the whole fitting set in every branch with
the training RNG stream of E12, so 'train' reproduces E12d raw exactly. Extra fits draw from a separate RNG
(seed 50000 + seed), so they never perturb the training stream. The validation split is never used for utilities.
This is cross-fitting within a round: the round-start checkpoint has already seen every fitting sample in earlier
rounds, so fold samples are not independent of the checkpoint (history dependence).
At audit rounds (1, 5, 10, 25, 50) all five estimators are computed on the same state of the federation (only the
selected one drives aggregation) to measure agreement: top-5 donor overlap with 'train' and with 'crossfit5'.
Per round for the driving estimator: mean and variance of U over donors, share of U > 0, utility wall time.

Usage (from MER_Full/):
  python -m experiments.e12f_crossfit --dataset crema --scenario S1 --seeds 1 --rounds 3 --T .003 --smoke --out results_e12f/smoke
  python -m experiments.e12f_crossfit --dataset all --scenario all --seeds 5 --rounds 50 --resume --jobs 8 \
      --tsel results_e12d/full/tsel.csv --out results_e12f/full
"""
import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from core.weights import donor_weights
from e11 import bri, get, probs
from e12 import BETA, U_MAX, ctx_logits, snap
from experiments.e12d_temperature import PAIRS, load, sha256
from experiments.e12e_factorial import read_tsel

HERE = Path(__file__).resolve().parent.parent
ESTIMATORS = ('train', 'holdout', 'crossfit2', 'crossfit5', 'previous')
AUDIT = (1, 5, 10, 25, 50)
TOP = 5
CODE_FILES = ['e06.py', 'e10.py', 'e11.py', 'e12.py', 'core/weights.py', 'experiments/e12f_crossfit.py']


def deltas(own_w, donors, x, y, ctx, m):
    """Per-sample paired deltas [K, n] for block m of context ctx; own_w: own weights; donors: list of uploads."""
    z0 = sum(x[q] @ own_w[q].T for q in ctx)
    l0 = bri(probs(z0), y)
    zj = z0[None] - (x[m] @ own_w[m].T)[None] + np.einsum('nd,kcd->knc', x[m], np.stack([w[m] for w in donors]))
    zj = zj - zj.max(2, keepdims=True); p = np.exp(zj); p /= p.sum(2, keepdims=True)
    lj = ((p - np.eye(p.shape[2])[y][None]) ** 2).sum(2)
    return l0[None] - lj


def folds(n_scored, k, rng):
    k = max(2, min(k, n_scored // 2))
    perm = rng.permutation(n_scored)
    return [np.sort(f) for f in np.array_split(perm, k)]


def estimate(est, i, c, P_i, new, D, MODS, zero, rng_cf, cost):
    """{(s, m): (delta[K, n] pooled over scored samples)} for client i under estimator est."""
    states = c['states']
    if est in ('train', 'previous'):
        own = new[i] if est == 'train' else P_i['own']
        return {(s, m): deltas(own, new, c['ux'], c['uy'], ctx, m) for s, ctx in states.items() for m in ctx}, \
            dict(n_scored=len(c['uy']), folds=0, extra_fits=0)
    n = len(c['y'])
    if est == 'holdout':
        perm = rng_cf.permutation(n); h = max(1, int(round(.2 * n)))
        parts = [np.sort(perm[:h][:U_MAX])]; pool_ix = None
    else:
        k = 2 if est == 'crossfit2' else 5
        pool_ix = c['uix']                                   # the 'train' scoring subset (indices into fit set)
        parts = [pool_ix[f] for f in folds(len(pool_ix), k, rng_cf)]
    out = {}
    scored = []
    for part in parts:
        keep = np.setdiff1d(np.arange(n), part)
        xk = {m: c['x'][m][keep] for m in MODS}
        w, _ = D.local_train(P_i['own'], xk, c['y'][keep], c['mods'], rng_cf); cost['fits'] += 1
        own = zero(); own.update(w)
        xf = {m: c['x'][m][part] for m in MODS}; yf = c['y'][part]
        for s, ctx in states.items():
            for m in ctx:
                out.setdefault((s, m), []).append(deltas(own, new, xf, yf, ctx, m))
        scored.append(part)
    allp = np.concatenate(scored)
    if len(allp) != len(np.unique(allp)):
        raise AssertionError('a sample was scored twice')
    if pool_ix is not None and not np.array_equal(np.sort(allp), np.sort(pool_ix)):
        raise AssertionError('cross-fit folds do not cover the scoring subset exactly once')
    return {k: np.concatenate(v, 1) for k, v in out.items()}, dict(n_scored=len(allp), folds=len(parts),
                                                                  extra_fits=len(parts))


def to_uv(dd, i, ok):
    n = dd.shape[1]
    u = dd.mean(1)
    v = dd.var(1, ddof=1) / n if n >= 2 else np.full(len(u), np.nan)
    ok = ok.copy(); ok[i] = False
    u = u.copy(); u[~ok] = np.nan; v = v.copy(); v[~ok] = np.nan
    return u, v


def topk(u, k=TOP):
    ok = np.flatnonzero(~np.isnan(u))
    return set(ok[np.argsort(-u[ok], kind='stable')][:k].tolist())


def run(dataset, d, scenario, est, T, seed, rounds, recs, curve, diag, audit, fold_log):
    if est not in ESTIMATORS:
        raise ValueError(est)
    D, MODS, C, clients, dims = get(dataset, scenario, seed, d)
    sub = np.random.default_rng(3000 + seed)
    for c in clients:
        if not len(c['yv']):
            c['states'] = {'own': c['mods']}
        ix = sub.permutation(len(c['y']))[:U_MAX]
        c['uix'] = ix; c['ux'] = {m: c['x'][m][ix] for m in MODS}; c['uy'] = c['y'][ix]
    rng = np.random.default_rng(seed)
    rng_cf = np.random.default_rng(50000 + seed)
    K = len(clients)
    zero = lambda: {m: np.zeros((C, dims[m])) for m in MODS}  # noqa: E731
    P = [{s: zero() for s in c['states']} for c in clients]
    has = {m: np.array([m in c['mods'] for c in clients]) for m in MODS}
    best = [dict(val=np.inf, round=0, snap=None) for _ in clients]
    name = est
    for t in range(1, rounds + 1):
        new = []
        for k, c in enumerate(clients):
            w, _ = D.local_train(P[k]['own'], c['x'], c['y'], c['mods'], rng)
            full = zero(); full.update(w); new.append(full)
        cost = dict(fits=0); t0 = time.time()
        Ut = {}
        for i, c in enumerate(clients):
            dd, info = estimate(est, i, c, P[i], new, D, MODS, zero, rng_cf, cost)
            for (s, m), x in dd.items():
                Ut[(i, s, m)] = to_uv(x, i, has[m])
            if len(c['yv']) and t == rounds:
                fold_log.append((c['id'], est, info['n_scored'], info['folds'], info['extra_fits'], len(c['y'])))
        secs = time.time() - t0
        allu = np.concatenate([u[~np.isnan(u)] for u, v in Ut.values()])
        diag.append((t, float(allu.mean()), float(allu.var()), float((allu > 0).mean()),
                     float(np.nanmean([np.nanmean(v) for u, v in Ut.values()])), secs, cost['fits']))
        if t in AUDIT:                                          # all estimators on the same federation state
            cache = {}
            for e in ESTIMATORS:
                rs = np.random.default_rng(70000 + 100 * seed + t)   # separate stream: never touches rng / rng_cf
                cache[e] = {}
                for i, c in enumerate(clients):
                    if not len(c['yv']):
                        continue
                    dd, _ = (estimate(e, i, c, P[i], new, D, MODS, zero, rs, dict(fits=0)) if e != est else
                             (None, None))
                    for s, ctx in c['states'].items():
                        for m in ctx:
                            u = Ut[(i, s, m)][0] if e == est else to_uv(dd[(s, m)], i, has[m])[0]
                            cache[e][(i, s, m)] = u
            for key in cache['train']:
                ref = topk(cache['train'][key]); ref5 = topk(cache['crossfit5'][key])
                for e in ESTIMATORS:
                    tk = topk(cache[e][key]); u = cache[e][key]
                    audit.append((t, clients[key[0]]['id'], key[1], key[2], e,
                                  len(tk & ref) / max(1, min(len(tk), len(ref))),
                                  len(tk & ref5) / max(1, min(len(tk), len(ref5))),
                                  float(np.nanmean(u)), float(np.nanmean(u > 0)) if (~np.isnan(u)).any() else np.nan))
        for i, c in enumerate(clients):
            for s, ctx in c['states'].items():
                agg = zero()
                for m in ctx:
                    u = Ut[(i, s, m)][0] if (i, s, m) in Ut else Ut[(i, 'own', m)][0]
                    a = donor_weights(u, T)
                    if a is None:
                        agg[m] = new[i][m]; continue
                    agg[m] = np.tensordot(a, np.stack([w[m] for w in new]), 1)
                if s == 'own':
                    for m in c['mods']:
                        if m not in ctx:
                            agg[m] = new[i][m]
                P[i][s] = agg if t == 1 else {m: BETA * P[i][s][m] + (1 - BETA) * agg[m] for m in MODS}
        for k, c in enumerate(clients):
            if not len(c['yv']):
                continue
            pv = probs(ctx_logits(P[k]['own'], c['xv'], c['mods'])); vb = bri(pv, c['yv']).mean()
            tb = bri(probs(ctx_logits(P[k]['own'], c['xt'], c['mods'])), c['yt']).mean()
            curve.append((dataset, scenario, name, seed, t, c['id'], vb, tb))
            if vb < best[k]['val'] - 1e-12:
                best[k] = dict(val=vb, round=t, snap=snap(P[k], c))
    for k, c in enumerate(clients):
        if len(c['yv']):
            recs.append(dict(dataset=dataset, scenario=scenario, method=name, seed=seed, client=c['id'],
                             mods='+'.join(c['mods']), n_fit=len(c['y']), n_val=len(c['yv']),
                             best_round=best[k]['round'], yv=c['yv'], yt=c['yt'], es=best[k]['snap'],
                             final=snap(P[k], c)))


def job_key(ds, sc, est, seed):
    return f'{ds}_{sc}_{est}_s{seed}'


def do_job(arg):
    (ds, sc, est, seed), T, rounds, meld, out, cfg_hash = arg
    key = job_key(ds, sc, est, seed)
    t0 = time.time(); recs, curve, diag, audit, fl = [], [], [], [], []
    run(ds, load(ds, meld), sc, est, T, seed, rounds, recs, curve, diag, audit, fl)
    obj = dict(key=key, cfg_hash=cfg_hash, job=dict(dataset=ds, scenario=sc, estimator=est, T=T, seed=seed),
               recs=recs, curve=curve,
               diag=pd.DataFrame(diag, columns=['round', 'U_mean', 'U_var', 'U_pos', 'sigma2_mean', 'util_seconds',
                                                'extra_fits']),
               audit=pd.DataFrame(audit, columns=['round', 'client', 'state', 'mod', 'estimator', 'top5_vs_train',
                                                  'top5_vs_crossfit5', 'U_mean', 'U_pos']),
               folds=pd.DataFrame(fl, columns=['client', 'estimator', 'n_scored', 'folds', 'extra_fits', 'n_fit']),
               seconds=time.time() - t0)
    path = Path(out) / 'jobs' / f'{key}.pkl'; tmp = path.with_suffix(f'.tmp{os.getpid()}')
    pd.to_pickle(obj, tmp); os.replace(tmp, path)
    return key, obj['seconds']


def done(path, cfg_hash):
    try:
        return pd.read_pickle(path).get('cfg_hash') == cfg_hash
    except Exception:
        return False


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--dataset', default='all', choices=['all', 'crema', 'meld'])
    ap.add_argument('--scenario', default='all')
    ap.add_argument('--estimators', default=','.join(ESTIMATORS))
    ap.add_argument('--seeds', type=int, default=5); ap.add_argument('--seed0', type=int, default=0)
    ap.add_argument('--rounds', type=int, default=50)
    ap.add_argument('--tsel', default='results_e12d/full/tsel.csv')
    ap.add_argument('--T', type=float, default=None, help='smoke only')
    ap.add_argument('--meld', default=os.path.join(os.environ.get('KLTN_DATA', '../data'), 'meld_emb.npz'))
    ap.add_argument('--out', default='results_e12f/full')
    ap.add_argument('--jobs', type=int, default=1)
    ap.add_argument('--resume', action='store_true'); ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args(argv)
    ests = args.estimators.split(',')
    for e in ests:
        if e not in ESTIMATORS:
            raise ValueError(e)
    pairs = [p for p in PAIRS if (args.dataset in ('all', p[0])) and (args.scenario in ('all', p[1]))]
    if args.T is not None:
        if not args.smoke:
            raise ValueError('--T is for smoke runs only')
        temps = {p: args.T for p in pairs}
    else:
        temps = read_tsel(args.tsel)
    code = {f: sha256(HERE / f) for f in CODE_FILES}
    data = {ds: sha256(p) for ds, p in {'crema': str(HERE / 'crema_full_emb.npz'), 'meld': args.meld}.items()
            if ds in {p[0] for p in pairs}}
    cfg = dict(experiment='E12f', protocol='v1', rounds=args.rounds, beta=BETA, u_max=U_MAX, audit=AUDIT, code=code,
               data=data, temps={f'{a}_{b}': temps[(a, b)] for a, b in pairs})
    cfg['hash'] = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16]
    jobs = [(ds, sc, e, s) for ds, sc in pairs for e in ests for s in range(args.seed0, args.seed0 + args.seeds)]
    keys = [job_key(*j) for j in jobs]
    out = Path(args.out); (out / 'jobs').mkdir(parents=True, exist_ok=True)
    todo = [j for j in jobs if not (args.resume and done(out / 'jobs' / f'{job_key(*j)}.pkl', cfg['hash']))]
    try:
        commit = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True, cwd=HERE).stdout.strip()
    except OSError:
        commit = 'unknown'
    manifest = dict(config=cfg, argv=sys.argv, commit=commit, python=platform.python_version(), numpy=np.__version__,
                    smoke=args.smoke, jobs_expected=keys, jobs_todo=len(todo),
                    started=time.strftime('%Y-%m-%d %H:%M:%S'))
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=1))
    print(f'{len(jobs)} jobs expected, {len(todo)} to run, cfg {cfg["hash"]}', flush=True)
    work = [(j, temps[j[:2]], args.rounds, args.meld, str(out), cfg['hash']) for j in todo]
    with Pool(max(1, args.jobs)) as pool:
        for n, (key, sec) in enumerate(pool.imap_unordered(do_job, work), 1):
            print(f'[{n}/{len(work)}] {key} {sec:.0f}s', flush=True)
    finished = [k for k in keys if done(out / 'jobs' / f'{k}.pkl', cfg['hash'])]
    manifest.update(jobs_finished=len(finished), status='complete' if len(finished) == len(keys) else 'partial',
                    finished=time.strftime('%Y-%m-%d %H:%M:%S'))
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=1))
    print(manifest['status'], len(finished), '/', len(keys), flush=True)


if __name__ == '__main__':
    main()
