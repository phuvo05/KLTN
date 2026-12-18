"""E15: adaptive temperature of the donor softmax (protocol v2, Raw weights, no gate, T0 locked from E12d).

The training loop is the E14 'always' loop (= E13 Raw on v2) with the gate removed and the temperature of every
(client, state, block) softmax given by a policy of core.temperature. With T = T0 everywhere it is the E14 'always'
trajectory bit for bit (tested). Policies (one trajectory each, nothing post-processed):
 stage a  fixed_T<t>        one T for every (s, m), t in core.weights.T_GRID (0 = Top1, inf = Uniform); the grid
                            contains every locked T0, so the baseline is fixed_T<T0> of its own scenario
 stage b  unc_g<gamma>      T = T0 + gamma sqrt(mean_j SE_j^2), gamma in .25, .5, 1, 2, 5, 10
 stage c  ent_h<h>          T with normalised entropy h of the weights, h in .1, .25, .5, .75, .9 (bisection on
                            log T in [1e-4, 10])
 stage d  mod_<m>_x<f>      T0 * f on block m only, f in .1, 10 (CREMA a, v; MELD t, a, v)
          ctx_x<f>          T0 * f on missing-modality states only, f in .1, 10
Per round and per (evaluable client, state, block) the diagnostics K, T, N_eff, normalised H and the fallback reason
are logged (aggregated into adaptive_temperature.csv by experiments.analyze_e15).

Usage (from MER_Full/):
  python -m experiments.e15 --stage b --dataset crema --scenario S1 --seeds 1 --rounds 3 --smoke --out results_e15/smoke_b
  python -m experiments.e15 --stage a --dataset all --scenario all --seeds 5 --rounds 50 --resume --jobs 8 --out results_e15/a
"""
import argparse
import hashlib
import json
import math
import os
import platform
import resource
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from core import protocol
from core.temperature import ENT_TARGETS, FACTORS, GAMMAS, T_MAX, T_MIN, temperature
from core.weights import T_GRID, donor_weights, entropy, n_eff, t_str
from e11 import bri, probs
from e12 import BETA, U_MAX, ctx_logits, snap
from experiments.e12d_temperature import PAIRS, load, sha256
from experiments.e12e_factorial import read_tsel
from experiments.e12f_crossfit import estimate, to_uv

HERE = Path(__file__).resolve().parent.parent
DS_MODS = {'crema': ('a', 'v'), 'meld': ('t', 'a', 'v')}
CODE_FILES = ['e06.py', 'e10.py', 'e11.py', 'e12.py', 'core/weights.py', 'core/protocol.py', 'core/temperature.py',
              'experiments/e12f_crossfit.py', 'experiments/e15.py']


def _specs():
    sp = {}
    for t in T_GRID:
        sp[f'fixed_T{t_str(t)}'] = dict(stage='a', kind='fixed', value=t)
    for g in GAMMAS[1:]:
        sp[f'unc_g{g:g}'] = dict(stage='b', kind='unc', value=g)
    for h in ENT_TARGETS:
        sp[f'ent_h{h:g}'] = dict(stage='c', kind='ent', value=h)
    for ds, mods in DS_MODS.items():
        for m in mods:
            for f in FACTORS:
                sp[f'mod_{m}_x{f:g}'] = dict(stage='d', kind='mod', value=f, mod=m, datasets=sp.get(
                    f'mod_{m}_x{f:g}', {}).get('datasets', ()) + (ds,))
    for f in FACTORS:
        sp[f'ctx_x{f:g}'] = dict(stage='d', kind='ctx', value=f)
    return sp


SPECS = _specs()


def base_method(T0):
    """Name of the stage-a run that is the baseline (T = T0 everywhere) for a scenario locked at T0."""
    name = f'fixed_T{t_str(T0)}'
    if name not in SPECS:
        raise ValueError(f'locked T0 {T0} is not on the fixed grid')
    return name


def run(dataset, d, scenario, method, T0, seed, rounds, recs, curve, diag, policy=None):
    pol = policy if policy is not None else SPECS[method]
    D, MODS, C, clients, dims = protocol.get_v2(dataset, scenario, seed, d)
    sub = np.random.default_rng(3000 + seed)
    for c in clients:
        if not len(c['yv']):
            c['states'] = {'own': c['mods']}
        ix = sub.permutation(len(c['y']))[:U_MAX]
        c['uix'] = ix; c['ux'] = {m: c['x'][m][ix] for m in MODS}; c['uy'] = c['y'][ix]
    rng = np.random.default_rng(seed)
    zero = lambda: {m: np.zeros((C, dims[m])) for m in MODS}  # noqa: E731
    P = [{s: zero() for s in c['states']} for c in clients]
    has = {m: np.array([m in c['mods'] for c in clients]) for m in MODS}
    best = [dict(val=np.inf, round=0, snap=None) for _ in clients]
    for t in range(1, rounds + 1):
        new = []
        for k, c in enumerate(clients):
            w, _ = D.local_train(P[k]['own'], c['x'], c['y'], c['mods'], rng)
            full = zero(); full.update(w); new.append(full)
        Ut = {}
        for i, c in enumerate(clients):
            dd, _ = estimate('train', i, c, P[i], new, D, MODS, zero, None, dict(fits=0))
            for (s, m), x in dd.items():
                Ut[(i, s, m)] = to_uv(x, i, has[m])
        nxt = []
        for i, c in enumerate(clients):
            Pi = {}
            for s, ctx in c['states'].items():
                agg = zero()
                for m in ctx:
                    u, v = Ut[(i, s, m)] if (i, s, m) in Ut else Ut[(i, 'own', m)]
                    T, why = temperature(pol, u, v, s, m, T0)
                    a = donor_weights(u, T)
                    if len(c['yv']):
                        kk = int((~np.isnan(u)).sum())
                        diag.append((t, c['id'], s, m, kk, T, n_eff(a), entropy(a, kk), why))
                    if a is None:
                        agg[m] = new[i][m]; continue
                    agg[m] = np.tensordot(a, np.stack([w[m] for w in new]), 1)
                if s == 'own':
                    for m in c['mods']:
                        if m not in ctx:
                            agg[m] = new[i][m]
                Pi[s] = agg if t == 1 else {m: BETA * P[i][s][m] + (1 - BETA) * agg[m] for m in MODS}
            nxt.append(Pi)
        P = nxt
        for k, c in enumerate(clients):
            if not len(c['yv']):
                continue
            vb = bri(probs(ctx_logits(P[k]['own'], c['xv'], c['mods'])), c['yv']).mean()
            tb = bri(probs(ctx_logits(P[k]['own'], c['xt'], c['mods'])), c['yt']).mean()
            curve.append((dataset, scenario, method, seed, t, c['id'], vb, tb))
            if vb < best[k]['val'] - 1e-12:
                best[k] = dict(val=vb, round=t, snap=snap(P[k], c))
    for k, c in enumerate(clients):
        if len(c['yv']):
            recs.append(dict(dataset=dataset, scenario=scenario, method=method, seed=seed, client=c['id'],
                             mods='+'.join(c['mods']), n_fit=len(c['y']), n_val=len(c['yv']),
                             best_round=best[k]['round'], yv=c['yv'], yt=c['yt'], es=best[k]['snap'],
                             final=snap(P[k], c)))
    return {c['id']: c['idx'] for c in clients}


DIAG_COLS = ['round', 'client', 'state', 'mod', 'K', 'T', 'n_eff', 'H', 'fallback']


def job_key(ds, sc, m, seed):
    return f'{ds}_{sc}_{m}_s{seed}'


def do_job(arg):
    (ds, sc, m, seed), T0, rounds, meld, out, cfg_hash = arg
    key = job_key(ds, sc, m, seed)
    d = load(ds, meld)
    t0, c0 = time.time(), time.process_time()
    recs, curve, diag = [], [], []
    split = run(ds, d, sc, m, T0, seed, rounds, recs, curve, diag)
    dg = pd.DataFrame(diag, columns=DIAG_COLS)
    dg['missing'] = dg.state != 'own'
    summ = (dg.groupby(['round', 'missing', 'mod'])
              .agg(n=('T', 'size'), T_med=('T', 'median'), T_q10=('T', lambda x: x.quantile(.1)),
                   T_q90=('T', lambda x: x.quantile(.9)), K=('K', 'mean'), n_eff=('n_eff', 'mean'), H=('H', 'mean'),
                   fb_empty=('fallback', lambda x: (x == 'empty').mean()),
                   fb_k1=('fallback', lambda x: (x == 'k_le_1').mean()),
                   fb_tie=('fallback', lambda x: (x == 'tie').mean()),
                   fb_n2=('fallback', lambda x: (x == 'n_lt_2').mean()),
                   fb_below=('fallback', lambda x: (x == 'below').mean()),
                   fb_above=('fallback', lambda x: (x == 'above').mean()))
              .reset_index())
    cost = dict(wall=time.time() - t0, cpu=time.process_time() - c0,
                peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    obj = dict(key=key, cfg_hash=cfg_hash, job=dict(dataset=ds, scenario=sc, method=m, T0=T0, seed=seed), recs=recs,
               curve=curve, diag=summ, split=split, cost=cost, seconds=time.time() - t0)
    path = Path(out) / 'jobs' / f'{key}.pkl'; tmp = path.with_suffix(f'.tmp{os.getpid()}')
    pd.to_pickle(obj, tmp); os.replace(tmp, path)
    return key, obj['seconds']


def done(path, cfg_hash):
    try:
        return pd.read_pickle(path).get('cfg_hash') == cfg_hash
    except Exception:
        return False


def stage_methods(stage, ds):
    return [m for m, s in SPECS.items() if s['stage'] == stage and ds in s.get('datasets', (ds,))]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--stage', required=True, choices=['a', 'b', 'c', 'd'])
    ap.add_argument('--protocol', default='v2', choices=['v2'])
    ap.add_argument('--dataset', default='all', choices=['all', 'crema', 'meld'])
    ap.add_argument('--scenario', default='all')
    ap.add_argument('--methods', default=None, help='default: every method of the stage')
    ap.add_argument('--seeds', type=int, default=5); ap.add_argument('--seed0', type=int, default=0)
    ap.add_argument('--rounds', type=int, default=50)
    ap.add_argument('--tsel', default='results_e12d/full/tsel.csv')
    ap.add_argument('--meld', default=os.path.join(os.environ.get('KLTN_DATA', '../data'), 'meld_emb.npz'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--jobs', type=int, default=1)
    ap.add_argument('--resume', action='store_true'); ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args(argv)
    pairs = [p for p in PAIRS if (args.dataset in ('all', p[0])) and (args.scenario in ('all', p[1]))]
    temps = read_tsel(args.tsel)
    jobs = []
    for ds, sc in pairs:
        ms = args.methods.split(',') if args.methods else stage_methods(args.stage, ds)
        for m in ms:
            if m not in SPECS:
                raise ValueError(m)
            if ds not in SPECS[m].get('datasets', (ds,)):
                continue
            jobs += [(ds, sc, m, s) for s in range(args.seed0, args.seed0 + args.seeds)]
    for p in pairs:
        base_method(temps[p])
    code = {f: sha256(HERE / f) for f in CODE_FILES}
    data = {ds: sha256(p) for ds, p in {'crema': str(HERE / 'crema_full_emb.npz'), 'meld': args.meld}.items()
            if ds in {p[0] for p in pairs}}
    cfg = dict(experiment='E15', stage=args.stage, protocol='v2', rounds=args.rounds, beta=BETA, u_max=U_MAX,
               t_grid=[t_str(t) for t in T_GRID], gammas=GAMMAS, ent_targets=ENT_TARGETS, factors=FACTORS,
               t_range=[T_MIN, T_MAX], code=code, data=data, temps={f'{a}_{b}': temps[(a, b)] for a, b in pairs})
    cfg['hash'] = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16]
    jobs.sort(key=lambda j: (j[0] != 'meld', j[1] != 'F', j[1] != 'S1'))     # longest first
    keys = [job_key(*j) for j in jobs]
    out = Path(args.out); (out / 'jobs').mkdir(parents=True, exist_ok=True)
    todo = [j for j in jobs if not (args.resume and done(out / 'jobs' / f'{job_key(*j)}.pkl', cfg['hash']))]
    try:
        commit = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True, cwd=HERE).stdout.strip()
    except OSError:
        commit = 'unknown'
    manifest = dict(config=cfg, argv=[Path(sys.argv[0]).name] + sys.argv[1:], commit=commit,
                    python=platform.python_version(), numpy=np.__version__, smoke=args.smoke, jobs_expected=keys,
                    jobs_todo=len(todo), workers=args.jobs, started=time.strftime('%Y-%m-%d %H:%M:%S'))
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=1, default=str))
    print(f'{len(jobs)} jobs expected, {len(todo)} to run, cfg {cfg["hash"]}', flush=True)
    work = [(j, temps[j[:2]], args.rounds, args.meld, str(out), cfg['hash']) for j in todo]
    with Pool(max(1, args.jobs), maxtasksperchild=1) as pool:
        for n, (key, sec) in enumerate(pool.imap_unordered(do_job, work), 1):
            print(f'[{n}/{len(work)}] {key} {sec:.0f}s', flush=True)
    finished = [k for k in keys if done(out / 'jobs' / f'{k}.pkl', cfg['hash'])]
    manifest.update(jobs_finished=len(finished), status='complete' if len(finished) == len(keys) else 'partial',
                    missing=[k for k in keys if k not in finished], finished=time.strftime('%Y-%m-%d %H:%M:%S'))
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=1, default=str))
    print(manifest['status'], len(finished), '/', len(keys), flush=True)


if __name__ == '__main__':
    main()
