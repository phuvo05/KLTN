"""E12d: temperature sweep with Top1 (T = 0) and Uniform (T = inf) on protocol v1 (the E12/E12c protocol).

Question: does utility weighting beat Uniform when pool, self-exclusion, EMA and local training are identical?
The training loop is e12.run unchanged (same split, same RNG streams, same pool: donors holding block m, self
excluded); only the donor weights come from core.weights.donor_weights, and per round the diagnostics
K (pool size), N_eff = 1 / sum w^2, normalised entropy H and the empty-pool fallback are recorded for every client,
state and block. Variants: raw (context-specific utilities) and raw_ns (own-context weights for every state).
At T = inf both variants are the same method (weights ignore utilities); the full run therefore keeps only raw at
inf ('uniform'), and the smoke run / tests check that both branches coincide.

One job = (dataset, scenario, variant, T, seed); each job is written atomically to <out>/jobs/<key>.pkl together
with the config hash it was produced under. --resume skips a job only if its file exists and the hash matches.

Usage (from MER_Full/):
  python -m experiments.e12d_temperature --dataset crema --scenario S1 --seeds 1 --rounds 3 \
      --temps 0,.003,inf --smoke --out results_e12d/smoke
  python -m experiments.e12d_temperature --dataset all --scenario all --seeds 5 --rounds 50 --resume \
      --jobs 8 --out results_e12d/full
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

import e06
import e12
from core.weights import T_GRID, donor_weights, entropy, n_eff, parse_temps, t_str
from e11 import bri, get, probs
from e12 import BETA, U_MAX, ctx_logits, shrink, snap, utilities, variant_mode

PAIRS = [('crema', 'S1'), ('crema', 'S2'), ('crema', 'S3'), ('meld', 'F'), ('meld', 'I')]
VARIANTS = ('raw', 'raw_ns')
HERE = Path(__file__).resolve().parent.parent
CODE_FILES = ['e06.py', 'e10.py', 'e11.py', 'e12.py', 'core/weights.py', 'experiments/e12d_temperature.py']


def run(dataset, d, scenario, variant, T, seed, rounds, recs, curve, diag):
    """e12.run with pluggable weights and per-round weight diagnostics (rows appended to diag)."""
    mode = variant_mode(variant)
    if mode != 'raw':
        raise ValueError('E12d covers the unshrunk variants raw and raw_ns only')
    D, MODS, C, clients, dims = get(dataset, scenario, seed, d)
    sub = np.random.default_rng(3000 + seed)
    for c in clients:
        if not len(c['yv']):
            c['states'] = {'own': c['mods']}
        ix = sub.permutation(len(c['y']))[:U_MAX]
        c['ux'] = {m: c['x'][m][ix] for m in MODS}; c['uy'] = c['y'][ix]
    rng = np.random.default_rng(seed)
    K = len(clients)
    zero = lambda: {m: np.zeros((C, dims[m])) for m in MODS}  # noqa: E731
    P = [{s: zero() for s in c['states']} for c in clients]
    has = {m: np.array([m in c['mods'] for c in clients]) for m in MODS}
    best = [dict(val=np.inf, round=0, snap=None) for _ in clients]
    name = f'{variant}_T{t_str(T)}'
    for t in range(1, rounds + 1):
        new = []
        for k, c in enumerate(clients):
            w, _ = D.local_train(P[k]['own'], c['x'], c['y'], c['mods'], rng)
            full = zero(); full.update(w); new.append(full)
        Ut, _ = shrink(utilities(clients, new, has, MODS), mode)
        for i, c in enumerate(clients):
            for s, ctx in c['states'].items():
                src = 'own' if variant.endswith('_ns') else s
                agg = zero()
                for m in ctx:
                    u = Ut[(i, src, m)] if (i, src, m) in Ut else Ut[(i, 'own', m)]
                    a = donor_weights(u, T)
                    kk = int((~np.isnan(u)).sum())
                    if len(c['yv']):
                        diag.append((t, c['id'], s, m, kk, n_eff(a), entropy(a, kk), a is None))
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


# ---------------------------------------------------------------- jobs, manifest, resume
def sha256(path, block=1 << 20):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(block), b''):
            h.update(b)
    return h.hexdigest()


def data_paths(meld):
    return {'crema': str(HERE / 'crema_full_emb.npz'), 'meld': meld}


def config(args, datasets):
    code = {f: sha256(HERE / f) for f in CODE_FILES}
    data = {ds: sha256(p) for ds, p in data_paths(args.meld).items() if ds in datasets}
    cfg = dict(experiment='E12d', protocol=args.protocol, rounds=args.rounds, beta=BETA, u_max=U_MAX,
               code=code, data=data)
    cfg['hash'] = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16]
    return cfg


def job_key(ds, sc, variant, T, seed):
    return f'{ds}_{sc}_{variant}_T{t_str(T)}_s{seed}'


def expand(args):
    pairs = [p for p in PAIRS if (args.dataset in ('all', p[0])) and (args.scenario in ('all', p[1]))]
    if not pairs:
        raise ValueError(f'No valid dataset/scenario pair for {args.dataset}/{args.scenario}')
    variants = args.variants.split(',')
    for v in variants:
        if v not in VARIANTS:
            raise ValueError(f'E12d variant must be one of {VARIANTS}, got {v!r}')
    temps = parse_temps(args.temps)
    jobs = []
    for ds, sc in pairs:
        for v in variants:
            for T in temps:
                if math.isinf(T) and v == 'raw_ns' and not args.smoke and 'raw' in variants:
                    continue          # identical to raw at inf (checked by the tests and the smoke run)
                for seed in range(args.seed0, args.seed0 + args.seeds):
                    jobs.append((ds, sc, v, T, seed))
    keys = [job_key(*j) for j in jobs]
    if len(set(keys)) != len(keys):
        raise ValueError('Duplicate job keys')
    return pairs, jobs


_DATA = {}


def load(ds, meld):
    if ds not in _DATA:
        _DATA[ds] = e06.load('emb') if ds == 'crema' else dict(np.load(meld, allow_pickle=True))
    return _DATA[ds]


def do_job(arg):
    (ds, sc, v, T, seed), rounds, meld, out, cfg_hash = arg
    key = job_key(ds, sc, v, T, seed)
    t0 = time.time(); recs, curve, diag = [], [], []
    run(ds, load(ds, meld), sc, v, T, seed, rounds, recs, curve, diag)
    diag = pd.DataFrame(diag, columns=['round', 'client', 'state', 'mod', 'K', 'n_eff', 'H', 'fallback'])
    diag['round'] = diag['round'].astype('int16'); diag['K'] = diag['K'].astype('int16')
    for c in ('n_eff', 'H'):
        diag[c] = diag[c].astype('float32')
    for c in ('client', 'state', 'mod'):
        diag[c] = diag[c].astype(str).astype('category')
    obj = dict(key=key, cfg_hash=cfg_hash, job=dict(dataset=ds, scenario=sc, variant=v, T=t_str(T), seed=seed),
               recs=recs, curve=curve, diag=diag, seconds=time.time() - t0)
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
    ap.add_argument('--protocol', default='v1', choices=['v1'])
    ap.add_argument('--seeds', type=int, default=5); ap.add_argument('--seed0', type=int, default=0)
    ap.add_argument('--rounds', type=int, default=50)
    ap.add_argument('--variants', default='raw,raw_ns')
    ap.add_argument('--temps', default=','.join(t_str(t) for t in T_GRID))
    ap.add_argument('--meld', default=os.path.join(os.environ.get('KLTN_DATA', '../data'), 'meld_emb.npz'))
    ap.add_argument('--out', default='results_e12d/full')
    ap.add_argument('--jobs', type=int, default=1)
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--smoke', action='store_true', help='keep raw_ns at inf too (consistency check)')
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args(argv)
    pairs, jobs = expand(args)
    cfg = config(args, {p[0] for p in pairs})
    out = Path(args.out); (out / 'jobs').mkdir(parents=True, exist_ok=True)
    todo = [j for j in jobs if not (args.resume and done(out / 'jobs' / f'{job_key(*j)}.pkl', cfg['hash']))]
    try:
        commit = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True, cwd=HERE).stdout.strip()
        dirty = bool(subprocess.run(['git', 'status', '--porcelain', '--', '.'], capture_output=True, text=True,
                                    cwd=HERE).stdout.strip())
    except OSError:
        commit, dirty = 'unknown', None
    manifest = dict(config=cfg, argv=sys.argv, commit=commit, dirty=dirty, python=platform.python_version(),
                    numpy=np.__version__, pandas=pd.__version__, smoke=args.smoke,
                    jobs_expected=[job_key(*j) for j in jobs], jobs_todo=len(todo),
                    temps=[t_str(t) for t in parse_temps(args.temps)], started=time.strftime('%Y-%m-%d %H:%M:%S'))
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=1))
    print(f'{len(jobs)} jobs expected, {len(todo)} to run, cfg {cfg["hash"]}', flush=True)
    if args.dry_run:
        return
    work = [(j, args.rounds, args.meld, str(out), cfg['hash']) for j in todo]
    with Pool(max(1, args.jobs)) as pool:
        for n, (key, sec) in enumerate(pool.imap_unordered(do_job, work), 1):
            print(f'[{n}/{len(work)}] {key} {sec:.0f}s', flush=True)
    finished = [k for k in manifest['jobs_expected'] if done(out / 'jobs' / f'{k}.pkl', cfg['hash'])]
    manifest.update(jobs_finished=len(finished), status='complete' if len(finished) == len(jobs) else 'partial',
                    finished=time.strftime('%Y-%m-%d %H:%M:%S'))
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=1))
    print(manifest['status'], len(finished), '/', len(jobs), flush=True)


if __name__ == '__main__':
    main()
