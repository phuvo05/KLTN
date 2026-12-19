"""E17: controlled label heterogeneity (protocol v2, core.labelskew; preregistration_e17.json).

Stage a: CREMA-D S1/S2, K in {6, 5, 4, 3, 2} training classes per actor, same number of labels per client at
         every K (test keeps all 6 classes).
Stage b: CREMA-D S1/S2 and MELD F/I, Dirichlet delta in {10, 1, .5, .3, .1} label proportions within each
         client, budget 20 (CREMA) / 40 (MELD) labels per client.

Methods (unchanged training code; the loader is rebound inside the worker as in E13/E16):
  local, fedmsplit, yin          e11.run
  base                           experiments.e15.run with fixed_T<T0> (= E14 always = E13 Raw)
  raw_ns                         the same run with own-state utilities for every state (context off; the E15
                                 utility estimate is filtered to the own state, so Ut falls back to own exactly as
                                 E12e context=off / E12d raw_ns; tested bit for bit against E12d raw_ns)
  ent_h0.25, ent_h0.5            experiments.e15.run with the entropy-target temperature kept in E15

Usage (from MER_Full/):
  python -m experiments.e17 --stage a --scenario S2 --levels 2 --seeds 1 --rounds 3 --smoke --out results_e17/smoke_a
  python -m experiments.e17 --stage a --seeds 5 --rounds 50 --resume --jobs 8 --out results_e17/a
  python -m experiments.e17 --stage b --seeds 5 --rounds 50 --resume --jobs 8 --out results_e17/b
"""
import argparse
import hashlib
import json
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

import e11
from core import labelskew as LS
from core import protocol
from experiments import e15 as E15
from experiments.e12d_temperature import load, sha256
from experiments.e12e_factorial import read_tsel

HERE = Path(__file__).resolve().parent.parent
E11_METHODS = ('local', 'fedmsplit', 'yin')
RAW_METHODS = ('base', 'raw_ns', 'ent_h0.25', 'ent_h0.5')
METHODS = E11_METHODS + RAW_METHODS
STAGE_PAIRS = {'a': [('crema', 'S1'), ('crema', 'S2')],
               'b': [('crema', 'S1'), ('crema', 'S2'), ('meld', 'F'), ('meld', 'I')]}
STAGE_LEVELS = {'a': [('K', k) for k in LS.K_LEVELS], 'b': [('d', x) for x in LS.DELTAS]}
CODE_FILES = ['e06.py', 'e10.py', 'e11.py', 'e12.py', 'core/weights.py', 'core/protocol.py', 'core/temperature.py',
              'core/budget.py', 'core/labelskew.py', 'experiments/e12f_crossfit.py', 'experiments/e15.py',
              'experiments/e17.py']


def job_key(ds, sc, level, m, seed):
    return f'{ds}_{sc}_{LS.lv_str(level)}_{m}_s{seed}'


def use_level(level):
    g = LS.make_getter(level)
    protocol.get_v2 = g
    e11.get = g
    return g


def run_raw_ns(ds, d, sc, T0, seed, rounds, recs, curve, diag):
    orig = E15.estimate

    def own_only(*a, **k):
        dd, x = orig(*a, **k)
        return {key: v for key, v in dd.items() if key[0] == 'own'}, x
    E15.estimate = own_only
    try:
        E15.run(ds, d, sc, E15.base_method(T0), T0, seed, rounds, recs, curve, diag)
    finally:
        E15.estimate = orig


def run_one(ds, d, sc, level, m, T0, seed, rounds):
    get = use_level(level)
    recs, curve, diag = [], [], []
    if m in E11_METHODS:
        e11.run(ds, d, sc, m, seed, rounds, recs, curve)
    elif m == 'raw_ns':
        run_raw_ns(ds, d, sc, T0, seed, rounds, recs, curve, diag)
    else:
        spec = E15.base_method(T0) if m == 'base' else m
        E15.run(ds, d, sc, spec, T0, seed, rounds, recs, curve, diag)
    for r in recs:
        r['method'] = m; r['level'] = LS.lv_str(level)
    clients = get(ds, sc, seed, d)[2:4]
    C, clients = clients
    ref = LS.reference(LS._get_v2(ds, sc, seed, d)[3], C)
    split = {c['id']: c['idx'] for c in clients}
    labels = {}
    for c in clients:
        h = LS.hetero(np.concatenate([c['y'], c['yv']]), ref, C)
        labels[c['id']] = dict(n_fit=len(c['y']), n_val=len(c['yv']), n_test=len(c['yt']), H=h['H'], JSD=h['JSD'],
                               coverage=h['coverage'],
                               counts=np.bincount(np.concatenate([c['y'], c['yv']]).astype(int), minlength=C).tolist(),
                               p_dir=c['p_dir'].round(4).tolist() if 'p_dir' in c else None)
    return recs, curve, diag, split, labels, ref.tolist()


def do_job(arg):
    (ds, sc, level, m, seed), T0, rounds, meld, out, cfg_hash = arg
    key = job_key(ds, sc, level, m, seed)
    d = load(ds, meld)
    t0, c0 = time.time(), time.process_time()
    recs, curve, diag, split, labels, ref = run_one(ds, d, sc, level, m, T0, seed, rounds)
    cost = dict(wall=time.time() - t0, cpu=time.process_time() - c0,
                peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    obj = dict(key=key, cfg_hash=cfg_hash, job=dict(dataset=ds, scenario=sc, level=LS.lv_str(level), method=m, T0=T0,
                                                    seed=seed),
               recs=recs, curve=curve, split=split, labels=labels, reference=ref, cost=cost,
               seconds=time.time() - t0)
    path = Path(out) / 'jobs' / f'{key}.pkl'; tmp = path.with_suffix(f'.tmp{os.getpid()}')
    pd.to_pickle(obj, tmp); os.replace(tmp, path)
    return key, obj['seconds']


def done(path, cfg_hash):
    try:
        return pd.read_pickle(path).get('cfg_hash') == cfg_hash
    except Exception:
        return False


def parse_levels(stage, s):
    if not s:
        return STAGE_LEVELS[stage]
    return [('K', int(x)) if stage == 'a' else ('d', float(x)) for x in s.split(',')]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--stage', required=True, choices=['a', 'b'])
    ap.add_argument('--dataset', default='all', choices=['all', 'crema', 'meld'])
    ap.add_argument('--scenario', default='all')
    ap.add_argument('--levels', default=None, help='stage a: K values; stage b: delta values')
    ap.add_argument('--methods', default=','.join(METHODS))
    ap.add_argument('--seeds', type=int, default=5); ap.add_argument('--seed0', type=int, default=0)
    ap.add_argument('--rounds', type=int, default=50)
    ap.add_argument('--tsel', default='results_e12d/full/tsel.csv')
    ap.add_argument('--meld', default=os.path.join(os.environ.get('KLTN_DATA', '../data'), 'meld_emb.npz'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--jobs', type=int, default=1)
    ap.add_argument('--resume', action='store_true'); ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args(argv)
    levels = parse_levels(args.stage, args.levels)
    methods = args.methods.split(',')
    for m in methods:
        if m not in METHODS:
            raise ValueError(m)
    pairs = [p for p in STAGE_PAIRS[args.stage] if args.dataset in ('all', p[0]) and args.scenario in ('all', p[1])]
    temps = read_tsel(args.tsel)
    jobs = [(ds, sc, lv, m, s) for ds, sc in pairs for lv in levels for m in methods
            for s in range(args.seed0, args.seed0 + args.seeds)]
    code = {f: sha256(HERE / f) for f in CODE_FILES}
    data = {ds: sha256(p) for ds, p in {'crema': str(HERE / 'crema_full_emb.npz'), 'meld': args.meld}.items()
            if ds in {p[0] for p in pairs}}
    cfg = dict(experiment='E17', stage=args.stage, protocol='v2', rounds=args.rounds, code=code, data=data,
               temps={f'{a}_{b}': temps[(a, b)] for a, b in pairs}, b_dir=LS.B_DIR)
    cfg['hash'] = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16]
    slow = {'base': 0, 'raw_ns': 0, 'ent_h0.25': 0, 'ent_h0.5': 0}
    jobs.sort(key=lambda j: (j[0] != 'meld', j[1] not in ('F', 'S1'), j[3] not in slow))       # longest first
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
