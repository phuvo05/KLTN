"""E16: label scarcity (protocol v2, core.budget).

Stage a: the same budget B in {5, 10, 20, 40} labelled training samples (fitting + validation) for every client.
Stage b: mixed budgets per client (core.budget.assign_tiers: 50% draw 5..10, 30% 20, 20% full; saved per seed).
Budget 'full' is protocol v2 itself, so its runs are the existing E13 (local, fedmsplit, yin) and E15 (fixed_T<T0>,
ent_h*) jobs; they are not re-run (tests check that the budget getter returns v2 unchanged at 'full').

Methods (unchanged training code, the loader is rebound inside the worker exactly as in E13):
  local, fedmsplit, yin          e11.run
  base                           experiments.e15.run with fixed_T<T0> (= E14 always = E13 Raw, T0 from E12d)
  ent_h0.25, ent_h0.5            experiments.e15.run with the entropy-target temperature kept in E15
The locked method is Raw + sample_shrink + ent with h chosen cross-client (analysis); 'base' is the E14 control.

Usage (from MER_Full/):
  python -m experiments.e16 --stage a --dataset crema --scenario S1 --budgets 5 --seeds 1 --rounds 3 --smoke --out results_e16/smoke_a
  python -m experiments.e16 --stage a --seeds 5 --rounds 50 --resume --jobs 8 --out results_e16/a
  python -m experiments.e16 --stage b --seeds 5 --rounds 50 --resume --jobs 8 --out results_e16/b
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
from core import budget as BU
from core import protocol
from experiments import e15 as E15
from experiments.e12d_temperature import PAIRS, load, sha256
from experiments.e12e_factorial import read_tsel

HERE = Path(__file__).resolve().parent.parent
E11_METHODS = ('local', 'fedmsplit', 'yin')
RAW_METHODS = ('base', 'ent_h0.25', 'ent_h0.5')
METHODS = E11_METHODS + RAW_METHODS
STAGE_BUDGETS = {'a': (5, 10, 20, 40), 'b': ('tiers',)}
CODE_FILES = ['e06.py', 'e10.py', 'e11.py', 'e12.py', 'core/weights.py', 'core/protocol.py', 'core/temperature.py',
              'core/budget.py', 'experiments/e12f_crossfit.py', 'experiments/e15.py', 'experiments/e16.py']


def bkey(b):
    return 'tiers' if b == 'tiers' else BU.b_str(b)


def job_key(ds, sc, b, m, seed):
    return f'{ds}_{sc}_b{bkey(b)}_{m}_s{seed}'


def use_budget(b):
    g = BU.make_getter(b)
    protocol.get_v2 = g
    e11.get = g
    return g


def run_one(ds, d, sc, b, m, T0, seed, rounds):
    get = use_budget(b)
    recs, curve, diag = [], [], []
    if m in E11_METHODS:
        e11.run(ds, d, sc, m, seed, rounds, recs, curve)
    else:
        spec = E15.base_method(T0) if m == 'base' else m
        E15.run(ds, d, sc, spec, T0, seed, rounds, recs, curve, diag)
        for r in recs:
            r['method'] = m
    clients = get(ds, sc, seed, d)[3]
    split = {c['id']: c['idx'] for c in clients}
    labels = {c['id']: dict(n_fit=len(c['y']), n_val=len(c['yv'])) for c in clients}
    for r in recs:
        r['budget'] = bkey(b)
    tiers = None
    if b == 'tiers':
        bud, tier = BU.assign_tiers([c['id'] for c in clients], seed)
        tiers = {cid: dict(budget=BU.b_str(bud[cid]), tier=tier[cid]) for cid in bud}
    return recs, curve, diag, split, labels, tiers


def do_job(arg):
    (ds, sc, b, m, seed), T0, rounds, meld, out, cfg_hash = arg
    key = job_key(ds, sc, b, m, seed)
    d = load(ds, meld)
    t0, c0 = time.time(), time.process_time()
    recs, curve, diag, split, labels, tiers = run_one(ds, d, sc, b, m, T0, seed, rounds)
    cost = dict(wall=time.time() - t0, cpu=time.process_time() - c0,
                peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    obj = dict(key=key, cfg_hash=cfg_hash, job=dict(dataset=ds, scenario=sc, budget=bkey(b), method=m, T0=T0,
                                                    seed=seed),
               recs=recs, curve=curve, split=split, labels=labels, tiers=tiers, cost=cost, seconds=time.time() - t0)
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
    ap.add_argument('--stage', required=True, choices=['a', 'b'])
    ap.add_argument('--dataset', default='all', choices=['all', 'crema', 'meld'])
    ap.add_argument('--scenario', default='all')
    ap.add_argument('--budgets', default=None, help='stage a only; default 5,10,20,40')
    ap.add_argument('--methods', default=','.join(METHODS))
    ap.add_argument('--seeds', type=int, default=5); ap.add_argument('--seed0', type=int, default=0)
    ap.add_argument('--rounds', type=int, default=50)
    ap.add_argument('--tsel', default='results_e12d/full/tsel.csv')
    ap.add_argument('--meld', default=os.path.join(os.environ.get('KLTN_DATA', '../data'), 'meld_emb.npz'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--jobs', type=int, default=1)
    ap.add_argument('--resume', action='store_true'); ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args(argv)
    budgets = STAGE_BUDGETS[args.stage]
    if args.budgets:
        if args.stage != 'a':
            raise ValueError('--budgets is for stage a')
        budgets = tuple(int(x) for x in args.budgets.split(','))
    methods = args.methods.split(',')
    for m in methods:
        if m not in METHODS:
            raise ValueError(m)
    pairs = [p for p in PAIRS if (args.dataset in ('all', p[0])) and (args.scenario in ('all', p[1]))]
    temps = read_tsel(args.tsel)
    jobs = [(ds, sc, b, m, s) for ds, sc in pairs for b in budgets for m in methods
            for s in range(args.seed0, args.seed0 + args.seeds)]
    code = {f: sha256(HERE / f) for f in CODE_FILES}
    data = {ds: sha256(p) for ds, p in {'crema': str(HERE / 'crema_full_emb.npz'), 'meld': args.meld}.items()
            if ds in {p[0] for p in pairs}}
    cfg = dict(experiment='E16', stage=args.stage, protocol='v2', rounds=args.rounds, code=code, data=data,
               temps={f'{a}_{b}': temps[(a, b)] for a, b in pairs}, val_frac=BU.VAL_FRAC)
    cfg['hash'] = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16]
    jobs.sort(key=lambda j: (j[0] != 'meld', j[1] != 'F', str(j[2]) != 'tiers', -(j[2] if isinstance(j[2], int)
                                                                                     else 0)))   # longest first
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
