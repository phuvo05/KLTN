"""E13 stage 1: protocol-v2 base predictions for the mixing study.

Re-runs on the v2 split (core.protocol.get_v2; same clients/split/test as v1, standardisation fitted on fitting
samples of modality holders only) the E11 methods local, fedavg, fedmsplit, yin, ours (e11.run, unchanged) and the
E12d variants raw and raw_ns (experiments.e12d_temperature.run, unchanged) at the finite T selected on v1 validation
in E12d (T is not re-tuned on v2; it was chosen without test data). The loaders are swapped by rebinding the module
global 'get' inside the worker process, so the training code itself is exactly the code verified in E11/E12d.
Each job keeps the validation and test probabilities of every state at the validation-early-stopped checkpoint
(the cache that experiments/analyze_e13.py post-processes) plus the sample indices of the split.

Usage (from MER_Full/):
  python -m experiments.e13_mixing --dataset crema --scenario S1 --seeds 1 --rounds 3 --smoke --T .003 --out results_e13/smoke
  python -m experiments.e13_mixing --dataset all --scenario all --seeds 5 --rounds 50 --resume --jobs 8 \
      --tsel results_e12d/full/tsel.csv --out results_e13/base
"""
import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

import e11
from core import protocol
from experiments import e12d_temperature as D12
from experiments.e12d_temperature import PAIRS, load, sha256
from experiments.e12e_factorial import read_tsel

HERE = Path(__file__).resolve().parent.parent
E11_METHODS = ('local', 'fedavg', 'fedmsplit', 'yin', 'ours')
METHODS = E11_METHODS + ('raw', 'raw_ns')
CODE_FILES = ['e06.py', 'e10.py', 'e11.py', 'e12.py', 'core/weights.py', 'core/protocol.py',
              'experiments/e12d_temperature.py', 'experiments/e13_mixing.py']


def use_v2():
    e11.get = protocol.get_v2
    D12.get = protocol.get_v2


def job_key(ds, sc, m, seed):
    return f'{ds}_{sc}_{m}_s{seed}'


def do_job(arg):
    (ds, sc, m, seed), T, rounds, meld, out, cfg_hash = arg
    use_v2()
    key = job_key(ds, sc, m, seed)
    t0 = time.time(); recs, curve = [], []
    protocol.STATS_LOG.clear()
    d = load(ds, meld)
    if m in E11_METHODS:
        e11.run(ds, d, sc, m, seed, rounds, recs, curve)
    else:
        D12.run(ds, d, sc, m, T, seed, rounds, recs, curve, [])
        for r in recs:
            r['method'] = m
    split = {c['id']: c['idx'] for c in protocol.get_v2(ds, sc, seed, d)[3]}
    obj = dict(key=key, cfg_hash=cfg_hash, job=dict(dataset=ds, scenario=sc, method=m, T=T, seed=seed), recs=recs,
               curve=curve, split=split, stats=list(protocol.STATS_LOG), seconds=time.time() - t0)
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
    ap.add_argument('--methods', default=','.join(METHODS))
    ap.add_argument('--seeds', type=int, default=5); ap.add_argument('--seed0', type=int, default=0)
    ap.add_argument('--rounds', type=int, default=50)
    ap.add_argument('--tsel', default='results_e12d/full/tsel.csv')
    ap.add_argument('--T', type=float, default=None, help='smoke only')
    ap.add_argument('--meld', default=os.path.join(os.environ.get('KLTN_DATA', '../data'), 'meld_emb.npz'))
    ap.add_argument('--out', default='results_e13/base')
    ap.add_argument('--jobs', type=int, default=1)
    ap.add_argument('--resume', action='store_true'); ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args(argv)
    methods = args.methods.split(',')
    for m in methods:
        if m not in METHODS:
            raise ValueError(m)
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
    cfg = dict(experiment='E13-base', protocol='v2', rounds=args.rounds, code=code, data=data,
               temps={f'{a}_{b}': temps[(a, b)] for a, b in pairs})
    cfg['hash'] = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16]
    jobs = [(ds, sc, m, s) for ds, sc in pairs for m in methods for s in range(args.seed0, args.seed0 + args.seeds)]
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
