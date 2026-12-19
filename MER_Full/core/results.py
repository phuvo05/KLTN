"""Loading job outputs written by the experiments/ runners, with the checks of docs/EXPERIMENT_PLAN.md section 8."""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


def load_jobs(runs):
    """Jobs listed in manifest.json whose config hash matches. Returns (manifest, jobs, missing keys)."""
    runs = Path(runs)
    man = json.loads((runs / 'manifest.json').read_text())
    jobs, seen = [], set()
    for key in man['jobs_expected']:
        f = runs / 'jobs' / f'{key}.pkl'
        if not f.exists():
            continue
        o = pd.read_pickle(f)
        if o['cfg_hash'] != man['config']['hash']:
            raise ValueError(f'{f.name}: config hash differs from manifest')
        if o['key'] in seen:
            raise ValueError(f'duplicate job {o["key"]}')
        seen.add(o['key']); jobs.append(o)
    return man, jobs, sorted(set(man['jobs_expected']) - seen)


def invalid_probabilities(recs):
    bad = 0
    for r in recs:
        for pv, pt in r['es'].values():
            for p in (pv, pt):
                if not (np.isfinite(p).all() and (p >= 0).all() and np.allclose(p.sum(1), 1, atol=1e-6)):
                    bad += 1
    return bad


def index(recs):
    by = defaultdict(dict)
    for r in recs:
        k = (r['dataset'], r['scenario'], r['seed'], r['client'])
        if r['method'] in by[k]:
            raise ValueError(f'duplicate record {k} {r["method"]}')
        by[k][r['method']] = r
    return by


def e11_records(path, methods=('local',)):
    out = defaultdict(dict)
    for f in sorted(Path(path).glob('*_*.pkl')):
        for r in pd.read_pickle(f):
            if r['method'] in methods:
                out[(r['dataset'], r['scenario'], r['seed'], r['client'])][r['method']] = r
    return out
