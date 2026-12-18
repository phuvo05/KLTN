"""Runtime and storage estimate for priority/full from a measured pilot (jobs.csv of the pilot run).

Per modality: decode cost per sample (shared by all conditions of a shard) and encode+corrupt cost per sample and
condition are taken from the pilot; bytes per sample from the pilot shards. ETA = N * (decode + n_conditions * encode)
+ staging minutes (given). Only measured quantities are used; the device of the measurement is printed with it.
Usage: python colab/estimate.py --config colab/gpu_config.json --dataset crema [--staging-min 10] [--json out.json]
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from colab import common as C  # noqa: E402


def estimate(cfg, dataset, staging_min=0.0):
    root, rid = C.run_dir(cfg, dataset, 'pilot')
    jobs = pd.read_csv(root / 'jobs.csv')
    jobs = jobs[(jobs.dataset == dataset) & (jobs.done_now > 0)]
    if jobs.empty:
        raise SystemExit(f'no measured pilot jobs in {root}/jobs.csv')
    jobs = jobs.assign(mod=jobs.condition.str.split('/').str[0])
    n_all = len(C.eligible(C.read_index(cfg, dataset)))
    n_test = int((C.eligible(C.read_index(cfg, dataset)).split != 'train').sum())
    out = dict(dataset=dataset, pilot_run=rid, device=sorted(jobs.device.astype(str).unique()), n_all=n_all,
               n_test_only=n_test, modes={})
    per_mod = {}
    for m, g in jobs.groupby('mod'):
        dec = g.decode_seconds.sum() / g.done_now.iloc[0]                    # decode once per sample
        enc = ((g.seconds - g.decode_seconds) / g.done_now).mean()           # per sample and condition
        bps = (g.bytes / g.done_now).mean()
        per_mod[m] = dict(decode_s_per_sample=round(dec, 4), encode_s_per_sample_condition=round(enc, 4),
                          bytes_per_sample=round(bps, 1), peak_gpu_gb=g.peak_gpu_gb.max())
    out['per_modality'] = per_mod
    for mode in ('priority', 'full'):
        conds = C.conditions_for(cfg, dataset, mode)
        for cohort, n in (('all', n_all), ('test_only', n_test)):
            tot_s, tot_b, rows = 0.0, 0.0, {}
            for m in sorted({c[0] for c in conds}):
                k = sum(c[0] == m for c in conds)
                if m not in per_mod:
                    rows[m] = 'not measured in pilot'; continue
                p = per_mod[m]
                s = n * (p['decode_s_per_sample'] + k * p['encode_s_per_sample_condition'])
                b = n * k * p['bytes_per_sample']
                rows[m] = dict(conditions=k, hours=round(s / 3600, 2), gb=round(b / 2**30, 3))
                tot_s += s; tot_b += b
            out['modes'][f'{mode}/{cohort}'] = dict(per_modality=rows, hours=round(tot_s / 3600 + staging_min / 60, 2),
                                                    gb=round(tot_b / 2**30, 3), n_samples=n, n_conditions=len(conds))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True); ap.add_argument('--dataset', choices=C.DATASETS, required=True)
    ap.add_argument('--staging-min', type=float, default=0.0); ap.add_argument('--json')
    ap.add_argument('--set', action='append', default=[])
    a = ap.parse_args()
    cfg = C.load_config(a.config, a.set)
    e = estimate(cfg, a.dataset, a.staging_min)
    print(json.dumps(e, indent=1, default=str))
    if a.json:
        C.write_json(a.json, e)


if __name__ == '__main__':
    main()
