"""G02 verification and hand-off export (role C of docs/COLAB_GPU_PLAN.md).

Checks for every condition of the mode: complete manifest, SHA-256 of every shard, 100% of the cohort IDs in order and
without duplicates, clean_row agreeing with the index, shape and dtype, NaN/Inf, invalid rows, achieved severity
(SNR error <= 0.1 dB, occluded area, dropped-token rate), clean parity (re-extracted clean vs the clean cache, cosine and
max absolute error on the same IDs) and that the clean caches were not modified. Noisy conditions also report their
cosine to the clean cache (descriptive only: no severity is selected on scores).
Writes <run>/verify_report.json and handoff/<run_id>/ (manifest.json, checksums.sha256, jobs.csv, failures.csv,
environment.txt, verify_report.json, README.md). Shards are not copied into the hand-off; it references them.
Usage: python colab/verify.py --config colab/gpu_config.json --dataset crema --mode pilot
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from colab import common as C  # noqa: E402
from colab import corrupt as K  # noqa: E402

COS_MIN = 0.999
SNR_TOL = 0.1


def cosine(a, b):
    a = a.reshape(len(a), -1).astype(np.float64); b = b.reshape(len(b), -1).astype(np.float64)
    na, nb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    with np.errstate(invalid='ignore', divide='ignore'):
        return (a * b).sum(1) / (na * nb), (na == 0) | (nb == 0)


def read_condition(cdir):
    man = C.read_json(Path(cdir) / 'manifest.json')
    if man is None:
        return None, None, ['manifest missing']
    errs, parts = [], []
    for part in sorted(man['shards']):
        e = man['shards'][part]; p = Path(cdir) / part
        if not p.exists():
            errs.append(f'{part}: file missing'); continue
        if C.sha256_file(p) != e['sha256']:
            errs.append(f'{part}: sha256 mismatch'); continue
        with np.load(p, allow_pickle=False) as z:
            parts.append({k: z[k] for k in z.files})
    if not parts:
        return man, None, errs + ['no readable shard']
    data = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    return man, data, errs


def check_condition(cfg, dataset, cond, root, rows, clean):
    mod, kind, sev = cond
    cdir = C.cond_dir(root, dataset, mod, kind, sev, int(cfg['seed']))
    rep = dict(condition=K.condition_name(*cond), dir=str(cdir.relative_to(root)))
    man, d, errs = read_condition(cdir)
    if d is None:
        rep.update(status='FAIL', errors=errs); return rep, man
    shape, dtype = C.FEATURE[dataset][mod][1], C.FEATURE[dataset][mod][2]
    ids = d['sample_id'].astype(str)
    if not man.get('complete'):
        errs.append('manifest not complete')
    if len(ids) != len(rows) or not (ids == rows.sample_id.to_numpy().astype(str)).all():
        errs.append(f'IDs differ from the cohort ({len(ids)} vs {len(rows)})')
    if len(set(ids)) != len(ids):
        errs.append('duplicate sample_id')
    if len(ids) == len(rows) and not (d['clean_row'] == rows.clean_row.to_numpy()).all():
        errs.append('clean_row disagrees with the index')
    if d['x'].shape[1:] != tuple(shape) or d['x'].dtype != np.dtype(dtype):
        errs.append(f'shape/dtype {d["x"].shape[1:]} {d["x"].dtype}')
    x = d['x'].astype(np.float32)
    finite = np.isfinite(x.reshape(len(x), -1)).all(1)
    rep.update(n=len(ids), n_valid=int(d['valid'].sum()), n_nonfinite=int((~finite).sum()),
               n_invalid=int((~d['valid']).sum()))
    if rep['n_nonfinite']:
        errs.append(f'{rep["n_nonfinite"]} non-finite rows')
    if rep['n_invalid']:
        errs.append(f'{rep["n_invalid"]} invalid rows (listed in failures.csv)')
    if kind == 'awgn':
        snr = d['info_snr_db']; sil = d['info_silent']
        err = np.abs(snr[~sil] - sev)
        rep.update(snr_max_abs_err=float(err.max()) if err.size else None, silent_rate=float(sil.mean()))
        if err.size and err.max() > SNR_TOL:
            errs.append(f'SNR error {err.max():.3f} dB > {SNR_TOL}')
    if kind == 'occlude':
        rep.update(area_mean=float(np.nanmean(d['info_area'])), area_min=float(np.nanmin(d['info_area'])),
                   area_max=float(np.nanmax(d['info_area'])))
        if abs(rep['area_mean'] - sev) > 0.01:
            errs.append(f'occluded area {rep["area_mean"]:.4f} vs {sev}')
    if kind == 'drop':
        nc, nd = d['info_n_content'], d['info_n_dropped']
        rate = np.where(nc > 0, nd / np.maximum(nc, 1), np.nan)
        rep.update(drop_rate_mean=float(np.nanmean(rate)), drop_rate_total=float(nd.sum() / max(nc.sum(), 1)),
                   n_no_content=int((nc == 0).sum()))
    # comparison with the clean cache on the same rows
    ref = clean[mod][d['clean_row']].astype(np.float32)
    cos, zero = cosine(x, ref)
    rep.update(cos_to_clean_mean=float(np.nanmean(cos[~zero])) if (~zero).any() else None,
               cos_to_clean_min=float(np.nanmin(cos[~zero])) if (~zero).any() else None,
               max_abs_err_to_clean=float(np.abs(x - ref).max()), n_zero_vectors=int(zero.sum()))
    if dataset == 'crema' and mod == 'a':           # the pooled feature the loaders actually use
        pc, _ = cosine(x[:, 1:].mean(1), ref[:, 1:].mean(1))
        rep['cos_pooled_min'] = float(np.nanmin(pc))
    if kind == 'none':
        rep['clean_parity'] = 'PASS' if (rep['cos_to_clean_min'] or 0) >= COS_MIN and not zero.any() else 'FAIL'
        if rep['clean_parity'] == 'FAIL':
            errs.append(f'clean parity: min cosine {rep["cos_to_clean_min"]} < {COS_MIN}')
    rep.update(status='PASS' if not errs else 'FAIL', errors=errs)
    return rep, man


def load_clean(cfg, dataset):
    if dataset == 'crema':
        with np.load(cfg['paths']['crema_clean'], allow_pickle=False) as z:
            return {'a': z['a_layers'], 'v': z['b']}
    with np.load(cfg['paths']['meld_clean'], allow_pickle=True) as z:
        return {m: z[m] for m in ('t', 'a', 'v')}


def export_handoff(cfg, root, rid, report, manifests, mode, dataset):
    out = Path(cfg['paths']['handoff']) / rid
    out.mkdir(parents=True, exist_ok=True)
    lines = []
    for cname, man in manifests.items():
        if man is None:
            continue
        rel = Path(report['conditions'][cname]['dir'])
        for part, e in sorted(man['shards'].items()):
            lines.append(f'{e["sha256"]}  {(rel / part).as_posix()}')
    prev = (out / 'checksums.sha256').read_text().splitlines() if (out / 'checksums.sha256').exists() else []
    keep = [ln for ln in prev if not ln.split('  ', 1)[1].startswith(f'{dataset}/')]
    (out / 'checksums.sha256').write_text('\n'.join(sorted(keep + lines)) + '\n')
    allman = C.read_json(out / 'manifest.json', {}) or {}
    allman[dataset] = {c: dict(dir=report['conditions'][c]['dir'], key=m['key'], complete=m.get('complete'),
                               n_shards=len(m['shards'])) for c, m in manifests.items() if m}
    C.write_json(out / 'manifest.json', allman)
    allrep = C.read_json(out / 'verify_report.json', {}) or {}
    allrep[dataset] = report
    C.write_json(out / 'verify_report.json', allrep)
    for f in ('jobs.csv', 'failures.csv'):
        if (root / f).exists():
            shutil.copyfile(root / f, out / f)
    if not (out / 'failures.csv').exists():
        pd.DataFrame(columns=['dataset', 'condition', 'part', 'sample_id', 'reason']).to_csv(out / 'failures.csv', index=False)
    env = C.read_json(root / 'environment.json', {})
    (out / 'environment.txt').write_text('\n'.join(f'{k}: {v}' for k, v in sorted(env.items())) + '\n')
    status = {d: r['status'] for d, r in allrep.items()}
    (out / 'README.md').write_text(
        f'# G02 hand-off {rid}\n\nMode: {mode}. Status per dataset: {json.dumps(status)}.\n\n'
        f'Shards live under `runs/{rid}/` (paths in `checksums.sha256` are relative to it; check with '
        f'`cd runs/{rid} && sha256sum -c ../../handoff/{rid}/checksums.sha256`).\n'
        'Each shard holds sample_id, clean_row, x (only the corrupted modality), valid and info_* arrays; load with\n'
        '`experiments/load_corruption.py` on the local machine (never overwrite the clean caches).\n\n'
        f'Resume: `python colab/extract.py --config colab/gpu_config.json --dataset {dataset} --mode {mode} --resume`\n',
        encoding='utf-8')
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True); ap.add_argument('--dataset', choices=C.DATASETS, required=True)
    ap.add_argument('--mode', choices=('pilot', 'priority', 'full'), required=True)
    ap.add_argument('--set', action='append', default=[])
    a = ap.parse_args()
    cfg = C.load_config(a.config, a.set)
    root, rid = C.run_dir(cfg, a.dataset, a.mode)
    rows, cohort_name = C.cohort(cfg, a.dataset, a.mode)
    clean = load_clean(cfg, a.dataset)
    idx = C.read_json(C.index_path(cfg, a.dataset).with_name(f'{a.dataset}_index.json'), {})
    key = 'crema_clean' if a.dataset == 'crema' else 'meld_clean'
    clean_sha = C.sha256_file(cfg['paths'][key])
    reports, mans = {}, {}
    for cond in C.conditions_for(cfg, a.dataset, a.mode):
        r, m = check_condition(cfg, a.dataset, cond, root, rows, clean)
        reports[r['condition']] = r; mans[r['condition']] = m
        print(r['status'], r['condition'], {k: v for k, v in r.items() if k not in ('condition', 'dir', 'status')}, flush=True)
    problems = [f'{c}: {e}' for c, r in reports.items() for e in r['errors']]
    if idx.get('clean_cache_sha256') and idx['clean_cache_sha256'] != clean_sha:
        problems.append('clean cache SHA-256 changed since the index was built')
    if idx.get('status') != 'PASS':
        problems.append('index status is not PASS')
    report = dict(run_id=rid, dataset=a.dataset, mode=a.mode, cohort=cohort_name, n_samples=len(rows), time=C.now(),
                  git_sha=C.git_sha(), code_hash=C.code_hash(), clean_cache_sha256=clean_sha,
                  status='VERIFIED' if not problems else 'FAIL', problems=problems, conditions=reports)
    C.write_json(root / f'verify_report_{a.dataset}.json', report)
    out = export_handoff(cfg, root, rid, report, mans, a.mode, a.dataset)
    print(report['status'], len(problems), 'problems; hand-off', out)
    sys.exit(0 if not problems else 1)


if __name__ == '__main__':
    main()
