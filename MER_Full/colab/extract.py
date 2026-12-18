"""G02 extraction: corrupt one modality of the raw clip, re-encode it with the frozen encoder, write shards.

Modes: pilot (fixed 32 IDs, clean + audio 10 dB + blur sigma 2 + 20% token drop), priority (the early package of the
plan), full (every single-modality condition of the grid, plus a clean re-extraction control).
Output: <runs>/<run_id>[_pilot]/<dataset>/<mod>/<kind>/<severity>/seed_<s>/part_00000.npz with sample_id (unicode),
clean_row (int64), x (feature of the corrupted modality only, clean dtype), valid (bool) and per-sample info_* arrays;
manifest.json per condition lists every published shard with its SHA-256. Resume: a shard is skipped only when it is
in the manifest and its file, size, SHA-256 and ID list all match; everything else is (re)computed.
Order: audio -> video -> text, one encoder in memory at a time, each shard decoded once for all its conditions.
Budgets (max_minutes, max_output_gb) are checked after every shard; the run stops cleanly with status PARTIAL.
Usage: python colab/extract.py --config colab/gpu_config.json --dataset crema --mode pilot --resume
"""
import argparse
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from colab import common as C  # noqa: E402
from colab import corrupt as K  # noqa: E402

PREPROCESS = {
    'a': 'ffmpeg mono 16 kHz f32 {crop}; corruption on waveform; per-clip (x-mean)/(std+1e-7); wav2vec2 time-mean {pool}',
    'v': 'ffmpeg fps=5 scale 256 (increase) crop 224 rgb24 {crop}; corruption on [0,1] frames; ImageNet norm; '
         'ResNet18 IMAGENET1K_V1 fc=Identity; frame mean',
    't': 'roberta-base tokenizer truncation 128; drop after tokenisation; attention-masked mean of last layer',
}


def preprocess(dataset, mod):
    crop = 'first 20 s' if dataset == 'meld' else 'whole clip'
    pool = '13 layers float16' if dataset == 'crema' else 'mean layers 1..12'
    return PREPROCESS[mod].format(crop=crop, pool=pool)


def cond_key(cfg, dataset, mod, kind, sev, ids_sha, revision, cohort_name, ffmpeg=None):
    shape, dtype = C.FEATURE[dataset][mod][1], C.FEATURE[dataset][mod][2]
    return dict(dataset=dataset, modality=mod, kind=kind, severity=sev, seed=int(cfg['seed']), cohort=cohort_name,
                ffmpeg=None if mod == 't' else ffmpeg,
                ids_sha256=ids_sha, shard_size=int(cfg['shard_size']), code_hash=C.code_hash(),
                encoder_revision=revision, preprocessing=preprocess(dataset, mod), dtype=np.dtype(dtype).name,
                shape=list(shape), precision=cfg.get('precision', 'fp32'))


def corrupt_and_encode(enc, dataset, mod, kind, sev, seed, rows, inputs, texts=None):
    """rows: index rows of the shard; inputs: decoded clean inputs (None = decode failure).
    Returns x, valid, info dict of per-sample arrays."""
    n = len(rows)
    shape, dtype = C.FEATURE[dataset][mod][1], C.FEATURE[dataset][mod][2]
    x = np.zeros((n, *shape), dtype); valid = np.zeros(n, bool)
    if mod == 'a':
        info = dict(info_snr_db=np.full(n, np.nan, np.float32), info_silent=np.zeros(n, bool),
                    info_n_samples=np.zeros(n, np.int64))
        for i, (sid, wav) in enumerate(zip(rows.sample_id, inputs)):
            if wav is None:
                continue
            info['info_n_samples'][i] = len(wav)
            if kind == 'awgn':
                wav, snr, silent = K.awgn(wav, sev, K.rng_for(dataset, sid, kind, seed))
                info['info_snr_db'][i] = snr; info['info_silent'][i] = silent
            x[i] = enc.audio(wav, dataset); valid[i] = np.isfinite(x[i].astype(np.float32)).all()
    elif mod == 'v':
        info = dict(info_n_frames=np.zeros(n, np.int64), info_area=np.full(n, np.nan, np.float32))
        for i, (sid, img) in enumerate(zip(rows.sample_id, inputs)):
            if img is None:
                continue
            info['info_n_frames'][i] = len(img)
            f = enc.to_device_frames(img)
            if kind == 'blur':
                f = K.blur(f, sev)
            elif kind == 'occlude':
                f, area = K.occlude(f, sev, K.rng_for(dataset, sid, kind, seed)); info['info_area'][i] = area
            elif kind == 'bright':
                f = K.brightness(f, sev)
            x[i] = enc.video(f); valid[i] = np.isfinite(x[i]).all()
    else:
        ids, special = inputs
        info = dict(info_n_content=np.zeros(n, np.int64), info_n_dropped=np.zeros(n, np.int64))
        kept = []
        for i, sid in enumerate(rows.sample_id):
            if kind == 'drop':
                k_ids, nc, nd = K.drop_tokens(ids[i], special[i], sev, K.rng_for(dataset, sid, kind, seed))
            else:
                k_ids, nc, nd = ids[i], int((~special[i]).sum()), 0
            kept.append(k_ids); info['info_n_content'][i] = nc; info['info_n_dropped'][i] = nd
        x[:] = enc.text(kept); valid[:] = np.isfinite(x).all(1)
    return x, valid, info


def decode_shard(cfg, enc, dataset, mod, rows, pool):
    if mod == 't':
        return enc.tokenize(C.meld_texts(cfg, rows))
    paths = [C.source_path(cfg, dataset, r) for r in rows.source_relpath]
    return list(pool.map(lambda p: C.decode_one(dataset, mod, p), paths))


def update_jobs(path, rec):
    path = Path(path)
    df = pd.read_csv(path) if path.exists() else pd.DataFrame()
    if len(df):
        df = df[~((df.dataset == rec['dataset']) & (df.condition == rec['condition']) & (df.run_id == rec['run_id']))]
    df = pd.concat([df, pd.DataFrame([rec])], ignore_index=True)
    tmp = path.with_name(path.name + '.tmp'); df.to_csv(tmp, index=False); tmp.replace(path)


def run(cfg, dataset, mode, resume=True, encoders=None, stop_after=None, log=print):
    """Returns a summary dict. `encoders` can be injected (tests); `stop_after` = number of published shards after which
    to stop (simulated disconnection)."""
    from concurrent.futures import ThreadPoolExecutor
    t0 = time.time()
    ffmpeg = C.check_ffmpeg(cfg)
    root, rid = C.run_dir(cfg, dataset, mode)
    rows_all, cohort_name = C.cohort(cfg, dataset, mode)
    conds = C.conditions_for(cfg, dataset, mode)
    seed = int(cfg['seed']); ss = int(cfg['shard_size'])
    ids_sha = C.sha256_ids(rows_all.sample_id)
    shards = [rows_all.iloc[s:s + ss].reset_index(drop=True) for s in range(0, len(rows_all), ss)]
    enc = encoders or C.Encoders(cfg)
    work = Path(cfg['paths']['work']) / rid
    jobs_csv = root / 'jobs.csv'; fail_rows = []
    published = 0; status = 'COMPLETE'; stop_reason = ''
    max_min = cfg.get('max_minutes'); max_gb = cfg.get('max_output_gb')
    C.write_json(root / 'environment.json', C.environment())
    log(f'{dataset} {mode}: run {rid}, {len(rows_all)} samples ({cohort_name}), {len(shards)} shards, '
        f'{len(conds)} conditions, device {getattr(enc, "dev", "?")}')
    by_mod = {m: [c for c in conds if c[0] == m] for m in ('a', 'v', 't')}
    with ThreadPoolExecutor(int(cfg.get('decode_workers', 4))) as pool:
        for mod in ('a', 'v', 't'):
            mconds = by_mod[mod]
            if not mconds or status != 'COMPLETE':
                continue
            enc.load(mod)
            rev = enc.revision
            state = {}
            for c in mconds:
                cd = C.cond_dir(root, dataset, *c, seed)
                key = cond_key(cfg, dataset, *c, ids_sha, rev, cohort_name, ffmpeg)
                man = C.read_json(cd / 'manifest.json')
                if man is not None and man['key'] != key:
                    raise RuntimeError(f'{cd}: existing manifest has a different key (code, encoder, cohort or '
                                       f'preprocessing changed). Use a new run_id; shards of another run are never '
                                       f'overwritten.\nold={man["key"]}\nnew={key}')
                if man is None or not resume:
                    man = dict(key=key, condition=K.condition_name(*c), created=C.now(), shards={}, complete=False)
                state[c] = dict(dir=cd, man=man, done=0, skipped=0, failed=0, sec=0.0, dec=0.0, bytes=0)
            for k, rows in enumerate(shards):
                part = f'part_{k:05d}.npz'
                todo = []
                for c in mconds:
                    st = state[c]; e = st['man']['shards'].get(part)
                    if resume and e and C.shard_ok(e, st['dir'], list(rows.sample_id)):
                        st['skipped'] += len(rows); st['bytes'] += e['bytes']
                    else:
                        todo.append(c)
                if not todo:
                    continue
                td = time.time()
                inputs = decode_shard(cfg, enc, dataset, mod, rows, pool)
                dec_s = time.time() - td
                for c in todo:
                    st = state[c]
                    te = time.time()
                    try:
                        x, valid, info = corrupt_and_encode(enc, dataset, mod, c[1], c[2], seed, rows, inputs)
                    except Exception:  # noqa: BLE001
                        st['failed'] += len(rows)
                        fail_rows.append(dict(dataset=dataset, condition=K.condition_name(*c), part=part,
                                              sample_id='*', reason=traceback.format_exc(limit=2)))
                        log(f'FAILED {K.condition_name(*c)} {part}'); continue
                    arrays = dict(sample_id=rows.sample_id.to_numpy().astype(str), clean_row=rows.clean_row.to_numpy(np.int64),
                                  x=x, valid=valid, **info)
                    digest, size = C.publish_shard(arrays, st['dir'] / part, work)
                    sec = time.time() - te + dec_s / len(todo)
                    st['man']['shards'][part] = dict(file=part, n=len(rows), sha256=digest, bytes=size, seconds=round(sec, 3),
                                                     decode_seconds=round(dec_s / len(todo), 3), n_valid=int(valid.sum()),
                                                     ids_sha256=C.sha256_ids(rows.sample_id), time=C.now())
                    C.write_json(st['dir'] / 'manifest.json', st['man'])
                    st['done'] += len(rows); st['sec'] += sec; st['dec'] += dec_s / len(todo); st['bytes'] += size
                    for sid in rows.sample_id[~valid]:
                        fail_rows.append(dict(dataset=dataset, condition=K.condition_name(*c), part=part, sample_id=sid,
                                              reason='decode failed or non-finite feature'))
                published += 1
                out_gb = sum(s['bytes'] for s in state.values()) / 2**30
                log(f'  {mod} {part}: {len(todo)} conditions, {len(rows)} samples, decode {dec_s:.1f}s, '
                    f'elapsed {C.elapsed_min(t0):.1f} min')
                if stop_after is not None and published >= stop_after:
                    status, stop_reason = 'PARTIAL', 'stop_after (simulated disconnection)'
                elif max_min and C.elapsed_min(t0) >= float(max_min):
                    status, stop_reason = 'PARTIAL', f'max_minutes {max_min} reached'
                elif max_gb and out_gb >= float(max_gb):
                    status, stop_reason = 'PARTIAL', f'max_output_gb {max_gb} reached'
                if status != 'COMPLETE':
                    break
            for c in mconds:
                st = state[c]
                n_have = sum(e['n'] for p, e in st['man']['shards'].items())
                st['man']['complete'] = (len(st['man']['shards']) == len(shards) and n_have == len(rows_all))
                st['man']['expected'] = len(rows_all)
                C.write_json(st['dir'] / 'manifest.json', st['man'])
                speed = st['done'] / st['sec'] if st['sec'] else float('nan')
                update_jobs(jobs_csv, dict(run_id=rid, dataset=dataset, mode=mode, condition=K.condition_name(*c),
                                           expected=len(rows_all), done_now=st['done'], skipped=st['skipped'],
                                           failed=st['failed'], complete=st['man']['complete'], seconds=round(st['sec'], 1),
                                           decode_seconds=round(st['dec'], 1), samples_per_s=round(speed, 3),
                                           bytes=st['bytes'], peak_gpu_gb=enc.peak_mem_gb(), device=getattr(enc, 'dev', '?'),
                                           model_revision=rev, manifest=str(Path(st['dir']).relative_to(root) / 'manifest.json'),
                                           time=C.now()))
    if fail_rows:
        fp = root / 'failures.csv'
        old = pd.read_csv(fp) if fp.exists() else pd.DataFrame()
        pd.concat([old, pd.DataFrame(fail_rows)], ignore_index=True).to_csv(fp, index=False)
    summary = dict(run_id=rid, dataset=dataset, mode=mode, status=status, stop_reason=stop_reason,
                   minutes=round(C.elapsed_min(t0), 2), shards_published=published, failures=len(fail_rows))
    log(summary)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True); ap.add_argument('--dataset', choices=C.DATASETS, required=True)
    ap.add_argument('--mode', choices=('pilot', 'priority', 'full'), required=True)
    ap.add_argument('--resume', action='store_true', default=True); ap.add_argument('--no-resume', dest='resume', action='store_false')
    ap.add_argument('--confirm', action='store_true', help='allow priority/full without both budgets in the config')
    ap.add_argument('--set', action='append', default=[], help='override config entry, e.g. device=cpu')
    a = ap.parse_args()
    cfg = C.load_config(a.config, a.set)
    if a.mode != 'pilot' and not (a.confirm or (cfg.get('max_minutes') and cfg.get('max_output_gb'))):
        sys.exit('priority/full need max_minutes and max_output_gb in the config, or --confirm (user decision).')
    s = run(cfg, a.dataset, a.mode, a.resume)
    sys.exit(0 if s['status'] == 'COMPLETE' and not s['failures'] else 3)


if __name__ == '__main__':
    main()
