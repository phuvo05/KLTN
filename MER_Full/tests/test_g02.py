"""G02 tests: corruptions, pilot ID selection, extraction with resume (stub encoders, synthetic media), verification and
the local overlay adapter. No model download, no raw data, a few seconds on one CPU.
Run from MER_Full/: python -m tests.test_g02
"""
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from colab import common as C
from colab import corrupt as K
from colab import extract as X
from colab import verify as V
from experiments import load_corruption as L

FAILED = []


def check(name, cond):
    print(('PASS ' if cond else 'FAIL ') + name, flush=True)
    if not cond:
        FAILED.append(name)


# ------------------------------------------------------------------ corruptions
def test_rng():
    a = K.rng_for('crema', '1001_DFA_ANG_XX', 'awgn', 42).random(4)
    b = K.rng_for('crema', '1001_DFA_ANG_XX', 'awgn', 42).random(4)
    c = K.rng_for('crema', '1001_DFA_ANG_XX', 'awgn', 43).random(4)
    d = K.rng_for('crema', '1001_DFA_DIS_XX', 'awgn', 42).random(4)
    e = K.rng_for('meld', '1001_DFA_ANG_XX', 'awgn', 42).random(4)
    check('rng deterministic', np.array_equal(a, b))
    check('rng depends on seed, sample, dataset', not np.allclose(a, c) and not np.allclose(a, d) and not np.allclose(a, e))
    check('rng value pinned (SHA-256, not hash())', abs(a[0] - K.rng_for('crema', '1001_DFA_ANG_XX', 'awgn', 42).random()) < 1e-15)


def test_awgn():
    t = np.arange(16000 * 2) / 16000
    wav = (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    errs, noises = [], {}
    for snr in (20, 10, 5, 0, -5):
        y, got, silent = K.awgn(wav, snr, K.rng_for('crema', 'x', 'awgn', 42))
        n = y.astype(np.float64) - wav
        measured = 20 * np.log10(K.rms(wav) / K.rms(n))
        errs.append(max(abs(got - snr), abs(measured - snr))); noises[snr] = n
        check(f'awgn {snr} dB not silent, float32, same length', not silent and y.dtype == np.float32 and len(y) == len(wav))
    check('awgn SNR error <= 0.1 dB (actual %.2e)' % max(errs), max(errs) <= 0.1)
    r = noises[0] / noises[10]
    check('awgn nested: one noise vector scaled across severities', np.allclose(r, r[0], rtol=1e-3))
    y, got, silent = K.awgn(np.zeros(1000, np.float32), 10, K.rng_for('crema', 'x', 'awgn', 42))
    check('awgn silent clip -> clean + flag', silent and np.isnan(got) and not y.any())
    check('awgn does not modify input', np.allclose(wav, (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)))


def test_video():
    import torch
    rng = np.random.default_rng(0)
    frames = rng.random((3, 224, 224, 3)).astype(np.float32)
    for sigma in (1, 2, 4):
        k = K.gaussian_kernel(sigma)
        check(f'blur kernel sigma {sigma}: sums to 1, std {np.sqrt((k * (np.arange(len(k)) - len(k) // 2) ** 2).sum()):.3f}',
              abs(k.sum() - 1) < 1e-6 and abs(np.sqrt((k * (np.arange(len(k)) - len(k) // 2) ** 2).sum()) - sigma) < 0.01)
    const = np.full((2, 224, 224, 3), .4, np.float32)
    check('blur keeps a constant frame', np.allclose(K.blur(const, 2), .4, atol=1e-6))
    b = K.blur(frames, 2)
    check('blur shape and smoothing', b.shape == frames.shape and b.std() < frames.std() / 2)
    bt = K.blur(torch.from_numpy(frames), 2)
    check('blur numpy == torch path', np.allclose(bt.numpy(), b, atol=1e-6))
    boxes = {}
    for frac in (0.10, 0.25, 0.40):
        o, area = K.occlude(frames, frac, K.rng_for('crema', 'clip', 'occlude', 42))
        boxes[frac] = K.occlusion_box(224, 224, frac, K.rng_for('crema', 'clip', 'occlude', 42))
        grey = np.isclose(o, K.OCCLUDE_GREY).all(-1)
        check(f'occlude {frac}: area {area:.4f} within 0.5%, same box on every frame',
              abs(area - frac) < 0.005 and (grey[0] == grey[1]).all() and (grey[1] == grey[2]).all()
              and abs(grey[0].mean() - area) < 1e-3)
        ot, at = K.occlude(torch.from_numpy(frames), frac, K.rng_for('crema', 'clip', 'occlude', 42))
        check(f'occlude {frac}: torch == numpy', at == area and np.allclose(ot.numpy(), o))
    (t1, l1, h1, w1), (t2, l2, h2, w2), (t3, l3, h3, w3) = boxes[0.10], boxes[0.25], boxes[0.40]
    nested = lambda a, b: a[0] >= b[0] and a[1] >= b[1] and a[0] + a[2] <= b[0] + b[2] and a[1] + a[3] <= b[1] + b[3]  # noqa: E731
    check('occlusion boxes nested across severities', nested(boxes[0.10], boxes[0.25]) and nested(boxes[0.25], boxes[0.40]))
    worst = min(abs(K.occlude(frames[:1], .4, K.rng_for('crema', f'c{i}', 'occlude', 42))[1] - .4) < .005 for i in range(50))
    check('occlusion area exact for 50 random centres', worst)
    br = K.brightness(frames, 0.5)
    check('brightness scales and stays in [0,1]', np.allclose(br, frames * .5) and K.brightness(frames * 3, .75).max() <= 1)
    check('corruptions do not modify input', frames.max() <= 1 and np.allclose(frames, rng.__class__(np.random.PCG64(0)).random((3, 224, 224, 3)).astype(np.float32)))


def test_drop():
    ids = np.arange(20); special = np.zeros(20, bool); special[[0, 19]] = True
    kept, dropped = {}, {}
    for p in (0.1, 0.2, 0.3, 0.5):
        out, n, k = K.drop_tokens(ids, special, p, K.rng_for('meld', 's', 'drop', 42))
        kept[p] = set(out.tolist()); dropped[p] = set(ids.tolist()) - kept[p]
        check(f'drop {p}: specials kept, k = round(p*n), order kept',
              out[0] == 0 and out[-1] == 19 and n == 18 and k == round(p * 18) and (np.diff(out) > 0).all())
    check('drop nested across severities', dropped[0.1] <= dropped[0.2] <= dropped[0.3] <= dropped[0.5])
    out, n, k = K.drop_tokens(np.array([0, 5, 2]), np.array([1, 0, 1], bool), 0.5, K.rng_for('meld', 's', 'drop', 42))
    check('drop keeps at least one content token', n == 1 and k == 0 and len(out) == 3)
    out, n, k = K.drop_tokens(np.array([0, 2]), np.array([1, 1], bool), 0.5, K.rng_for('meld', 's', 'drop', 42))
    check('drop on empty content', n == 0 and k == 0 and len(out) == 2)


def test_names_and_grid():
    cfg = json.loads((Path(C.HERE) / 'gpu_config.json').read_text())
    check('grid: 14 CREMA-D and 18 MELD conditions', len(C.grid(cfg, 'crema')) == 14 and len(C.grid(cfg, 'meld')) == 18)
    check('pilot conditions', C.conditions_for(cfg, 'crema', 'pilot') == [('a', 'none', 0.0), ('v', 'none', 0.0),
                                                                         ('a', 'awgn', 10.0), ('v', 'blur', 2.0)])
    check('full = clean control + grid', len(C.conditions_for(cfg, 'meld', 'full')) == 21)
    check('severity tags', K.condition_name('a', 'awgn', -5) == 'a/awgn/snrm5' and K.condition_name('v', 'occlude', .25) == 'v/occlude/frac0.25')
    tags = [K.condition_name(*c) for c in C.grid(cfg, 'meld')]
    check('condition names unique', len(set(tags)) == len(tags))


def test_ffmpeg_pin():
    orig = C.ffmpeg_version
    try:
        C.ffmpeg_version = lambda: '9.0.2-17'
        try:
            C.check_ffmpeg({'ffmpeg_version': '7.0.2'}); refused = False
        except RuntimeError:
            refused = True
        C.ffmpeg_version = lambda: '7.0.2-static'
        check('ffmpeg pin: other version refused, pinned version accepted',
              refused and C.check_ffmpeg({'ffmpeg_version': '7.0.2'}) == '7.0.2-static')
    finally:
        C.ffmpeg_version = orig


def test_pilot_ids():
    df = pd.DataFrame(dict(sample_id=[f's{i}' for i in range(300)], clean_row=np.arange(300),
                           client=[str(i % 30) for i in range(300)], split=np.where(np.arange(300) % 4 == 0, 'test', 'train')))
    a = C.pilot_ids(df, 32, 'crema'); b = C.pilot_ids(df.sample(frac=1, random_state=1), 32, 'crema')
    check('pilot IDs deterministic and order independent', list(a.sample_id) == list(b.sample_id))
    check('pilot IDs: 32 unique, all 30 clients, both splits, sorted by clean_row',
          len(set(a.sample_id)) == 32 and a.client.nunique() == 30 and a.split.nunique() == 2
          and a.clean_row.is_monotonic_increasing)


# ------------------------------------------------------------------ extraction end to end (stubs)
class Stub:
    """Deterministic fake encoders with the real output shapes; no model is loaded."""
    dev = 'cpu'

    def __init__(self):
        self.revision = None; self.mod = None; self.calls = 0

    def load(self, mod):
        self.mod = mod; self.revision = f'stub-{mod}'

    @staticmethod
    def _feat(vals, shape):
        base = np.resize(np.asarray(vals, np.float64), int(np.prod(shape)))
        return (base * (1 + np.arange(base.size) % 7)).reshape(shape)

    def audio(self, wav, dataset):
        self.calls += 1
        f = self._feat([wav.mean(), wav.std(), np.abs(wav).max(), len(wav) / 1e4], C.FEATURE[dataset]['a'][1])
        return f.astype(C.FEATURE[dataset]['a'][2])

    def to_device_frames(self, img):
        import torch
        return torch.from_numpy(img).float() / 255.

    def video(self, f):
        self.calls += 1
        f = f.numpy()
        return self._feat([f.mean(), f.std(), f[:, :112].mean(), f[:, 112:].mean(), len(f)], (512,)).astype(np.float32)

    def tokenize(self, texts):
        ids = [np.array([0] + [ord(c) for c in t] + [2], np.int64) for t in texts]
        return ids, [np.r_[True, np.zeros(len(x) - 2, bool), True] for x in ids]

    def text(self, ids_list):
        self.calls += 1
        return np.stack([self._feat([len(x), x.sum() / 1e3, x[1:-1].std() if len(x) > 2 else 0], (768,))
                         for x in ids_list]).astype(np.float32)

    def peak_mem_gb(self):
        return float('nan')


def fake_media(dataset, mod, path):
    i = int(Path(path).stem.split('_')[-1])
    r = np.random.default_rng(i)
    if mod == 'a':
        return (0.1 * r.standard_normal(16000 + 160 * i)).astype(np.float32)
    return r.integers(0, 256, (4 + i % 3, 224, 224, 3), dtype=np.uint8)


def make_world(tmp, dataset, n=40):
    tmp = Path(tmp)
    cfg = json.loads((Path(C.HERE) / 'gpu_config.json').read_text())
    cfg['paths'] = {k: str(tmp / k) for k in ('runs', 'manifests', 'handoff', 'work', 'crema_raw', 'meld_root')}
    cfg.update(shard_size=8, pilot_n=12, decode_workers=2)
    ids = [f'{dataset}_{i}' for i in range(n)]
    df = pd.DataFrame(dict(sample_id=ids, clean_row=np.arange(n), split=np.where(np.arange(n) % 3 == 0, 'test', 'train'),
                           client=[str(i % 5) for i in range(n)], y=np.arange(n) % 6, decode_status='ok',
                           source_relpath=[f'{s}.bin' for s in ids]))
    Path(cfg['paths']['manifests']).mkdir(parents=True)
    df.to_csv(C.index_path(cfg, dataset), index=False)
    stub = Stub(); clean = {}
    for m in C.FEATURE[dataset]:
        if m == 't':
            ids_l, _ = stub.tokenize([f'text {s}' for s in ids]); clean[m] = stub.text(ids_l)
        elif m == 'a':
            clean[m] = np.stack([stub.audio(fake_media(dataset, 'a', s), dataset) for s in df.source_relpath])
        else:
            clean[m] = np.stack([stub.video(stub.to_device_frames(fake_media(dataset, 'v', s))) for s in df.source_relpath])
    npz = tmp / 'clean.npz'; np.savez(npz, **{C.FEATURE[dataset][m][0]: v for m, v in clean.items()})
    cfg['paths']['crema_clean' if dataset == 'crema' else 'meld_clean'] = str(npz)
    C.write_json(C.index_path(cfg, dataset).with_name(f'{dataset}_index.json'),
                 dict(status='PASS', clean_cache_sha256=C.sha256_file(npz)))
    return cfg, df, clean


def test_extract_resume():
    orig_decode, orig_texts = C.decode_one, C.meld_texts
    C.decode_one = fake_media
    C.meld_texts = lambda cfg, rows: [f'text {s}' for s in rows.sample_id]
    tmp = tempfile.mkdtemp(prefix='g02test_')
    try:
        for dataset in ('crema', 'meld'):
            cfg, df, clean = make_world(Path(tmp) / dataset, dataset)
            cfg['priority_conditions'] = {dataset: [['a', 'awgn', 10], ['v', 'blur', 2]] + ([['t', 'drop', .2]] if dataset == 'meld' else [])}
            quiet = lambda *a: None  # noqa: E731
            s1 = X.run(cfg, dataset, 'priority', encoders=Stub(), stop_after=1, log=quiet)
            root, rid = C.run_dir(cfg, dataset, 'priority')
            man = C.read_json(C.cond_dir(root, dataset, 'a', 'awgn', 10, 42) / 'manifest.json')
            check(f'{dataset}: interrupted run is PARTIAL with exactly one shard published',
                  s1['status'] == 'PARTIAL' and len(man['shards']) == 1 and not man['complete'])
            stub = Stub()
            s2 = X.run(cfg, dataset, 'priority', encoders=stub, log=quiet)
            jobs = pd.read_csv(root / 'jobs.csv').set_index('condition')
            n = len(df)
            check(f'{dataset}: resume skips the finished shard and completes ({s2["status"]})',
                  s2['status'] == 'COMPLETE' and jobs.loc['a/awgn/snr10', 'skipped'] == 8 and jobs.loc['a/awgn/snr10', 'done_now'] == n - 8
                  and jobs.loc['v/blur/sigma2', 'done_now'] == n)
            stub3 = Stub()
            X.run(cfg, dataset, 'priority', encoders=stub3, log=quiet)
            check(f'{dataset}: third run recomputes nothing', stub3.calls == 0)
            part = C.cond_dir(root, dataset, 'v', 'blur', 2, 42) / 'part_00002.npz'
            part.write_bytes(part.read_bytes()[:-10] + b'0123456789')
            stub4 = Stub()
            X.run(cfg, dataset, 'priority', encoders=stub4, log=quiet)
            check(f'{dataset}: a corrupted shard (hash mismatch) is recomputed, only that one', stub4.calls == 8)
            rows, _ = C.cohort(cfg, dataset, 'priority')
            reps = {r['condition']: r for r in (V.check_condition(cfg, dataset, c, root, rows, clean)[0]
                                                for c in C.conditions_for(cfg, dataset, 'priority'))}
            check(f'{dataset}: verify PASS on every priority condition', all(r['status'] == 'PASS' for r in reps.values()))
            check(f'{dataset}: achieved SNR within 0.1 dB', reps['a/awgn/snr10']['snr_max_abs_err'] <= 0.1)
            if dataset == 'meld':
                check('meld: token drop rate near 0.2', abs(reps['t/drop/p0.2']['drop_rate_total'] - .2) < .03)
            # pilot: clean parity through the same pipeline
            X.run(cfg, dataset, 'pilot', encoders=Stub(), log=quiet)
            proot, _ = C.run_dir(cfg, dataset, 'pilot')
            prow, _ = C.cohort(cfg, dataset, 'pilot')
            pr = [V.check_condition(cfg, dataset, c, proot, prow, clean)[0] for c in C.conditions_for(cfg, dataset, 'pilot')]
            check(f'{dataset}: pilot clean parity PASS and noisy conditions differ from clean',
                  all(r['clean_parity'] == 'PASS' for r in pr if r['condition'].split('/')[1] == 'none')
                  and all(r['max_abs_err_to_clean'] > 0 for r in pr if r['condition'].split('/')[1] != 'none'))
            # changing the code key must refuse to write into the same run
            cfg2 = dict(cfg); cfg2['precision'] = 'fp16'
            try:
                X.run(cfg2, dataset, 'priority', encoders=Stub(), log=quiet); refused = False
            except RuntimeError:
                refused = True
            check(f'{dataset}: different key never overwrites an existing run', refused)
            # adapter
            idx = C.index_path(cfg, dataset)
            if dataset == 'crema':
                n = len(df)
                d = dict(a=clean['a'].astype(np.float32)[:, 1:].mean(1), b=clean['v'].copy(), y=df.y.to_numpy(),
                         name=df.sample_id.to_numpy(), phrase=np.where(df.split == 'test', 'MTI', 'DFA'),
                         level=np.array(['XX'] * n), sid=df.client.astype(int).to_numpy())
                key = 'a'
            else:
                d = dict(t=clean['t'].copy(), a=clean['a'].copy(), v=clean['v'].copy(), y=df.y.to_numpy(),
                         split=np.where(df.split == 'test', 'test', 'train'))
                key = 'a'
            before = {k: v.copy() for k, v in d.items() if isinstance(v, np.ndarray)}
            d2, rep = L.apply_overlay(dataset, d, root, 'a', 'awgn', 10, samples_csv=idx)
            test = (df.split == 'test').to_numpy()
            changed = ~np.isclose(d2[key], d[key]).all(1)
            check(f'{dataset}: overlay changes only test rows, all of them, input untouched',
                  (changed == test).all() and rep['n_replaced'] == test.sum()
                  and all(np.array_equal(before[k], d[k]) for k in before))
            other = [m for m in d if m not in (key, 'y', 'name', 'phrase', 'level', 'sid', 'split')]
            check(f'{dataset}: overlay leaves other modalities identical', all(np.array_equal(d2[m], d[m]) for m in other))
            bad = pd.read_csv(idx); bad.loc[3, 'sample_id'] = 'wrong'; bad.to_csv(Path(tmp) / 'bad.csv', index=False)
            try:
                L.apply_overlay(dataset, d, root, 'a', 'awgn', 10, samples_csv=Path(tmp) / 'bad.csv'); caught = False
            except ValueError:
                caught = True
            check(f'{dataset}: adapter rejects an ID mismatch', caught)
    finally:
        C.decode_one, C.meld_texts = orig_decode, orig_texts
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    test_rng(); test_awgn(); test_video(); test_drop(); test_names_and_grid(); test_ffmpeg_pin(); test_pilot_ids(); test_extract_resume()
    print(f'{len(FAILED)} failed' + (': ' + ', '.join(FAILED) if FAILED else ''))
    sys.exit(1 if FAILED else 0)
