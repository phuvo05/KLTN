"""Shared code for the G02 Colab pipeline: configuration, sample index, condition grid, decoders and encoders
(mirroring prepare_full.py / prepare_meld.py exactly), atomic shard publishing and manifests.

Decoding reuses prepare_full.audio / prepare_full.frames (CREMA-D) and prepare_meld.load (MELD) directly; the encoder
arithmetic below repeats the lines of prepare_full.build_emb and prepare_meld.__main__ (they are not importable as
functions) and is checked against the clean caches by verify.py (clean parity).
"""
import copy
import datetime as _dt
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MER = HERE.parent
if str(MER) not in sys.path:
    sys.path.insert(0, str(MER))

from colab import corrupt  # noqa: E402

DATASETS = ('crema', 'meld')
FEATURE = {  # dataset -> modality -> (clean npz key, shape per sample, dtype on disk)
    'crema': {'a': ('a_layers', (13, 768), np.float16), 'v': ('b', (512,), np.float32)},
    'meld': {'t': ('t', (768,), np.float32), 'a': ('a', (768,), np.float32), 'v': ('v', (512,), np.float32)},
}
CODE_FILES = ('corrupt.py', 'common.py', 'extract.py')


# ------------------------------------------------------------------ configuration
def _set(cfg, dotted, value):
    keys = dotted.split('.')
    node = cfg
    for k in keys[:-1]:
        node = node.setdefault(k, {})
    try:
        node[keys[-1]] = json.loads(value)
    except (json.JSONDecodeError, TypeError):
        node[keys[-1]] = value


def load_config(path, overrides=()):
    cfg = json.loads(Path(path).read_text(encoding='utf-8'))
    for item in overrides or ():
        k, v = item.split('=', 1)
        _set(cfg, k, v)
    paths = cfg['paths']
    for _ in range(3):   # allow {drive_root} style references between path entries, then $ENV and ~
        for k, v in list(paths.items()):
            if isinstance(v, str):
                for kk, vv in paths.items():
                    if isinstance(vv, str) and kk != k:
                        v = v.replace('{' + kk + '}', vv)
                paths[k] = os.path.expanduser(os.path.expandvars(v))
    return cfg


def sha256_file(path, block=1 << 20):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(block), b''):
            h.update(b)
    return h.hexdigest()


def sha256_ids(ids):
    return hashlib.sha256('\n'.join(map(str, ids)).encode('utf-8')).hexdigest()


def code_hash():
    h = hashlib.sha256()
    for f in CODE_FILES:
        h.update((HERE / f).read_bytes())
    return h.hexdigest()[:16]


def git_sha():
    try:
        return subprocess.check_output(['git', '-C', str(MER), 'rev-parse', 'HEAD'], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return os.environ.get('KLTN_SHA', 'unknown')


def now():
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec='seconds')


def write_json(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True, default=str), encoding='utf-8')
    os.replace(tmp, path)


def read_json(path, default=None):
    path = Path(path)
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else default


# ------------------------------------------------------------------ conditions
def grid(cfg, dataset):
    """Every single-modality corruption of the full matrix for one dataset: list of (mod, kind, severity)."""
    out = []
    for c in cfg['conditions']:
        if dataset in c['datasets']:
            out += [(c['modality'], c['kind'], float(s)) for s in c['severities']]
    return out


def conditions_for(cfg, dataset, mode):
    mods = tuple(FEATURE[dataset])
    if mode == 'pilot':
        spec = cfg['pilot_conditions']
    elif mode == 'priority':
        spec = cfg['priority_conditions'].get(dataset, [])
    elif mode == 'full':
        spec = [list(x) for x in grid(cfg, dataset)]
        if cfg.get('full_clean_control', True):
            spec = [[m, 'none', 0] for m in mods] + spec
    else:
        raise ValueError(mode)
    out = []
    for m, k, s in spec:
        if m == '*':
            out += [(mm, 'none', 0.0) for mm in mods]
        elif m in mods:
            out.append((m, k, float(s)))
    seen = set(); uniq = []
    for c in out:
        if c not in seen:
            seen.add(c); uniq.append(c)
    return uniq


def run_dir(cfg, dataset, mode):
    rid = cfg['run_id'] + ('_pilot' if mode == 'pilot' else '')
    return Path(cfg['paths']['runs']) / rid, rid


def cond_dir(root, dataset, mod, kind, sev, seed):
    return Path(root) / dataset / mod / kind / corrupt.severity_tag(kind, sev) / f'seed_{seed}'


# ------------------------------------------------------------------ index
def index_path(cfg, dataset):
    return Path(cfg['paths']['manifests']) / f'{dataset}_samples.csv'


def read_index(cfg, dataset):
    import pandas as pd
    df = pd.read_csv(index_path(cfg, dataset), dtype={'sample_id': str, 'split': str, 'client': str,
                                                      'source_relpath': str})
    return df


def eligible(df):
    return df[df.clean_row >= 0].sort_values('clean_row').reset_index(drop=True)


def pilot_ids(df, n, dataset):
    """n fixed IDs spread over clients and splits: clients and samples ordered by SHA-256, round robin, alternating
    the preferred split. Independent of any score."""
    df = eligible(df)
    key = lambda s: hashlib.sha256(f'{dataset}|{s}'.encode()).hexdigest()  # noqa: E731
    pools = {}
    for r in df.itertuples():
        pools.setdefault(str(r.client), {}).setdefault(r.split, []).append(r.sample_id)
    for c in pools.values():
        for s in c.values():
            s.sort(key=key)
    clients = sorted(pools, key=key)
    splits = sorted(df.split.unique())
    chosen, i = [], 0
    while len(chosen) < min(n, len(df)):
        progressed = False
        for c in clients:
            if len(chosen) >= n:
                break
            pref = splits[i % len(splits)]; i += 1
            for s in [pref] + [x for x in splits if x != pref]:
                if pools[c].get(s):
                    chosen.append(pools[c][s].pop(0)); progressed = True
                    break
        if not progressed:
            break
    rows = df.set_index('sample_id').loc[chosen]
    return rows.reset_index().sort_values('clean_row').reset_index(drop=True)


def cohort(cfg, dataset, mode):
    df = read_index(cfg, dataset)
    if mode == 'pilot':
        return pilot_ids(df, int(cfg['pilot_n']), dataset), 'pilot'
    df = eligible(df)
    if cfg.get('cohort', 'all') == 'test_only':
        return df[df.split != 'train'].reset_index(drop=True), 'test_only'
    return df, 'all'


# ------------------------------------------------------------------ environment
def environment():
    info = dict(time=now(), python=sys.version.split()[0], platform=platform.platform(), git_sha=git_sha(),
                code_hash=code_hash())
    for mod in ('numpy', 'pandas', 'torch', 'torchvision', 'transformers', 'imageio_ffmpeg'):
        try:
            info[mod] = __import__(mod).__version__
        except Exception as e:  # noqa: BLE001
            info[mod] = f'missing ({type(e).__name__})'
    try:
        import torch
        info['cuda'] = torch.cuda.is_available()
        if info['cuda']:
            info['gpu'] = torch.cuda.get_device_name(0)
            info['gpu_mem_gb'] = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1)
            info['cuda_version'] = torch.version.cuda
    except Exception:  # noqa: BLE001
        info['cuda'] = False
    try:
        import imageio_ffmpeg
        info['ffmpeg'] = subprocess.check_output([imageio_ffmpeg.get_ffmpeg_exe(), '-version'], text=True).split('\n')[0]
    except Exception as e:  # noqa: BLE001
        info['ffmpeg'] = f'missing ({type(e).__name__})'
    info['cpu_count'] = os.cpu_count()
    return info


def ffmpeg_version():
    """Version string of the ffmpeg binary used for decoding (e.g. '7.0.2-static'). The clean caches were decoded with
    ffmpeg 7.0.2 (imageio-ffmpeg 0.6.0); ffmpeg 9 decodes MELD's AAC audio differently (pilot: min cosine 0.9949)."""
    import imageio_ffmpeg
    line = subprocess.check_output([imageio_ffmpeg.get_ffmpeg_exe(), '-version'], text=True).split('\n')[0]
    return line.split()[2] if line.startswith('ffmpeg version') else line


def check_ffmpeg(cfg):
    want = cfg.get('ffmpeg_version')
    got = ffmpeg_version()
    if want and not got.startswith(want):
        raise RuntimeError(f'ffmpeg {got} but the clean caches were decoded with {want}: '
                           f'pip install imageio-ffmpeg=={cfg.get("imageio_ffmpeg", "0.6.0")}')
    return got


def disk_free_gb(path):
    p = Path(path)
    while not p.exists() and p != p.parent:
        p = p.parent
    return round(shutil.disk_usage(p).free / 2**30, 1)


# ------------------------------------------------------------------ decoding (reuses the clean scripts)
def source_path(cfg, dataset, relpath):
    root = cfg['paths']['crema_raw'] if dataset == 'crema' else cfg['paths']['meld_root']
    return Path(root) / relpath


def decode_one(dataset, mod, path):
    """Returns the encoder input (audio float32 waveform or uint8 frames) or None when decoding fails."""
    if dataset == 'crema':
        import prepare_full as P
        try:
            return P.audio(path) if mod == 'a' else P.frames(path)
        except Exception:  # noqa: BLE001
            return None
    import prepare_meld as M
    got = M.load(path)              # identical acceptance rule (>= 1600 samples and >= 1 frame, first 20 s)
    if got is None:
        return None
    return got[0] if mod == 'a' else got[1]


# ------------------------------------------------------------------ encoders
class Encoders:
    """One frozen encoder at a time (load(mod) frees the previous one). Arithmetic identical to the clean scripts."""

    def __init__(self, cfg, device=None):
        import torch
        self.torch = torch
        dev = device or cfg.get('device', 'auto')
        self.dev = ('cuda' if torch.cuda.is_available() else 'cpu') if dev == 'auto' else dev
        self.cfg = cfg; self.mod = None; self.model = None; self.tok = None; self.revision = None
        self.precision = cfg.get('precision', 'fp32')
        self.frame_batch = int(cfg.get('frame_batch', 64)); self.text_batch = int(cfg.get('text_batch', 64))
        torch.set_grad_enabled(False)
        if self.dev == 'cpu' and cfg.get('cpu_threads'):
            torch.set_num_threads(int(cfg['cpu_threads']))

    def _autocast(self):
        import contextlib
        if self.precision == 'fp16' and self.dev == 'cuda':
            return self.torch.autocast('cuda', dtype=self.torch.float16)
        return contextlib.nullcontext()

    def load(self, mod):
        torch = self.torch
        if self.mod == mod:
            return
        self.model = None; self.tok = None
        if self.dev == 'cuda':
            torch.cuda.empty_cache()
        spec = self.cfg['models'][mod]
        if mod == 'a':
            from transformers import Wav2Vec2Model
            self.model = Wav2Vec2Model.from_pretrained(spec['id'], revision=spec.get('revision')).eval().to(self.dev)
            self.revision = f"{spec['id']}@{getattr(self.model.config, '_commit_hash', None)}"
        elif mod == 't':
            from transformers import AutoModel, AutoTokenizer
            self.tok = AutoTokenizer.from_pretrained(spec['id'], revision=spec.get('revision'))
            self.model = AutoModel.from_pretrained(spec['id'], revision=spec.get('revision')).eval().to(self.dev)
            self.revision = f"{spec['id']}@{getattr(self.model.config, '_commit_hash', None)}"
        else:
            import torchvision
            cnn = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
            cnn.fc = torch.nn.Identity()
            self.model = cnn.eval().to(self.dev)
            self.revision = 'torchvision/resnet18/' + torchvision.models.ResNet18_Weights.IMAGENET1K_V1.url.rsplit('/', 1)[-1]
            self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.dev).view(1, 3, 1, 1)
            self.std = torch.tensor([0.229, 0.224, 0.225], device=self.dev).view(1, 3, 1, 1)
        self.mod = mod

    # audio: prepare_full.build_emb (crema, 13 layers float16) / prepare_meld (mean of layers 1..12)
    def audio(self, wav, dataset):
        torch = self.torch
        x = torch.from_numpy(np.ascontiguousarray(wav, np.float32)).to(self.dev)[None]
        x = (x - x.mean()) / (x.std() + 1e-7)
        with self._autocast():
            hs = self.model(x, output_hidden_states=True).hidden_states
        if dataset == 'crema':
            return torch.stack([h[0].float().mean(0) for h in hs]).cpu().numpy().astype(np.float16)
        return torch.stack([h[0].float().mean(0) for h in hs[1:]]).mean(0).cpu().numpy().astype(np.float32)

    # video: float frames [F, 224, 224, 3] in [0, 1] (corruption already applied) -> mean ResNet-18 embedding
    def video(self, frames):
        torch = self.torch
        v = frames.to(self.dev) if isinstance(frames, torch.Tensor) else torch.from_numpy(frames).to(self.dev)
        v = v.permute(0, 3, 1, 2).float()
        while True:
            try:
                with self._autocast():
                    out = torch.cat([self.model((v[k:k + self.frame_batch] - self.mean) / self.std).float()
                                     for k in range(0, len(v), self.frame_batch)])
                return out.mean(0).cpu().numpy().astype(np.float32)
            except torch.cuda.OutOfMemoryError:
                if self.frame_batch <= 1:
                    raise
                self.frame_batch //= 2; torch.cuda.empty_cache()
                print('OOM: frame_batch ->', self.frame_batch, flush=True)

    def to_device_frames(self, img):
        """uint8 [F, H, W, 3] -> float [0, 1] tensor on the encoder device (corruptions run there)."""
        torch = self.torch
        return torch.from_numpy(img).to(self.dev).float() / 255.

    # text: roberta-base, truncation 128, attention-masked mean of the last layer (prepare_meld)
    def tokenize(self, texts):
        enc = self.tok(list(texts), truncation=True, max_length=128)
        ids = [np.array(x, np.int64) for x in enc['input_ids']]
        special = [np.array(self.tok.get_special_tokens_mask(x.tolist(), already_has_special_tokens=True), bool)
                   for x in ids]
        return ids, special

    def text(self, ids_list):
        torch = self.torch
        out = np.zeros((len(ids_list), 768), np.float32)
        s = 0
        while s < len(ids_list):
            chunk = ids_list[s:s + self.text_batch]
            L = max(len(x) for x in chunk)
            ids = np.full((len(chunk), L), self.tok.pad_token_id, np.int64); m = np.zeros((len(chunk), L), np.int64)
            for i, x in enumerate(chunk):
                ids[i, :len(x)] = x; m[i, :len(x)] = 1
            try:
                with self._autocast():
                    h = self.model(input_ids=torch.from_numpy(ids).to(self.dev),
                                   attention_mask=torch.from_numpy(m).to(self.dev)).last_hidden_state.float()
            except torch.cuda.OutOfMemoryError:
                if self.text_batch <= 1:
                    raise
                self.text_batch //= 2; torch.cuda.empty_cache(); continue
            mm = torch.from_numpy(m).to(self.dev)[..., None].float()
            out[s:s + len(chunk)] = ((h * mm).sum(1) / mm.sum(1)).cpu().numpy()
            s += len(chunk)
        return out

    def peak_mem_gb(self):
        if self.dev == 'cuda':
            return round(self.torch.cuda.max_memory_allocated() / 2**30, 3)
        return float('nan')


def meld_texts(cfg, df):
    """Utterance texts for the index rows, cleaned as prepare_meld does."""
    import pandas as pd
    import prepare_meld as M
    root = Path(cfg['paths']['meld_root'])
    cache = {}
    out = []
    for sid in df.sample_id:
        split, dia, utt = sid.split('/')
        if split not in cache:
            csv = next(root.rglob(f'{split}_sent_emo.csv'))
            t = pd.read_csv(csv)
            cache[split] = {(int(r.Dialogue_ID), int(r.Utterance_ID)): r.Utterance for r in t.itertuples()}
        out.append(str(cache[split][(int(dia), int(utt))]).replace('\x92', "'").replace('\x85', '...'))
    assert M.EMOTIONS  # prepare_meld imported: same module the clean cache was built with
    return out


# ------------------------------------------------------------------ publishing
def publish_shard(arrays, final_path, work_dir):
    """Write locally, re-read and hash, copy to the destination under a temporary name, verify the hash there, then
    rename. Returns (sha256, bytes)."""
    final_path = Path(final_path); work_dir = Path(work_dir); work_dir.mkdir(parents=True, exist_ok=True)
    local = work_dir / (final_path.parent.as_posix().replace('/', '_')[-80:] + '_' + final_path.name)
    np.savez(local, **arrays)
    with np.load(local, allow_pickle=False) as z:
        assert list(z['sample_id']) == list(arrays['sample_id'])
        assert z['x'].shape == arrays['x'].shape
    digest = sha256_file(local)
    final_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = final_path.with_name('.' + final_path.name + '.tmp')
    shutil.copyfile(local, tmp)
    if sha256_file(tmp) != digest:
        tmp.unlink(missing_ok=True)
        raise IOError(f'hash mismatch after copy: {final_path}')
    os.replace(tmp, final_path)
    size = final_path.stat().st_size
    local.unlink(missing_ok=True)
    return digest, size


def shard_ok(entry, cdir, ids):
    p = Path(cdir) / entry['file']
    return (p.exists() and entry.get('ids_sha256') == sha256_ids(ids) and p.stat().st_size == entry.get('bytes')
            and sha256_file(p) == entry['sha256'])


def deep(x):
    return copy.deepcopy(x)


def elapsed_min(t0):
    return (time.time() - t0) / 60
