"""G02 input corruptions applied to raw signals before the frozen encoders (docs/COLAB_GPU_PLAN.md section 3).

Every corruption draws its randomness from a private generator seeded by SHA-256 of
(dataset, sample_id, corruption kind, noise seed). The severity is NOT part of the seed, so the same noise vector,
occlusion centre or token order is shared by every severity of one kind: the levels are nested. Python's hash() is
never used (it is salted per process).

audio  awgn     : x + z * rms(x) / (rms(z) * 10**(snr/20)) on the mono 16 kHz waveform, before any normalisation.
video  blur     : Gaussian blur with standard deviation sigma pixels (separable, truncated at 4 sigma, reflect
                  padding) on every 224x224 frame, float [0, 1] domain, before the ImageNet normalisation.
video  occlude  : one square (as near-square as the frame allows) of grey 127/255 covering `frac` of the frame area,
                  same position for every frame of the clip; the centre is drawn once per clip such that the largest
                  square of the grid fits, so the squares of all severities are nested.
video  bright   : multiply RGB by a factor and clip to [0, 1].
text   drop     : delete a fraction of the non-special tokens after tokenisation (truncation already applied); special
                  tokens are kept, and at least one content token is kept when the sentence has one.
All functions are pure: they never modify their inputs.
"""
import hashlib
import math

import numpy as np

SILENT_RMS = 1e-5          # below this the clip is treated as silent: no noise is added, flagged in the shard
OCCLUDE_GREY = 127 / 255.
OCCLUDE_MAX_FRAC = 0.40    # largest occlusion of the grid: fixes the admissible centre region for nesting


def rng_for(dataset, sample_id, kind, seed):
    key = f'{dataset}|{sample_id}|{kind}|{int(seed)}'.encode('utf-8')
    return np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:8], 'little'))


def rms(x):
    x = np.asarray(x, np.float64)
    return float(np.sqrt(np.mean(x * x))) if x.size else 0.0


# ------------------------------------------------------------------ audio
def awgn(wav, snr_db, rng):
    """Returns (noisy float32 waveform, achieved SNR in dB, silent flag). For a silent clip, the clean waveform."""
    wav = np.asarray(wav, np.float32)
    z = rng.standard_normal(wav.shape[0])          # drawn first, independent of snr: nested across severities
    px = rms(wav)
    if px < SILENT_RMS or wav.shape[0] == 0:
        return wav.copy(), float('nan'), True
    noise = z * (px / (rms(z) * 10 ** (snr_db / 20)))
    out = (wav.astype(np.float64) + noise).astype(np.float32)
    achieved = 20 * math.log10(px / rms(noise))
    return out, achieved, False


# ------------------------------------------------------------------ video (frames: float32 [F, 224, 224, 3] in [0, 1])
def gaussian_kernel(sigma):
    r = int(math.ceil(4 * sigma))
    t = np.arange(-r, r + 1, dtype=np.float64)
    k = np.exp(-0.5 * (t / sigma) ** 2)
    return (k / k.sum()).astype(np.float32)


def blur(frames, sigma):
    """Separable Gaussian blur over H and W with reflect padding. Uses torch (CPU or the frames' device)."""
    import torch
    import torch.nn.functional as F
    x = frames if isinstance(frames, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(frames))
    k = torch.from_numpy(gaussian_kernel(sigma)).to(x.device)
    r = (len(k) - 1) // 2
    v = x.permute(0, 3, 1, 2).float()                          # F, 3, H, W
    c = v.shape[1]
    v = F.conv2d(F.pad(v, (r, r, 0, 0), mode='reflect'), k.view(1, 1, 1, -1).repeat(c, 1, 1, 1), groups=c)
    v = F.conv2d(F.pad(v, (0, 0, r, r), mode='reflect'), k.view(1, 1, -1, 1).repeat(c, 1, 1, 1), groups=c)
    v = v.permute(0, 2, 3, 1)
    return v if isinstance(frames, torch.Tensor) else v.numpy()


def occlusion_box(h, w, frac, rng):
    """(top, left, height, width) of the square; the centre is drawn from rng independently of frac."""
    u, v = rng.random(2)                                       # drawn first: same centre for every severity
    smax = math.sqrt(OCCLUDE_MAX_FRAC * h * w)
    cy = smax / 2 + u * (h - smax); cx = smax / 2 + v * (w - smax)
    side = math.sqrt(frac * h * w)
    sh = min(h, int(round(side))); sw = min(w, int(round(frac * h * w / sh))) if sh else 0
    top = int(round(cy - sh / 2)); left = int(round(cx - sw / 2))
    top = min(max(top, 0), h - sh); left = min(max(left, 0), w - sw)
    return top, left, sh, sw


def occlude(frames, frac, rng):
    """Returns (frames with a grey square, achieved area fraction)."""
    f, h, w, _ = frames.shape
    top, left, sh, sw = occlusion_box(h, w, frac, rng)
    out = frames.clone() if hasattr(frames, 'clone') else frames.copy()
    out[:, top:top + sh, left:left + sw, :] = OCCLUDE_GREY
    return out, sh * sw / (h * w)


def brightness(frames, factor):
    out = frames * factor
    return out.clamp(0, 1) if hasattr(out, 'clamp') else np.clip(out, 0, 1)


# ------------------------------------------------------------------ text
def drop_tokens(ids, special, frac, rng):
    """ids: 1-D token ids of one sentence (already truncated); special: bool mask of special tokens.
    Returns (kept ids, number of content tokens, number dropped)."""
    ids = np.asarray(ids); special = np.asarray(special, bool)
    content = np.flatnonzero(~special)
    order = rng.permutation(len(content))                      # drawn first: nested across severities
    n = len(content)
    k = int(round(frac * n))
    if n >= 1:
        k = min(k, n - 1)
    drop = np.zeros(len(ids), bool)
    drop[content[order[:k]]] = True
    return ids[~drop], n, k


# ------------------------------------------------------------------ conditions
KINDS = {'awgn': 'a', 'blur': 'v', 'occlude': 'v', 'bright': 'v', 'drop': 't', 'none': None}


def severity_tag(kind, sev):
    if kind == 'none':
        return 'clean'
    prefix = {'awgn': 'snr', 'blur': 'sigma', 'occlude': 'frac', 'bright': 'x', 'drop': 'p'}[kind]
    return f'{prefix}{sev:g}'.replace('-', 'm')


def condition_name(mod, kind, sev):
    return f'{mod}/{kind}/{severity_tag(kind, sev)}'
