"""Build per-clip features for the full CREMA-D (91 actors, 6 classes).

hand : the pilot's 48+48 handcrafted descriptors, unchanged (E04).
emb  : frozen pretrained encoders (E05). Video: ResNet-18 ImageNet, mean of frame embeddings (512).
       Audio: wav2vec2-base (self-supervised, not fine-tuned on emotion), time-mean of every
       hidden layer (13 x 768, float16). Which layer to use is decided in run_full.py.
Usage: python prepare_full.py {hand|emb} RAW_DIR OUT.npz
"""
import subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import imageio_ffmpeg

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
EMOTIONS = ['ANG', 'DIS', 'FEA', 'HAP', 'NEU', 'SAD']
# Defective source clips found by diagnose.py: ~0.1 s audio and one video frame; silent audio track.
EXCLUDE = {'1076_MTI_NEU_XX', '1076_MTI_SAD_XX'}


def decode(path, *opts):
    return subprocess.check_output([FFMPEG, '-v', 'error', '-threads', '1', '-nostdin', '-i', str(path), *opts, 'pipe:1'])


def audio(path):
    return np.frombuffer(decode(path, '-vn', '-ar', '16000', '-ac', '1', '-f', 'f32le'), '<f4').copy()


def hand(path):
    """Identical to archive/MER_PFLlib_Pilot/Pilot/prepare.py::features."""
    wav = audio(path)
    vid = np.frombuffer(decode(path, '-an', '-vf', 'fps=10,scale=32:32', '-pix_fmt', 'gray', '-f', 'rawvideo'),
                        np.uint8).reshape(-1, 32, 32) / 255.
    w = np.lib.stride_tricks.sliding_window_view(wav, 400)[::160]
    power = abs(np.fft.rfft(w * np.hanning(400), n=512))[:, 1:] ** 2
    spec = np.log(1e-6 + power.reshape(-1, 16, 16).mean(2))
    a = np.r_[spec.mean(0), spec.std(0), np.abs(np.diff(spec, axis=0)).mean(0)]
    gray = vid[:, 8:24, 8:24].reshape(-1, 4, 4, 4, 4).mean((2, 4)).reshape(-1, 16)
    b = np.r_[gray.std(0), np.abs(np.diff(gray, axis=0)).mean(0), np.ptp(gray, axis=0)]
    assert np.isfinite(a).all() and np.isfinite(b).all()
    return a, b


def frames(path):
    raw = decode(path, '-an', '-vf', 'fps=5,scale=256:256:force_original_aspect_ratio=increase,crop=224:224',
                 '-pix_fmt', 'rgb24', '-f', 'rawvideo')
    return np.frombuffer(raw, np.uint8).reshape(-1, 224, 224, 3).copy()


def meta(paths):
    parts = [p.stem.split('_') for p in paths]
    return dict(sid=np.array([int(x[0]) for x in parts]), phrase=np.array([x[1] for x in parts]),
                y=np.array([EMOTIONS.index(x[2]) for x in parts]), level=np.array([x[3] for x in parts]),
                name=np.array([p.stem for p in paths]))


def build_hand(paths, out):
    with ThreadPoolExecutor(6) as pool:
        a, b = map(np.stack, zip(*pool.map(hand, paths)))
    np.savez(out, a=a, b=b, **meta(paths))


def build_emb(paths, out):
    import torch, torchvision
    from transformers import Wav2Vec2Model
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.set_grad_enabled(False)
    cnn = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
    cnn.fc = torch.nn.Identity()
    cnn = cnn.eval().to(dev)
    w2v = Wav2Vec2Model.from_pretrained('facebook/wav2vec2-base').eval().to(dev)
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    A = np.zeros((len(paths), 13, 768), np.float16)
    B = np.zeros((len(paths), 512), np.float32)
    def load(p):
        return audio(p), frames(p)
    with ThreadPoolExecutor(4) as pool:
        for i, (wav, img) in enumerate(pool.map(load, paths)):
            x = torch.from_numpy(wav).to(dev)[None]
            x = (x - x.mean()) / (x.std() + 1e-7)  # wav2vec2-base feature-extractor normalisation
            hs = w2v(x, output_hidden_states=True).hidden_states
            A[i] = torch.stack([h[0].mean(0) for h in hs]).float().cpu().numpy()
            v = torch.from_numpy(img).to(dev).permute(0, 3, 1, 2).float() / 255.
            B[i] = cnn((v - mean) / std).mean(0).cpu().numpy()
            if (i + 1) % 500 == 0:
                print(i + 1, 'clips', flush=True)
    assert np.isfinite(A.astype(np.float32)).all() and np.isfinite(B).all()
    np.savez(out, a_layers=A, b=B, **meta(paths))


if __name__ == '__main__':
    kind, raw, out = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
    paths = sorted(p for p in raw.glob('*.flv') if p.stem not in EXCLUDE)
    assert len(paths) == 7440, len(paths)
    print(len(paths), 'clips', flush=True)
    (build_hand if kind == 'hand' else build_emb)(paths, out)
