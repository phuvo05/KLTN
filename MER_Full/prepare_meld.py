"""Frozen-encoder features for MELD (E10): text, audio, video.

text  : roberta-base, mean of last-layer token states (768).
audio : wav2vec2-base, mean over hidden layers 1..12 of the time-mean (768), first 20 s, as E05.
video : ResNet-18 ImageNet, mean of 5 fps frame embeddings (512), first 20 s, as E05.
Clips that ffmpeg cannot decode are dropped and listed in the output (key 'failed').
Usage: python prepare_meld.py MELD_ROOT OUT.npz
"""
import subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import imageio_ffmpeg

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
EMOTIONS = ['neutral', 'joy', 'surprise', 'anger', 'sadness', 'disgust', 'fear']
MAX_S = 20


def decode(path, *opts):
    return subprocess.check_output([FFMPEG, '-v', 'error', '-threads', '1', '-nostdin', '-t', str(MAX_S),
                                    '-i', str(path), *opts, 'pipe:1'], stderr=subprocess.DEVNULL, timeout=120)


def load(path):
    try:
        wav = np.frombuffer(decode(path, '-vn', '-ar', '16000', '-ac', '1', '-f', 'f32le'), '<f4').copy()
        raw = decode(path, '-an', '-vf', 'fps=5,scale=256:256:force_original_aspect_ratio=increase,crop=224:224',
                     '-pix_fmt', 'rgb24', '-f', 'rawvideo')
        img = np.frombuffer(raw, np.uint8).reshape(-1, 224, 224, 3).copy()
        if len(wav) < 1600 or len(img) == 0:
            return None
        return wav, img
    except Exception:
        return None


def table(root):
    rows = []
    vids = {p.parent.name + '/' + p.stem: p for p in root.rglob('dia*_utt*.mp4') if not p.name.startswith('._')}
    dirs = {'train': 'train_splits', 'dev': 'dev_splits_complete', 'test': 'output_repeated_splits_test'}
    for split, sub in dirs.items():
        csv = next(root.rglob(f'{split}_sent_emo.csv'))
        df = pd.read_csv(csv)
        for r in df.itertuples():
            key = f'{sub}/dia{r.Dialogue_ID}_utt{r.Utterance_ID}'
            rows.append(dict(split=split, speaker=r.Speaker, dialogue=f'{split}{r.Dialogue_ID}', season=int(r.Season), text=r.Utterance,
                             y=EMOTIONS.index(r.Emotion), path=vids.get(key)))
    return pd.DataFrame(rows)


if __name__ == '__main__':
    import torch, torchvision
    from transformers import AutoModel, AutoTokenizer, Wav2Vec2Model
    root, out = Path(sys.argv[1]), sys.argv[2]
    df = table(root)
    print(len(df), 'utterances,', df.path.notna().sum(), 'with video', flush=True)
    df = df[df.path.notna()].reset_index(drop=True)
    if len(sys.argv) > 3:  # smoke test on the first N clips
        df = df.head(int(sys.argv[3]))
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.set_grad_enabled(False)
    tok = AutoTokenizer.from_pretrained('roberta-base')
    rob = AutoModel.from_pretrained('roberta-base').eval().to(dev)
    cnn = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
    cnn.fc = torch.nn.Identity(); cnn = cnn.eval().to(dev)
    w2v = Wav2Vec2Model.from_pretrained('facebook/wav2vec2-base').eval().to(dev)
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    n = len(df)
    T = np.zeros((n, 768), np.float32); A = np.zeros((n, 768), np.float32); V = np.zeros((n, 512), np.float32)
    ok = np.zeros(n, bool)
    texts = [str(t).replace('\x92', "'").replace('\x85', '...') for t in df.text]
    for s in range(0, n, 64):
        b = tok(texts[s:s + 64], padding=True, truncation=True, max_length=128, return_tensors='pt').to(dev)
        h = rob(**b).last_hidden_state; m = b['attention_mask'][..., None].float()
        T[s:s + 64] = ((h * m).sum(1) / m.sum(1)).cpu().numpy()
    with ThreadPoolExecutor(6) as pool:
        for i, got in enumerate(pool.map(load, df.path)):
            if got is not None:
                wav, img = got
                x = torch.from_numpy(wav).to(dev)[None]; x = (x - x.mean()) / (x.std() + 1e-7)
                hs = w2v(x, output_hidden_states=True).hidden_states
                A[i] = torch.stack([h[0].mean(0) for h in hs[1:]]).mean(0).cpu().numpy()
                v = torch.from_numpy(img).to(dev).permute(0, 3, 1, 2).float() / 255.
                V[i] = torch.cat([cnn((v[k:k + 64] - mean) / std) for k in range(0, len(v), 64)]).mean(0).cpu().numpy()
                ok[i] = np.isfinite(A[i]).all() and np.isfinite(V[i]).all()
            if (i + 1) % 1000 == 0:
                print(i + 1, 'clips', ok[:i + 1].sum(), 'ok', flush=True)
    print('failed', (~ok).sum(), flush=True)
    np.savez(out, t=T[ok], a=A[ok], v=V[ok], y=df.y.to_numpy()[ok], split=df.split.to_numpy()[ok],
             speaker=df.speaker.to_numpy()[ok], dialogue=df.dialogue.to_numpy()[ok], season=df.season.to_numpy()[ok],
             failed=np.array([str(p) for p in df.path[~ok]]))
