"""List clips whose handcrafted features are not finite, with decoded audio/video lengths."""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from prepare_full import audio, decode


def check(p):
    try:
        wav = audio(p)
        vid = np.frombuffer(decode(p, '-an', '-vf', 'fps=10,scale=32:32', '-pix_fmt', 'gray', '-f', 'rawvideo'), np.uint8)
        nframes = len(vid) // 1024
        ok_a = len(wav) >= 400 * 2 and np.isfinite(wav).all() and wav.std() > 0
        ok_v = nframes >= 2
        if ok_a and ok_v:
            return None
        return f'{p.name}\taudio_samples={len(wav)}\taudio_std={wav.std() if len(wav) else 0:.3g}\tvideo_frames={nframes}'
    except Exception as e:  # decoding failure
        return f'{p.name}\terror={type(e).__name__}'


paths = sorted(Path(sys.argv[1]).glob('*.flv'))
with ThreadPoolExecutor(8) as pool:
    bad = [r for r in pool.map(check, paths) if r]
print(len(bad), 'problem clips of', len(paths))
print('\n'.join(bad))
