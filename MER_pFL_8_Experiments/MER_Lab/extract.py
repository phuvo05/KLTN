"""Optional CPU baseline. Pass the AudioWAV and VideoFlash folders."""
from pathlib import Path
import argparse, subprocess
import numpy as np

def decode(path,*opts):
    return subprocess.run(['ffmpeg','-v','error','-nostdin','-i',str(path),
                           *opts,'pipe:1'],stdout=subprocess.PIPE,check=True).stdout

def descriptors(audio,video):
    samples=np.frombuffer(decode(audio,'-vn','-ac','1','-ar','16000','-f','f32le'),'<f4')
    frames=np.frombuffer(decode(video,'-an','-vf','fps=6,scale=16:16',
                                '-pix_fmt','gray','-f','rawvideo'),np.uint8).reshape(-1,256)/255.
    if len(samples)<400 or len(frames)<2:
        raise ValueError(f'Clip too short: {audio}')
    wave=np.lib.stride_tricks.sliding_window_view(samples,400)[::160]
    power=abs(np.fft.rfft(wave*np.hanning(400),n=512))[:,1:]**2
    spectrum=np.log1p(power.reshape(-1,32,8).mean(2))
    a=np.r_[spectrum.mean(0),spectrum.std(0)]
    v=np.r_[frames.std(0),np.abs(np.diff(frames,axis=0)).mean(0)]
    return a,v

def extract(audio_dir,video_dir,dest):
    audio={p.stem:p for p in Path(audio_dir).iterdir() if p.suffix.lower()=='.wav'}
    video={p.stem:p for p in Path(video_dir).iterdir() if p.suffix.lower() in ('.flv','.mp4','.avi')}
    if not audio or audio.keys()!=video.keys():
        raise ValueError(f'Check pairing: {len(audio)} WAV, {len(video)} videos, {len(audio.keys()^video.keys())} unmatched')
    names=sorted(audio)
    A,V=[],[]
    for j,n in enumerate(names):
        a,v=descriptors(audio[n],video[n])
        A.append(a)
        V.append(v)
        if j%100==0:
            print(j+1,len(names),flush=True)
    np.savez_compressed(dest,names=names,audio=A,video=V)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for arg in ['audio','video','dest']:
        parser.add_argument(arg)
    a=parser.parse_args()
    extract(a.audio,a.video,a.dest)
