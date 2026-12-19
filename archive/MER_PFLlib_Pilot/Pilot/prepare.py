"""Rebuild features without storing raw signals in output archives."""
import subprocess,io,hashlib,sys
from zipfile import ZipFile
from pathlib import Path
import numpy as np
from concurrent.futures import ThreadPoolExecutor

def har(path):
    with ZipFile(path) as outer:
        z=ZipFile(io.BytesIO(outer.read('UCI HAR Dataset.zip')))
    def read(p):return z.read('UCI HAR Dataset/'+p)
    names=[l.split()[1] for l in read('features.txt').decode().splitlines()]
    a=[i for i,v in enumerate(names) if v.startswith(('tBodyAcc-','tGravityAcc-'))]
    b=[i for i,v in enumerate(names) if v.startswith('tBodyGyro-')]
    def both(k):
        return np.concatenate([np.loadtxt(io.BytesIO(read(f'{s}/{k}_{s}.txt'))) for s in ('train','test')])
    X=both('X')
    sid=both('subject').astype(int)
    y=both('y').astype(int)-1
    test=np.loadtxt(io.BytesIO(read('test/subject_test.txt'))).astype(int)
    # Per test person, take two windows per class, separate support from query.
    split=np.zeros(len(y),int)
    for i in np.unique(test):
        split[sid==i]=2
        for label in range(6):
            idx=np.flatnonzero((sid==i)&(y==label))
            sel=idx[[0,2]]
            for j in sel:
                guard=np.arange(max(0,j-1),min(len(y),j+2))
                split[guard[(sid[guard]==i)&(split[guard]==2)]]=-1
            split[sel]=1
    np.savez('har.npz',a=X[:,a],b=X[:,b],sid=sid,y=y,split=split)
    z.close()

def features(p):
    cache=Path('cache')/(p.stem+'.npz')
    if cache.exists():
        with np.load(cache) as d:return d['a'],d['b']
    def decode(*opts):
        return subprocess.check_output(['ffmpeg','-v','error','-threads','1','-filter_threads','1','-nostdin','-i',str(p),*opts,'pipe:1'])
    wav=np.frombuffer(decode('-vn','-ar','16000','-ac','1','-f','f32le'),'<f4')
    vid=np.frombuffer(decode('-an','-vf','fps=10,scale=32:32','-pix_fmt','gray','-f','rawvideo'),np.uint8).reshape(-1,32,32)/255.
    w=np.lib.stride_tricks.sliding_window_view(wav,400)[::160]
    power=abs(np.fft.rfft(w*np.hanning(400),n=512))[:,1:]**2
    spec=np.log(1e-6+power.reshape(-1,16,16).mean(2))
    a=np.r_[spec.mean(0),spec.std(0),np.abs(np.diff(spec,axis=0)).mean(0)]
    # Fixed central crop, downsample 16x16 into 4x4 cells.
    gray=vid[:,8:24,8:24].reshape(-1,4,4,4,4).mean((2,4)).reshape(-1,16)
    b=np.r_[gray.std(0),np.abs(np.diff(gray,axis=0)).mean(0),np.ptp(gray,axis=0)]
    assert np.isfinite(a).all() and np.isfinite(b).all()
    np.savez(cache,a=a,b=b)
    return a,b

def crema():
    Path('cache').mkdir(exist_ok=True)
    paths=sorted(Path('raw').glob('*.flv'))
    with ThreadPoolExecutor(3) as pool: a,b=map(np.stack,zip(*pool.map(features,paths)))
    people,phrase,emotion,_=zip(*(p.stem.split('_') for p in paths))
    np.savez('crema.npz',a=a,b=b,sid=np.array(people,int),phrase=phrase,
             y=[['ANG','HAP','SAD'].index(x) for x in emotion])
    Path('manifest.txt').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.name+'\n' for p in paths))
if __name__=='__main__':
    if sys.argv[1]=='har':har(sys.argv[2])
    else:crema()
