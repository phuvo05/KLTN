from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess,sys
def fetch(name):
    dest=Path('raw')/name
    if dest.exists() and dest.stat().st_size>3000:return True
    url='https://media.githubusercontent.com/media/CheyneyComputerScience/CREMA-D/master/VideoFlash/'+name
    res=subprocess.run(['curl','-fsL','--max-time','30',url,'-o',str(dest)+'.part'])
    if res.returncode==0 and Path(str(dest)+'.part').read_bytes()[:3]==b'FLV':
        Path(str(dest)+'.part').replace(dest)
        return True
    return False
if __name__=='__main__':
    Path('raw').mkdir(exist_ok=True)
    import hashlib
    records=[line.split() for line in Path('manifest.txt').read_text().splitlines()]
    with ThreadPoolExecutor(6) as pool:
        for (digest,name),ok in zip(records,pool.map(fetch,[r[1] for r in records])):
            if not ok or hashlib.sha256((Path('raw')/name).read_bytes()).hexdigest()!=digest:
                raise RuntimeError('Retry or verify source version for '+name)
    print('Verified',len(records),'files')
