"""Download all CREMA-D VideoFlash clips listed in a manifest and verify SHA-256 and size.

Manifest lines: <sha256>  <size>  <name>, built from the repository's Git LFS pointer files.
Usage: python fetch_full.py MANIFEST RAW_DIR
"""
import hashlib, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

URL = 'https://media.githubusercontent.com/media/CheyneyComputerScience/CREMA-D/master/VideoFlash/'


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def fetch(record, raw):
    sha, size, name = record
    dest = raw / name
    if dest.exists() and dest.stat().st_size == int(size) and digest(dest) == sha:
        return name, True
    part = Path(str(dest) + '.part')
    for _ in range(4):
        res = subprocess.run(['curl', '-fsSL', '--retry', '3', '--max-time', '120', URL + name, '-o', str(part)])
        if res.returncode == 0 and part.stat().st_size == int(size) and digest(part) == sha:
            part.replace(dest)
            return name, True
    part.unlink(missing_ok=True)
    return name, False


if __name__ == '__main__':
    manifest, raw = Path(sys.argv[1]), Path(sys.argv[2])
    raw.mkdir(parents=True, exist_ok=True)
    records = [line.split() for line in manifest.read_text().splitlines() if line.strip()]
    failed = []
    with ThreadPoolExecutor(8) as pool:
        for i, (name, ok) in enumerate(pool.map(lambda r: fetch(r, raw), records), 1):
            if not ok:
                failed.append(name)
            if i % 500 == 0:
                print(i, 'done,', len(failed), 'failed', flush=True)
    print('Verified', len(records) - len(failed), 'of', len(records))
    if failed:
        Path(raw / 'FAILED.txt').write_text('\n'.join(failed) + '\n')
        sys.exit(1)
