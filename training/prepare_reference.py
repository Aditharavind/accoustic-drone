"""Stage frozen reference weights for regenerating scenes from local source audio."""
from pathlib import Path
import hashlib
import shutil

ROOT = Path(__file__).resolve().parent
APP = ROOT.parent / 'app'


def stage():
    release = APP / 'release'
    items = []
    for line in (release / 'manifest.sha256').read_text().splitlines():
        digest, name = line.split('  ', 1)
        if not name.startswith('runs/') or '/src/' in name:
            continue
        src = release / name
        if hashlib.sha256(src.read_bytes()).hexdigest() != digest:
            raise ValueError('Checksum failed for ' + name)
        items.append((src, ROOT / name))
    for name in ('whine.pt', 'whine.json'):
        items.append((APP / name, ROOT / 'runs/sky8v2/candidate_c' / name))
    for src, dst in items:
        if dst.exists() and src.read_bytes() != dst.read_bytes():
            raise FileExistsError(f'Keep existing experiments intact. Use a clean working copy. Conflict at {dst}')
    for src, dst in items:
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            shutil.copy2(src, dst)
    print(f'{len(items)} frozen reference files ready.')


if __name__ == '__main__':
    stage()
