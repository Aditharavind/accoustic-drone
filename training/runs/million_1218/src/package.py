"""Server-only results bundle. Extract in a compatible copy of the drone project."""
import hashlib,zipfile
from pathlib import Path
D=Path('runs/million_1218')
files=[Path('reports/MILLION_1218.md'),D/'README.md',D/'ready.sha256']
files+=sorted(D.glob('*.json'))
files+=sorted((D/'src').glob('*.py'))+sorted((D/'src').glob('*.sh'))
for k in ('mlp','plain','transformer'):
    files.extend(D/k/name for name in ['config.json','model.pt','log.json'])
for name in ('heldout.json','development.json','timing.json','operating_points.json','paired.json'):
    assert D/name in files
dest=D/'SkyEar-million-experiment.zip'
with zipfile.ZipFile(dest.with_suffix('.part'),'w',zipfile.ZIP_DEFLATED) as z:
    for p in files:
        z.write(p)
with zipfile.ZipFile(dest.with_suffix('.part')) as z:
    assert z.testzip() is None
    assert all(Path(n).suffix not in ['.npz','.pkt','.wav'] for n in z.namelist())
dest.with_suffix('.part').replace(dest)
dest.with_suffix('.zip.sha256').write_text(hashlib.sha256(dest.read_bytes()).hexdigest()+'  '+dest.name+'\n')
print(len(files),dest,dest.stat().st_size)
