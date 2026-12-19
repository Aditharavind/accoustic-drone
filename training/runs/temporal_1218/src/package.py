import hashlib,zipfile
from pathlib import Path
D=Path('runs/temporal_1218')
files=[Path('reports/TEMPORAL_1218.md'),D/'README.md',D/'model.pt',D/'no_context/model.pt']
for p in (D,D/'no_context'):files+=sorted(p.glob('*.json'))
files+=sorted((D/'src').glob('*.py'))+sorted((D/'src').glob('*.sh'))
for n in ('dataset','config','sequences','development','live'):assert D/(n+'.json') in files
dest=D/'SkyEar-temporal-experiment.zip'
with zipfile.ZipFile(dest.with_suffix('.part'),'w',zipfile.ZIP_DEFLATED) as z:
    for f in files:z.write(f)
with zipfile.ZipFile(dest.with_suffix('.part')) as z:
    assert z.testzip() is None and all(Path(n).suffix not in ['.npz','.pkt','.wav'] for n in z.namelist())
dest.with_suffix('.part').replace(dest)
dest.with_suffix('.zip.sha256').write_text(hashlib.sha256(dest.read_bytes()).hexdigest()+'  '+dest.name+'\n')
print(len(files),dest,dest.stat().st_size)
