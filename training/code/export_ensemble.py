"""Export a self-contained CPU application, its verified checkpoints and replay report."""
import json
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import hashlib

root=Path('runs/physics')
cfg=json.loads((root/'config.json').read_text())
files=[root/'config.json',root/'training.json',root/'summary.json',Path('runs/clean_presence/config.json')]
for key in ('cnn','forest','auxiliary'):
    path=Path(cfg[key])
    if hashlib.sha256(path.read_bytes()).hexdigest()!=cfg[key+'_sha256']:
        raise ValueError('Unexpected checkpoint '+key)
    files.append(path)
for h in cfg['networks']:
    p=Path(h['path'])
    if hashlib.sha256(p.read_bytes()).hexdigest()!=h['sha256']:
        raise ValueError('Unexpected head')
    files.append(p)
files.extend([root/'control/comparison.json',root/'unverified.json',Path('runs/any_drone/config.json')])
for name in ('detect_ensemble','tests/test_ensemble','detect_any','detect_clean','detect_presence','live','infer','replay_udp','tests/test_any'):
    files.append(Path(f'code/{name}.py'))
for name in ('__init__','features','gpu_health','harmonic','hybrid','model','pkt','portable',
             'presence','clean_presence','any_drone','physics_ensemble','augment'):
    files.append(Path(f'code/skyear/{name}.py'))
dest=root/'SkyEar-ensemble.zip'
with ZipFile(dest.with_suffix('.part'),'w',compression=ZIP_DEFLATED) as z:
    for p in files:
        z.write(p)
    z.write('reports/PHYSICS_ENSEMBLE.md','README.md')
    z.writestr('requirements.txt','numpy>=1.24\nscipy>=1.10\ntorch>=2.6\n')
dest.with_suffix('.part').replace(dest)
print(hashlib.sha256(dest.read_bytes()).hexdigest(),dest)
