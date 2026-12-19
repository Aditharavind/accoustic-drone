"""Export a self-contained CPU application, its verified checkpoints and replay report."""
import json
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import hashlib

root=Path('runs/any_drone')
cfg=json.loads((root/'config.json').read_text())
files=[root/'config.json',root/'training.json',root/'summary.json',Path('runs/clean_presence/config.json')]
for key in ('cnn','forest','auxiliary'):
    path=Path(cfg[key])
    if hashlib.sha256(path.read_bytes()).hexdigest()!=cfg[key+'_sha256']:
        raise ValueError('Unexpected checkpoint '+key)
    files.append(path)
for name in ('detect_any','detect_clean','detect_presence','live','infer','replay_udp','tests/test_any'):
    files.append(Path(f'code/{name}.py'))
for name in ('__init__','features','gpu_health','harmonic','hybrid','model','pkt','portable',
             'presence','clean_presence','any_drone','augment'):
    files.append(Path(f'code/skyear/{name}.py'))
dest=root/'SkyEar-any.zip'
with ZipFile(dest.with_suffix('.part'),'w',compression=ZIP_DEFLATED) as z:
    for p in files:
        z.write(p)
    z.write('reports/ANY_DRONE.md','README.md')
    z.writestr('requirements.txt','numpy>=1.24\nscipy>=1.10\ntorch>=2.6\n')
dest.with_suffix('.part').replace(dest)
print(hashlib.sha256(dest.read_bytes()).hexdigest(),dest)
