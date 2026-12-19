"""Bundle the CPU detector, earlier sensitive replay and matched result summaries."""
from pathlib import Path
import json
from zipfile import ZipFile, ZIP_DEFLATED

from skyear.hybrid import digest

out = Path('runs/clean_presence')
config = out/'config.json'
cfg = json.loads(config.read_text())
dest = out/'SkyEar-clean.zip'
with ZipFile(dest.with_suffix('.part'), 'w', compression=ZIP_DEFLATED) as z:
    for key in ('cnn','forest'):
        if digest(cfg[key]) != cfg[key+'_sha256']:
            raise ValueError(f'{key} checkpoint changed')
        z.write(cfg[key])
    for name in ('detect_clean','detect_presence','live','infer','replay_udp'):
        z.write(f'code/{name}.py')
    for name in ('__init__','features','gpu_health','harmonic','hybrid','model','pkt','portable',
                 'presence','clean_presence'):
        z.write(f'code/skyear/{name}.py')
    z.write('code/tests/test_clean_presence.py')
    z.write(config)
    z.write(out/'metrics.json')
    z.write(out/'clean_stress.json')
    z.write('reports/CLEAN_PRESENCE.md','README.md')
    z.writestr('requirements.txt','numpy>=1.24\nscipy>=1.10\ntorch>=2.6\n')
dest.with_suffix('.part').replace(dest)
print(dest, digest(dest))
