from pathlib import Path
import hashlib,zipfile,tempfile,subprocess,sys,os
d=Path('runs/kalman_1218')
files=[d/'README.md',d/'fusion.npz',d/'field_decisions.csv',Path('reports/KALMAN_1218.md')]
files+=sorted(d.glob('*.json'))+sorted((d/'src').glob('*.py'))+[d/'src/geometry.csv']
files+=sorted(Path('code/skyear').glob('*.py'))+[Path('code')/f for f in ['detect_presence.py','live.py','detect_clean.py','infer.py','replay_udp.py']]
for head in ('mlp','transformer'):
    files.extend([Path('runs/million_1218')/head/f for f in ['config.json','model.pt']])
traffic=Path('runs/traffic_1218')
files+=[traffic/'config.json']+sorted(traffic.glob('head_*.pt'))
assert len([p for p in files if p.suffix=='.pt'])==5
dest=d/'SkyEar-kalman.zip'
with zipfile.ZipFile(dest.with_suffix('.part'),'w',zipfile.ZIP_DEFLATED) as z:
    for f in files:z.write(f)
with zipfile.ZipFile(dest.with_suffix('.part')) as z,tempfile.TemporaryDirectory() as tmp:
    assert z.testzip() is None
    z.extractall(tmp)
    for arg in [[],['--sensitive']]:
        subprocess.run([sys.executable,str(d/'src/detect.py'),'--session',str(Path('field_recordings_20261218/raw_v5_1_20261218_030736PM').resolve())]+arg,cwd=tmp,env=dict(os.environ,PYTHONPATH='code'),check=True)
    subprocess.run([sys.executable,'-c','from live import setup_ingest; from balanced import Detector; Detector()'],cwd=tmp,env=dict(os.environ,PYTHONPATH='code:runs/kalman_1218/src'),check=True)
dest.with_suffix('.part').replace(dest)
dest.with_suffix('.zip.sha256').write_text(hashlib.sha256(dest.read_bytes()).hexdigest()+'  '+dest.name+'\n')
print(len(files),dest,dest.stat().st_size)
