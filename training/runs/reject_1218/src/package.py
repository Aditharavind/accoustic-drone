"""Build, checksum and independently reload the server experiment."""
from pathlib import Path
import hashlib,zipfile,tempfile,subprocess,sys,os
d=Path('runs/reject_1218')
c=Path('runs/change_1218')
w=Path('runs/weak_1218')
k=Path('runs/kalman_1218')
files=[d/'review_template.csv',d/'conclusions.md',d/'verifier.npz',d/'seq_field_comparison.csv',d/'field_comparison.csv',d/'README.md',w/'spectral.pt',w/'harmonic.pt',w/'config.json',d/'traffic.pt',c/'current.npz',c/'snapshot.npz',c/'config.json',Path('reports/REJECT_1218.md')]
files+=sorted((d/'src').glob('*.js'))+sorted(d.glob('*.json'))+sorted((d/'src').glob('*.py'))+sorted((d/'src').glob('*.sh'))+[d/'src/geometry.csv']
files+=[k/f for f in ['fusion.npz','config.json','balanced.json','sweep.json']]
files+=sorted(Path('code/skyear').glob('*.py'))+[Path('code')/f for f in ['detect_presence.py','live.py','detect_clean.py','infer.py','replay_udp.py']]
for head in ('mlp','transformer'):
    files.extend([Path('runs/million_1218')/head/f for f in ['config.json','model.pt']])
traffic=Path('runs/traffic_1218')
files+=[traffic/'config.json']+sorted(traffic.glob('head_*.pt'))
assert len([p for p in files if p.suffix=='.pt'])==8
dest=d/'SkyEar-reject.zip'
with zipfile.ZipFile(dest.with_suffix('.part'),'w',zipfile.ZIP_DEFLATED) as z:
    for f in files:z.write(f)
with zipfile.ZipFile(dest.with_suffix('.part')) as z,tempfile.TemporaryDirectory() as tmp:
    assert z.testzip() is None
    assert not any(n.endswith(('.html','.wav','.pkt')) for n in z.namelist())
    z.extractall(tmp)
    subprocess.run([sys.executable,str(d/'src/detect.py'),'--session',str(Path('field_recordings_20261218/raw_v5_1_20261218_030736PM').resolve())],cwd=tmp,env=dict(os.environ,PYTHONPATH='code'),check=True)
    subprocess.run([sys.executable,'-c','from live import setup_ingest; from sequential import detector; [detector(k) for k in ["prior","balanced","strict","confirm","sequence","guarded"]]'],cwd=tmp,env=dict(os.environ,PYTHONPATH='code:runs/reject_1218/src'),check=True)
dest.with_suffix('.part').replace(dest)
dest.with_suffix('.zip.sha256').write_text(hashlib.sha256(dest.read_bytes()).hexdigest()+'  '+dest.name+'\n')
print(len(files),dest,dest.stat().st_size)
