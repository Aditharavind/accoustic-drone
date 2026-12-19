"""Build a clean relocatable inference bundle, verify it and publish it once."""
import hashlib,os,subprocess,sys,tempfile,zipfile
from pathlib import Path
d=Path('runs/presence_1218')
files={}
def add(folder,names):
    for name in names.split():
        key=Path(folder)/name
        files[str(key)]=key
add('runs/weak_1218','spectral.pt harmonic.pt config.json')
add('runs/change_1218','current.npz config.json')
add('runs/reject_1218','traffic.pt config.json')
add('runs/kalman_1218','fusion.npz config.json balanced.json sweep.json')
add(d,'local.pt harmonics.pt fit.json settings.json')
add('runs/traffic_1218','config.json')
for p in Path('runs/traffic_1218').glob('head_*.pt'):files[str(p)]=p
for head in ('mlp','transformer'):add(Path('runs/million_1218')/head,'model.pt config.json')
add('code','detect_presence.py live.py detect_clean.py infer.py replay_udp.py')
for p in Path('code/skyear').glob('*.py'):files[str(p)]=p
src=d/'src'
add(src,'arrival.py acoustic_models.py balanced.py compact.py detect.py difference.py engine.py field_metrics.py filtered.py fine.py fusion.py gateway.py integrate.py monitor.py online.py recording.py reject_net.py road_capped.py spatial.py spectrum_net.py stream.py geometry.csv dashboard.html')
for key in ['run.sh','README.md','laptop/start.sh','laptop/connect.py']:files[key]=d/key
files['reports/PRESENCE_1218.md']=Path('reports/PRESENCE_1218.md')
assert sum(p.suffix=='.pt' for p in files.values())==10
def digest(b):return hashlib.sha256(b).hexdigest()
dest=d/'SkyEar-presence.zip'
temp=dest.with_suffix('.part')
manifest=[]
def emit(z,key,data):
    info=zipfile.ZipInfo(key,(2026,12,18,0,0,0))
    info.external_attr=(0o100755 if key.endswith('.sh') else 0o100644)<<16
    z.writestr(info,data,zipfile.ZIP_DEFLATED)
with zipfile.ZipFile(temp,'w') as z:
    for key,p in sorted(files.items()):
        blob=p.read_bytes()
        manifest.append(digest(blob)+'  '+key+'\n')
        emit(z,key,blob)
    emit(z,'manifest.sha256',''.join(manifest).encode())
with zipfile.ZipFile(temp) as z,tempfile.TemporaryDirectory(dir=d) as tmp:
    assert z.testzip() is None
    assert not any(s.endswith(('.wav','.pkt','.log','.jsonl','.csv')) and not s.endswith('geometry.csv') for s in z.namelist())
    z.extractall(tmp)
    run=['bash','run.sh']
    subprocess.run(run+['--self-test'],cwd=tmp,check=True)
    session=str(Path('field_recordings_20261218/raw_v5_1_20261218_030736PM').resolve())
    subprocess.run(run+['--session',session],cwd=tmp,check=True)
    ck=Path(tmp)/d/'local.pt'
    orig=ck.read_bytes()
    ck.write_bytes(orig[:100])
    test=subprocess.run(run+['--self-test'],cwd=tmp,capture_output=True)
    assert test.returncode and b'local.pt: FAILED' in test.stdout
    print('Corrupt checkpoint correctly rejected')
    ck.write_bytes(orig)
    subprocess.run(['sha256sum','--check','--quiet','manifest.sha256'],cwd=tmp,check=True)
    if (d/'release').exists():raise RuntimeError('Refusing to change an installed release')
    (d/'release').mkdir(mode=0o700)
    z.extractall(d/'release')
temp.replace(dest)
dest.with_suffix('.zip.sha256').write_text(digest(dest.read_bytes())+'  '+dest.name+'\n')
print(len(files),dest,dest.stat().st_size)
