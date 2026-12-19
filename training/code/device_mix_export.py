"""Make a self-contained CPU release only after replay and isolated tests."""
import os,sys,json,hashlib,subprocess as sp,tempfile
from datetime import datetime
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
stage=os.environ['NIGHT_STAGE']
assert stage=='mixed'
root=Path('runs/night_1218')/stage
old=Path('runs/physics')
def read(base,name):
    return json.loads((base/(name+'.json')).read_text())
def checksum(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def report(base):
    s=read(base,'summary')
    field={k:v['ensemble'] for k,v in s['field'].items() if not v['fit']}
    bg=[v for k,v in field.items() if '__background__' in k or k=='R001']
    dr=[v for k,v in field.items() if '__drone__' in k or k in ['R004','R008','R009','R010','R012']]
    assert len(dr)==9
    r={k:s['stress'][k]['ensemble'] for k in ('10','0','-10','esc50')}
    r.update(field=sum(v['alert'] for v in dr),field_windows=sum(v['active'] for v in dr),
             bg=sum(v['active'] for v in bg),bg_starts=sum(v['starts'] for v in bg),generator=field['R001']['active'])
    for v in s['range']:
        if v['meters']==500 and v['reference_db']==20:
            r[f"s{v['count']}n{int(v['noisy'])}"]=v['ensemble_new']
        if v['count']==0:
            r[f"ctrl{int(v['noisy'])}"]=v['ensemble']
    return r
a=report(old)
b=report(root)
metrics={'10':'Public clips at +10 dB / 24','0':'Public clips at 0 dB / 24','-10':'Public clips at −10 dB / 24',
'esc50':'Environmental false alerts / 400','field':'Field recordings with drone alarm / 9',
'field_windows':'Active updates in those recordings','generator':'Generator active updates / 128',
'bg':'All field background active updates','bg_starts':'All field background alarm starts',
'ctrl0':'Simulated range controls with alerts / 24','ctrl1':'Noisy range controls with alerts / 24',
's1n0':'500 m simulation, 1 source, extra alerts / 24','s1n1':'500 m simulation, 1 source with noise, extra alerts / 24',
's3n0':'500 m simulation, 3 sources, extra alerts / 24','s3n1':'500 m simulation, 3 sources with noise, extra alerts / 24'}
bad=[k for k in metrics if (b[k]>a[k] if k in ('esc50','generator','bg','bg_starts','ctrl0','ctrl1') else b[k]<a[k])]
gain=any(b[k]>a[k] for k in ('-10','s1n0','s1n1','s3n0','s3n1'))
status='Candidate for supervised field trials.' if not bad and gain else 'Keep the earlier ensemble as the reference. This candidate is experimental.'
details=' '.join(['Regressions include '+', '.join(metrics[k] for k in bad)+'.' if bad else '',
                  'No gain on the main weak-sound measures.' if not gain else '']).strip()
info=read(root,'training')
val=read(root,'tuning_validation')
cfg=read(root,'config')
text=f"""# SkyEar360 binary presence | {stage} | {datetime.now():%d %B %Y %H:%M} IST

**{status}** {details} No automatic deployment. All comparisons are for development. No measured 500 m recordings were available. Distance results use a model of spreading and air loss, assuming +20 dB relative to recorded background at 10 m per source. Extra alerts count clips that alerted after adding sound while their matched background stayed clear.

| Measure | Earlier physics ensemble | {stage} |
|---|---:|---:|
"""
for k,v in metrics.items():
    text+=f'| {v} | {a[k]} | {b[k]} |\n'
text+=f"""
Three neural models were trained with {info['train_triplets']*3:,} examples from matched mixtures, {info['real_array_windows']:,} real array windows and a separate {info['validation_triplets']*3:,} synthetic validation set. Every update uses 256 groups with synthetic drone sounds, 128 with recorded drone sounds, 128 containing both, plus 512 unmodified real windows sampled with replacement. The pool contains {info['source_groups']['joint']:,} joint groups including {info['joint_with_new']:,} with December 17 audio. The detector combines these networks with an existing CNN and two forests. The three new heads used Dec 17 R002, R003, R005 and R011 for fitting. Background sessions overlap between synthetic splits. Dec 7 and Dec 17 field comparisons reuse development days. Simulated mixtures of 1–4 drones do not establish detection of every tuning. The unresolved Dec 14 labels are excluded. Session labels cannot determine continuous audibility.

## Neural committee alone on synthetic validation

Each committee uses its own 98th percentile control threshold. These are additional positive windows over matched controls. Oscillating throttle was reserved for validation. Model selection also used this validation set. The installed decision rule includes other models and temporal voting.

| Subset | Groups | Earlier | {stage} |
|---|---:|---:|---:|
"""
for key,label in [('all','All'),('single','One source'),('multiple','Multiple'),('weak','−20 to −10 dB'),('sim500','Modeled 500 m'),('unseen_rpm','Oscillating throttle')]:
    x=val['candidate'][key]
    text+=f"| {label} | {x['total']} | {val['prior'][key]['far_new']} | {x['far_new']} |\n"
text+="""
## Run the packaged detector

Extract this archive and run from its root, using the included requirements. Use a recorded session directory or the appropriate UDP array port.

```bash
python code/tests/test_ensemble.py
python code/detect_ensemble.py --session /path/to/recording --windows
python code/detect_ensemble.py --live --port 5000
```

The output is true for an alarm, false for no alarm and null for unusable audio. False can include missed drones. No drone identity or count is emitted. Check BLIND and DEGRADED status before interpreting the result. The server's existing code/detect_ensemble.py still uses the earlier model outside this extracted archive.
"""
(root/'README.md').write_text(text)
files=[root/name for name in ('config.json','training.json','summary.json','tuning_validation.json')]
files.extend([Path('runs/clean_presence/config.json'),Path('runs/any_drone/config.json')])
for key in ('cnn','forest','auxiliary'):
    p=Path(cfg[key])
    assert checksum(p)==cfg[key+'_sha256']
    files.append(p)
for h in cfg['networks']:
    p=Path(h['path'])
    assert checksum(p)==h['sha256']
    files.append(p)
for name in ('detect_any','detect_clean','detect_presence','live','infer','replay_udp'):
    files.append(Path(f'code/{name}.py'))
for name in ('__init__','features','gpu_health','harmonic','hybrid','model','pkt','portable',
             'presence','clean_presence','any_drone','physics_ensemble','augment'):
    files.append(Path(f'code/skyear/{name}.py'))
dest=root/'SkyEar-tuned.zip'
tmp=dest.with_suffix('.part')
with ZipFile(tmp,'w',compression=ZIP_DEFLATED) as z:
    for p in files:z.write(p)
    for name in ('code/detect_ensemble.py','code/tests/test_ensemble.py'):
        s=Path(name).read_text()
        assert 'runs/physics/config.json' in s
        z.writestr(name,s.replace('runs/physics/config.json',str(root/'config.json')))
    z.write(root/'README.md','README.md')
    z.writestr('requirements.txt','numpy>=1.24\nscipy>=1.10\ntorch>=2.6\n')
with tempfile.TemporaryDirectory(dir=root) as test:
    with ZipFile(tmp) as z:
        assert z.testzip() is None
        z.extractall(test)
    sp.run([sys.executable,'code/tests/test_ensemble.py'],cwd=test,check=True,env=dict(os.environ,PYTHONPATH='code'))
tmp.replace(dest)
digest=checksum(dest)
(root/'SHA256SUMS').write_text(f'{digest}  {dest.name}\n')
Path('reports/DEVICE_MIX.md').write_text(text)
with open('CONTEXT.md','a') as f:
    f.write(f"- {datetime.now():%d %b %H:%M:%S} IST | {stage} packaged at {dest}. Ten tests passed. {status} {details} Public −10 dB {b['-10']}/24, environmental false alerts {b['esc50']}/400. Simulated 500 m single source at +20 dB reference gave {b['s1n0']}/24 extra alerts and {b['s1n1']}/24 with extra noise. See {root}/README.md and SHA256SUMS.\n")
print(text,flush=True)
