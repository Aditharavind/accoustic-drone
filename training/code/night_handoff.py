"""Write a verified package link and comparisons as stages finish. Does not touch deployments."""
from pathlib import Path
import os,hashlib,json,time,datetime as dt
import torch
import evaluate_physics as replay

base=Path('runs/physics')
root=Path('runs/night_1218')
dst=Path('reports/NIGHT_HANDOFF.md')
def read(p):
    return json.loads(p.read_text())
def atomic(p,s):
    tmp=p.with_suffix('.part')
    tmp.write_text(s)
    tmp.replace(p)
def score(p):
    h=read(p/'summary.json')
    f={k:r['ensemble'] for k,r in h['field'].items() if not r['fit']}
    bg=[v for k,v in f.items() if '__background__' in k or k=='R001']
    dr=[v for k,v in f.items() if '__drone__' in k or k in ['R004','R008','R009','R010','R012']]
    r={(v['count'],v['noisy']):v['ensemble_new'] for v in h['range'] if v['reference_db']==20 and v['meters']==500}
    controls=[v['ensemble'] for v in h['range'] if v['count']==0]
    public=[h['stress'][key]['ensemble'] for key in ('10','0','-10')]
    misses=sum(not v['alert'] for v in dr)
    negative=[h['stress']['esc50']['ensemble'],f['R001']['active'],sum(v['active'] for v in bg),sum(v['starts'] for v in bg),misses]+controls
    positive=public+[r[1,False],r[1,True],r[3,False],r[3,True],sum(v['active'] for v in dr)]
    return negative,positive
def extra(p):
    path=p/'unverified.json'
    if not path.exists():
        replay.cfg=read(p/'config.json')
        replay.committee=replay.Committee(replay.cfg)
        rows=replay.additional()
        assert len(rows)==12
        atomic(path,json.dumps(rows,indent=1,allow_nan=False))
    records=list(read(path).values())
    return sum(r['ensemble']['active'] for r in records),sum(r['windows'] for r in records)
def handoff(stages):
    best=base/'SkyEar-ensemble.zip'
    best_key='physics'
    rows=[]
    ref=score(base)
    for stage in ['physics']+stages:
        p=base if stage=='physics' else root/stage
        pkg=best if stage=='physics' else p/'SkyEar-tuned.zip'
        if stage!='physics':
            assert hashlib.sha256(pkg.read_bytes()).hexdigest()==(p/'SHA256SUMS').read_text().split()[0]
        neg,pos=score(p)
        alarms,windows=extra(p)
        n0,p0=ref
        if (all(i<=j for i,j in zip(neg,n0)) and all(i>=j for i,j in zip(pos,p0)) and
            any(i>j for i,j in zip(pos[2:7],p0[2:7]))):
            best,best_key,ref=pkg,stage,(neg,pos)
        rows.append(f"| {stage} | {pos[1]} | {pos[2]} | {neg[0]} | {9-neg[4]} | {neg[2]} | {pos[3]} | {pos[4]} | {pos[5]} | {pos[6]} | {alarms}/{windows} |")
    tmp=root/'candidate.tmp'
    if tmp.is_symlink():tmp.unlink()
    tmp.symlink_to(os.path.relpath(best,root))
    tmp.replace(root/'review.zip')
    sha=hashlib.sha256(best.read_bytes()).hexdigest()
    report=f"""# Overnight acoustic presence comparison

Last completed stage at {dt.datetime.now():%d %B %Y %H:%M} IST. The current package for **supervised review** is `{best}`, also linked at `runs/night_1218/review.zip`. SHA-256 is `{sha}`.

| Model | 0 dB /24 | −10 dB /24 | ESC false /400 | Field alerts /9 | Field background updates in alarm | Single /24 | Single noisy /24 | Three /24 | Three noisy /24 | Dec 14 unverified active |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
"""+'\n'.join(rows)+"""

Range columns count extra alerts over matched controls at simulated 500 m, assuming each source at +20 dB at 10 m relative to field background. No 500 m field recordings were available. An alert anywhere in a drone session counts once. False alerts on environmental clips remain a serious limitation. The Dec 14 column covers twelve recordings with conflicting labels. Do not treat these as confirmed negatives. Check runs/physics/download_status.json for the separate larger download.

The review link changes only for a gain on −10 dB or simulated range, with no regression in the other range and public columns, background alarm starts or duration, generator, missed field sessions, aggregate field coverage, environmental false alerts or either range control. This rule uses development comparisons, so independent field validation remains necessary. The weak forest experiment increased false alerts and was excluded. No live process or deployment was changed.

Run the extracted application from its own root. Use `python code/tests/test_ensemble.py` then `python code/detect_ensemble.py --session /path/to/recording`. State BLIND means the system could not make a decision. See runs/night_1218/status.json and CONTEXT.md for separate V5 jobs.
"""
    atomic(dst,report)
    with open('CONTEXT.md','a') as f:
        f.write(f"- {dt.datetime.now():%d %b %H:%M:%S} IST | Review link verified after {stages[-1] if stages else 'reference'} stage. Selected {best_key} for supervised review only. See reports/NIGHT_HANDOFF.md for comparisons including the 12 unresolved recordings and runs/night_1218/review.zip for the linked package.\n")
    print('verified',stages,best,sha,flush=True)
torch.set_num_threads(2)
previous=None
while dt.datetime.now()<dt.datetime(2026,12,18,10):
    ready=[k for k in ('pilot','mid','full') if (root/k/'SHA256SUMS').is_file()]
    if ready!=previous:
        handoff(ready)
        previous=ready
    if len(ready)==3:break
    time.sleep(20)
