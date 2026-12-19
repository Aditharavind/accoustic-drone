"""Prepare field packages only after their recorded UDP checks. No live switch."""
from datetime import datetime
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import json,os,time,hashlib
root=Path('runs/night_1218')
tools=root/'device_tools'
stages=('reference','mixed','full')
def metrics(folder):
    s=json.loads((folder/'summary.json').read_text())
    negative=[s['stress']['esc50']['ensemble']]
    positive=[s['stress'][k]['ensemble'] for k in ('10','0','-10')]
    for name,v in sorted(s['field'].items()):
        if v['fit'] or name in ['R006','R007']:continue
        r=v['ensemble']
        if name=='R001' or '__background__' in name:
            negative.extend([r['active'],r['starts']])
        else:
            positive.extend([int(r['alert']),r['active']])
    for v in s['range']:
        if v['count']==0:negative.append(v['ensemble'])
    for count in (1,3):
        for noisy in (False,True):
            matches=[v['ensemble_new'] for v in s['range'] if v['meters']==500 and v['reference_db']==20 and v['count']==count and v['noisy']==noisy]
            assert len(matches)==1
            positive.extend(matches)
    return negative,positive
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def package(stage):
    f=root/('field_'+stage)/'stream_results.json'
    results=json.loads(f.read_text())
    assert [r['label'] for r in results]==['background','flight']
    assert results[0]['alarm_starts']==0 and results[1]['alarm_starts']>0
    assert all(r['after_stop']=='BLIND' for r in results)
    timing=all(r['peak_ms']<500 and all(b['missing']<=.01*b['rx'] and not b['bad_sync'] for b in r['boards'].values()) for r in results)
    folder=Path('runs/physics') if stage=='reference' else root/stage
    src=folder/('SkyEar-ensemble.zip' if stage=='reference' else 'SkyEar-tuned.zip')
    if stage=='reference':assert sha(src)=='92430b8ad5fa4fada6db698e54539e13e8ea5919034156934adf10c9f460cb5c'
    else:assert sha(src)==(folder/'SHA256SUMS').read_text().split()[0]
    out=root/('SkyEar-field-'+stage+'.zip')
    if not out.is_file():
        files={str(p.relative_to(tools)):p for p in tools.rglob('*') if p.is_file() and '__pycache__' not in p.parts}
        with ZipFile(src) as original,ZipFile(out.with_suffix('.part'),'w',compression=ZIP_DEFLATED) as z:
            for name in original.namelist():
                if name=='README.md':z.writestr('MODEL.md',original.read(name))
                elif name not in files:z.writestr(name,original.read(name))
            for name,p in files.items():z.write(p,name)
            z.writestr('field_config.txt',str(folder/'config.json')+'\n')
            z.write(f,'stream_results.json')
        with ZipFile(out.with_suffix('.part')) as z:assert z.testzip() is None
        out.with_suffix('.part').replace(out)
    return out,metrics(folder),timing,results
def update(ready):
    rows=[]
    best=None
    for stage in ready:
        out,(neg,pos),timing,stream=package(stage)
        if stage=='reference':
            best=out
            n0,p0=neg,pos
        elif timing and best and len(neg)==len(n0) and len(pos)==len(p0):
            safe=all(a<=b for a,b in zip(neg,n0)) and all(a>=b for a,b in zip(pos,p0))
            better=pos[2]>p0[2] or any(a>b for a,b in zip(pos[-4:],p0[-4:]))
            if safe and better:best,n0,p0=out,neg,pos
        rows.append(f"| {stage} | {pos[1]} | {pos[2]} | {neg[0]} | {pos[-4]} | {pos[-3]} | {max(r['peak_ms'] for r in stream)} | {'pass' if timing else 'review'} |")
    if not best:return
    link=root/'field.tmp'
    if link.is_symlink():link.unlink()
    link.symlink_to(best.name)
    link.replace(root/'field.zip')
    report=f"""# Field test selection | {datetime.now():%d %b %H:%M} IST

Current supervised test package is `{best}`, linked from `runs/night_1218/field.zip`. SHA-256 is `{sha(best)}`.

| Candidate | Public 0 dB /24 | Public −10 dB /24 | Environmental alerts /400 | Single /24 | Single noisy /24 | Server peak ms | Timing and packet checks |
|---|---:|---:|---:|---:|---:|---:|---|
"""+'\n'.join(rows)+"""

Range columns show extra alerts over a matched control at simulated 500 m, assuming +20 dB at 10 m. All listed runs passed a 12-second UDP replay of R001 background and a separate 12-second R008 flight excerpt. Hardware has not been verified. Timing checks flag a peak of 500 ms or higher, invalid synchronization or gaps exceeding 1 percent of received packets. Check on the actual device before relying on it.

The reference stays selected unless a candidate improves weak public audio or modeled single or triple sources and preserves all compared public, background, field-session, noise-control and modeled-range metrics. Figures are development results. The field kit uses the installed array driver's UDP 8088 audio interface. See the included README.md. No deployment changed.
"""
    Path('reports/DEVICE_HANDOFF.md').write_text(report)
    with open('CONTEXT.md','a') as f:
        f.write(f"- {datetime.now():%d %b %H:%M:%S} IST | Field packages checked for {', '.join(ready)}. Selected {best.name} for review. See reports/DEVICE_HANDOFF.md, runs/night_1218/field.zip.\n")
    print(report,flush=True)
previous=None
while datetime.now()<datetime(2026,12,18,10):
    ready=[s for s in stages if (root/('field_'+s)/'stream_results.json').exists()]
    if ready!=previous and 'reference' in ready:
        update(ready)
        previous=ready
    if len(ready)==3:break
    time.sleep(10)
