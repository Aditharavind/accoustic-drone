import numpy as np,torch,json
from pathlib import Path
from collections import defaultdict
from skyear.physics_ensemble import Committee,ensemble_score
from skyear.clean_presence import updates
from road_capped import merge
import evaluate_physics as ep
D=Path('runs/traffic_1218')
ref=json.loads(Path('runs/physics/config.json').read_text())
W=Path('runs/climate_1218')
cfg=json.loads((W/'config.json').read_text())
torch.set_num_threads(2)
from joint import Joint
model=Joint(cfg)
old=Committee(ref)
def compare(base,x,v):
    z=model.evidence(x,v['valid'])
    result=[]
    for a in (base,merge(base,z,cfg,ref)):
        rows=list(updates(a,v['valid'],v['gaps'],v['penalty'],ref))
        result.append(dict(alert=any(r['alarm'] for r in rows),onsets=sum(r['alarm_onset'] for r in rows),active=sum(r['alarm'] for r in rows),n=len(rows),blind=sum(r['state']=='BLIND' for r in rows)))
    return dict(reference=result[0],road=result[1])
def evaluate(primary,aux,x,v):
    base=ensemble_score(primary,aux,old.evidence(x,v['valid']),v['penalty'],ref)
    r=compare(base,x,v)
    return dict(r,previous=r['reference'],ensemble=dict(r['road'],starts=r['road']['onsets']))
def replay():
    result={}
    for p in sorted(list((D/'data').glob('*.npz'))+list((D/'gap').glob('*.npz'))):
        with np.load(p) as f: v=dict(f)
        if p.stem=='check_2':
            tail={k:a[44:] for k,a in v.items()}
            result['check_2_test_last8s']=compare(tail['base'],tail['x'],tail)
        result[p.stem]=compare(v['base'],v['x'],v)
    return result
def held():
    results=[]
    paths=sorted((D/'heldout').glob('*.npz'))
    assert len(paths)==48
    for p in paths:
        with np.load(p) as f:
            data=dict(f)
        row=json.loads(str(data.pop('meta')))
        for i,k in enumerate(['control','-10','0','10']):
            v={key:value[i] for key,value in data.items()}
            row[k]=compare(v['base'],v['x'],v)
        results.append(row)
    return results
def counts(rows):
    return {m:dict(controls=sum(r['control'][m]['alert'] for r in rows),
        extra={k:sum(r[k][m]['alert'] and not r['control'][m]['alert'] for r in rows) for k in ('-10','0','10')},
        total={k:sum(r[k][m]['alert'] for r in rows) for k in ('-10','0','10')}) for m in ['reference','road']}
if __name__=='__main__':
    out=dict(field_today=replay(),traffic=held())
    out['traffic_summary']={k:counts([r for r in out['traffic'] if r['site']==site]) for k,site in [('other',False),('today',True)]}
    print(out['traffic_summary'],out['field_today'],flush=True)
    ep.evaluate=evaluate
    out['field']=ep.field()
    out['stress']=ep.scenes('stress')
    out['stress_summary']={}
    for k in (10,0,-10,'esc50'):
        group=[r for r in out['stress'] if ('esc50' if r['id']>=1000 else r['db'])==k]
        out['stress_summary'][str(k)]={m:sum(r[m]['alert'] for r in group) for m in ('reference','road')}
    print(out['stress_summary'],flush=True)
    out['range']=ep.summarize(ep.scenes('range'))
    (W/'joint_legacy.tmp').write_text(json.dumps(out,indent=1,allow_nan=False))
    (W/'joint_legacy.tmp').replace(W/'joint_legacy.json')
