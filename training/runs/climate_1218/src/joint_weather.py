"""Paired event comparisons. Do not combine repeats of the same source as independent trials."""
from pathlib import Path
import json, numpy as np, torch
from skyear.physics_ensemble import Committee
from skyear.clean_presence import updates
from road_capped import merge
torch.set_num_threads(2)
D=Path('runs/climate_1218')
R=Path('runs/traffic_1218')
def read(p):return json.loads(p.read_text())
ref=read(Path('runs/physics/config.json'))
configs={'traffic':read(R/'config.json'),'climate':read(D/'config.json')}
models={key:Committee(cfg) for key,cfg in configs.items()}
from joint import Joint
models["climate"]=Joint(configs["climate"])
def score(v):
    base=v['base']
    z={'reference':base}
    for key,m in models.items():
        val=m.evidence(v['x'],v['valid'])
        z[key]=merge(base,val,configs[key],ref)
    result={}
    for key,values in z.items():
        rows=list(updates(values,v['valid'],v['gaps'],v['penalty'],ref))
        assert not any(r['state']=='BLIND' for r in rows)
        result[key]=any(r['alarm'] for r in rows)
    return result
def load(path):
    with np.load(path) as f:
        data=dict(f)
    row=json.loads(str(data.pop('meta')))
    row['alerts']=[score({k:a[i] for k,a in data.items()}) for i in range(len(data['base']))]
    return row
def count(rows):
    stats=dict(n=len(rows))
    for key in ('reference','traffic','climate'):
        yes=np.array([[r[key] for r in v['alerts']] for v in rows])
        stats[key]=dict(controls=int(yes[:,0].sum()),hits=yes[:,1:].sum(0).tolist(),added=(yes[:,1:]&~yes[:,:1]).sum(0).tolist())
    return stats
rows=[load(p) for p in sorted((D/'heldout').glob('*.npz'))]
assert len(rows)==168
results={}
for c,rh in sorted(set((r['temp'],r['rh']) for r in rows)):
    v=[r for r in rows if r['temp']==c and r['rh']==rh and not r['real_tool']]
    assert len(v)==24
    results[f'{c}C_{rh}RH']=count(v)
results['recordings']=count([r for r in rows if r['real_tool']])
results['synthetic']=count([r for r in rows if not r['real_tool']])
for k in sorted(set(row['kind'] for row in rows)):
    results[k]=count([r for r in rows if r['kind']==k])
for k,v in results.items():print(k,v['n'],[(v[m]['controls'],v[m]['added']) for m in ('reference','traffic','climate')],flush=True)
(D/'joint_weather.json').write_text(json.dumps(dict(summary=results,rows=rows),indent=1))
