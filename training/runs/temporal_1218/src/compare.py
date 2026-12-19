"""Repeated development replays. Do not treat those as the new sealed test."""
import json,torch,numpy as np
from pathlib import Path
from compact import Heads,read
from temporal import D
from stream import History
from road_capped import merge
from skyear.clean_presence import updates
from skyear.physics_ensemble import Committee,ensemble_score
from joint import Joint
import evaluate_physics as ep
torch.set_num_threads(2)
T=Path('runs/traffic_1218')
C=Path('runs/climate_1218')
ref=read(Path('runs/physics/config.json'))
old=Committee(ref)
cc=read(C/'config.json')
jc=Joint(cc)
heads={'pair':Heads(['mlp','transformer']),'temporal':History()}
std=dict(traffic_floor=0.,traffic_high=1.)
def compare(base,x,v):
    mask=v['valid']
    raw={k:m.evidence(x,mask) for k,m in heads.items()}

    joint=jc.evidence(x,mask)
    z={'reference':base,'joint':merge(base,joint,cc,ref)}
    for k,s in raw.items():
        z[k]=ref['threshold']+1.4*s
        z[k+'_filter']=merge(base,s,std,ref)
    r={}
    for k,score in z.items():
        rows=list(updates(score,mask,v['gaps'],v['penalty'],ref))
        r[k]=dict(alert=any(a['alarm'] for a in rows),active=sum(a['alarm'] for a in rows),n=len(rows),starts=sum(a['alarm_onset'] for a in rows))
    return r
def evaluate(primary,aux,x,v):
    base=ensemble_score(primary,aux,old.evidence(x,v['valid']),v['penalty'],ref)
    r=compare(base,x,v)
    return dict(r,previous=r['reference'],ensemble=r['pair'])
def held(dirname):
    out=[]
    for p in sorted((dirname/'heldout').glob('*.npz')):
        with np.load(p) as f:data=dict(f)
        meta=json.loads(str(data.pop('meta')))
        levels=[]
        for i in range(len(data['base'])):
            v={k:a[i] for k,a in data.items()}
            row=compare(v['base'],v['x'],v)
            levels.append({k:r['alert'] for k,r in row.items()})
        out.append(dict(meta,levels=levels))
    return out
def summarize(rows):
    out={}
    for k in rows[0]['levels'][0]:
        y=np.array([[a[k] for a in r['levels']] for r in rows])
        out[k]=dict(n=len(y),controls=int(y[:,0].sum()),hits=y[:,1:].sum(0).tolist(),added=(y[:,1:]&~y[:,:1]).sum(0).tolist())
    return out
def main():
    ep.evaluate=evaluate
    field=ep.field()
    stress=ep.scenes('stress')
    traffic=held(T)
    weather=held(C)
    assert len(traffic)==48 and len(weather)==168
    with np.load(T/'data/check_2.npz') as f:
        v={k:a[44:] for k,a in f.items()}
        site=compare(v['base'],v['x'],v)
    summary={}
    for name,rows in [('road_site',[r for r in traffic if r['site']]),('road_other',[r for r in traffic if not r['site']]),('machinery',[r for r in weather if not r['real_tool']]),('recorded_tools',[r for r in weather if r['real_tool']])]:
        summary[name]=summarize(rows)
    for k in site:
        by=summarize_stress(k,stress)
        by['dec7_flights']=sum(v[k]['alert'] for n,v in field.items() if '__drone__' in n)
        by['dec7_background']=sum(v[k]['alert'] for n,v in field.items() if '__background__' in n)
        by['generator']=field['R001'][k]['active']
        by['site_tail']=site[k]['active']
        summary[k]=by
        print(k,by,'road',summary['road_site'][k]['controls'],'machinery',summary['machinery'][k],flush=True)
    check=read(Path('runs/million_1218/development.json'))
    assert check['pair']==summary['pair']
    assert summary['reference']['0']==21 and summary['reference']['esc50']==60
    assert summary['machinery']['joint']['added']==[23,107,131,52]
    (D/'eval_detail.json').write_text(json.dumps(dict(field=field,traffic=traffic,weather=weather,stress=stress),allow_nan=False))
    (D/'development.json').write_text(json.dumps(summary,indent=1))
def summarize_stress(k,stress):
    return {str(db):sum(r[k]['alert'] for r in stress if ('esc50' if r['id']>=1000 else r['db'])==db) for db in [-10,0,10,'esc50']}
if __name__=='__main__':main()
