"""Compare frozen models on matched field sessions, public clips, noise and distance sweeps."""
import json
from pathlib import Path
from collections import defaultdict
import torch
import numpy as np
from scipy.special import logit
from evaluate_any import decision, original, load_session, BASE, SPLIT, OUT
from skyear.portable import BinaryForest
from skyear.presence import array_scores
from skyear.any_drone import fuse
from skyear.physics_ensemble import Committee,ensemble_score
import os
from night_mix import ROOT as DATA,NEW
ROOT=DATA/'specialist'
from skyear.weak_presence import load_weak,adjust


def evaluate(primary,aux,x,v):
    scores=committee.evidence(x,v['valid'])
    old=fuse(primary,aux,v['penalty'])
    result=ensemble_score(primary,aux,scores,v['penalty'],cfg)
    prob=array_scores(specialist,x,v['valid'])
    result=adjust(result,prob,v['penalty'],cfg)
    summary=dict(previous=decision(old,v,BASE),ensemble=decision(result,v,cfg),
                 windows=len(result),blind=int((~v['valid'].any(1)).sum()))
    if np.isfinite(scores).any():
        summary['median_neural']=round(float(np.nanmedian(scores)),3)
    return summary


def field():
    rows={}
    with np.load(OUT/'field_logits.npz') as aux:
        for sid in SPLIT['test']+[f'R{i:03d}' for i in range(1,13)]:
            data=load_session(sid)
            info=evaluate(original(sid),aux[sid],data['x'],data)
            info['fit']=sid in NEW
            rows[sid]=info
            print(sid[:32],info.get('median_neural'),*(info[k]['active'] for k in ('previous','ensemble')),info['ensemble']['starts'])
    return rows


def additional():
    rows={}
    clf=BinaryForest(cfg['auxiliary'])
    for p in sorted((ROOT/'extra_scores').glob('*.npz')):
        with np.load(p) as src,np.load(ROOT/'additional'/p.name) as f:
            data=dict(f)
            aux=logit(np.clip(array_scores(clf,data['x'],data['valid']),.005,.995))
            info=evaluate(src['raw'],aux,data['x'],data)
            meta=json.loads(str(data['info']))
            rows[meta['folder']]=dict(meta,**info)
    return rows


def scenes(kind):
    with np.load(OUT/f'{kind}_scores.npz') as f:
        data=dict(f)
    meta=json.loads(str(data['meta']))
    rows=[]
    if kind=='stress':
        baseline=json.loads(Path('reports/hybrid_stress.json').read_text())['rows']
    for path in sorted((OUT/'scenes').glob(kind+'_*.npz')):
        with np.load(path) as f:
            xx=f['x']
        if kind=='range':
            with np.load(OUT/'baseline'/'scenes'/path.name) as f:
                logits=f['raw']
        for j,x in enumerate(xx):
            i=len(rows)
            v={k:data[k][i] for k in ('valid','gaps','penalty')}
            if kind=='range':
                primary=logits[j]
            else:
                alpha=BASE['alpha']
                s=np.asarray(baseline[i]['scores'],dtype=float)
                prev=np.r_[np.nan,s[:-1]]
                primary=np.where(np.isfinite(prev),(s-(1-alpha)*prev)/alpha,s)
            r=evaluate(primary,data['raw'][i],x,v)
            rows.append(dict(meta[i],**r))
    assert len(rows)==len(meta)
    return rows


def summarize(rows):
    controls={(r['event'],r['noise']):r for r in rows if r['count']==0}
    groups=defaultdict(list)
    for r in rows:
        groups[r['noise'] is not None,r.get('meters',0),r['count'],r.get('reference_db',0)].append(r)
    result=[]
    for (noise,d,n,db),group in sorted(groups.items()):
        line=dict(noisy=noise,meters=d,count=n,reference_db=db,total=len(group))
        for key in ('previous','ensemble'):
            line[key]=sum(r[key]['alert'] for r in group)
            line[key+'_new']=sum(r[key]['alert'] and not controls[r['event'],r['noise']][key]['alert'] for r in group)
        result.append(line)
        if d in (0,500):
            print(line)
    return result


if __name__=='__main__':
    import sys
    torch.set_num_threads(2)
    cfg=json.loads((ROOT/'config.json').read_text())
    committee=Committee(cfg)
    specialist=load_weak(cfg)
    if '--additional' in sys.argv:
        (ROOT/'unverified.json').write_text(json.dumps(additional(),indent=1,allow_nan=False))
        sys.exit()
    results=dict(field=field(),stress=scenes('stress'))
    stats={}
    for k in (10,0,-10,'esc50'):
        group=[r for r in results['stress'] if ('esc50' if r['id']>=1000 else r['db'])==k]
        stats[str(k)]={m:sum(r[m]['alert'] for r in group) for m in ('previous','ensemble')}
        print(k,stats[str(k)])
    results['range']=scenes('range')
    summary=dict(field=results['field'],stress=stats,range=summarize(results['range']))
    prior=json.loads((OUT/'metrics.json').read_text())
    for key in ('stress','range'):
        ref=prior[key] if key=='stress' else prior[key]['rows']
        assert all(a['previous']==b['combined'] for a,b in zip(results[key],ref))
    (ROOT/'metrics.json').write_text(json.dumps(results,indent=1,allow_nan=False))
    (ROOT/'summary.json').write_text(json.dumps(summary,indent=1,allow_nan=False))
