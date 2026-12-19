"""Read original partitions once. Never use test or calibration blocks for training."""
from pathlib import Path
import json, numpy as np
from collections import Counter
import time,hashlib
from any_mix import BANK,SPLIT,OUT
from night_mix import NEW
ROOT=Path('runs/million_1218')
parts=[('night_1218',1024,8,250),('physics',144,8,250),('traffic_1218',88,8,100),('climate_1218',132,12,100),('million_1218',300,20,100)]
def writez(dest,**data):
    tmp=dest.with_suffix('.tmp')
    with tmp.open('wb') as f:np.savez(f,**data)
    tmp.replace(dest)
def main():
    with np.load(BANK) as f:folds=f['folds']
    seen=set()
    hashes=set()
    report={}
    for family,num,start,batch in parts:
        totals=Counter()
        counts=Counter()
        piles={'train':[],'val':[],'test':[]}
        for j in range(num):
            path=Path('runs')/family/'blocks'/f'{j:03d}.npz'
            if family=='million_1218':
                for _ in range(1200):
                    if path.exists():break
                    time.sleep(2)
            with np.load(path) as f:
                meta=json.loads(str(f['meta']))
                x=f['x']
            assert len(meta)==batch and x.shape==(batch,3,126) and np.isfinite(x).all()
            split='train' if j>=start else 'test' if family=='million_1218' and j<10 else 'val'
            totals[split]+=len(x)
            for k,r in enumerate(meta):
                allowed=SPLIT['test' if split=='test' else 'train']
                assert r['background'] in allowed+['check_2'],(family,j,r['background'])
                assert r['seed'] not in seen
                seen.add(r['seed'])
                h=hashlib.blake2b(x[k].tobytes(),digest_size=16).digest()
                assert h not in hashes,(family,j,k)
                hashes.add(h)
                assert all(s in SPLIT['train']+NEW for s in r['sources'] if '__' in s or s.startswith('R'))
                if r['noise'] is not None:
                    fold=folds[r['noise']]
                    assert (fold<=3 if split=='train' else fold==(4 if split=='val' else 5))
                assert 10<=r['near']<r['far']<=500 and np.isfinite(r['snr']).all() and r['snr'][0]<r['snr'][1]
                if split=='train':
                    counts['500m']+=int(r['far']==500)
                    counts['multiple']+=int(len(r['sources'])>1)
                    counts['esc50']+=int(r['noise'] is not None)
                    counts['wind']+=int(r.get('wind_db',r.get('wind')) is not None)
                    counts['recorded_source']+=int(any('__' in s or s.startswith('R') for s in r['sources']))
                    counts['site']+=int(r['background']=='check_2')
                    counts['weather']+=int('temperature_c' in r)
                    if 'temperature_c' in r:
                        assert -10<=r['temperature_c']<=45 and 15<=r['rh_pct']<=95
                    if r.get('vehicle','none')!='none':counts[r['vehicle']]+=1
                    if isinstance(r.get('machine'),str) and r['machine']!='none':counts[r['machine']]+=1
            info=np.array([[*r['snr'],r['near'],r['far'],len(r['sources']),r.get('temperature_c',-99),r.get('rh_pct',-99),r['background']=='check_2'] for r in meta],dtype='f')
            piles[split].append((x,info))
        report[family]=dict(totals=totals,counts=counts)
        for name,blocks in piles.items():
            if blocks:
                x,m=map(np.concatenate,zip(*blocks))
                writez(ROOT/f'{family}_{name}.npz',x=x,meta=m)
        print(family,totals,flush=True)
    xs=[];ys=[];ws=[]
    for sid in SPLIT['train']+NEW+['check_2']:
        site=sid=='check_2'
        with np.load('runs/traffic_1218/data/check_2.npz' if site else OUT/'features'/(sid+'.npz')) as f:
            n=27 if site else len(f['x'])
            v=f['x'][:n][f['valid'][:n]]
        xs.append(v)
        ys.extend([int(sid in NEW or '__drone__' in sid)]*len(v))
        ws.extend([(2 if sid in NEW or site else 1)/len(v)]*len(v))
    y=np.asarray(ys,dtype='f')
    w=np.asarray(ws,dtype='f')
    for cls in (0,1):w[y==cls]/=w[y==cls].sum()
    writez(ROOT/'real.npz',x=np.concatenate(xs),y=y,w=w)
    summary={k:3*sum(v['totals'][k] for v in report.values()) for k in ('train','val','test')}
    assert summary['train']==1008000 and len(seen)==len(hashes)==sum(summary.values())//3
    summary.update(real=len(y),unique_triplets=len(seen),families=report)
    (ROOT/'dataset.tmp').write_text(json.dumps(summary,indent=2))
    (ROOT/'dataset.tmp').replace(ROOT/'dataset.json')
    print(summary['train'],summary['val'],summary['test'],len(y),flush=True)
if __name__=='__main__':main()
