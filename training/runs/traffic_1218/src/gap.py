import sys,json,time,os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from skyear.physics_ensemble import PhysicsEnsemble
from skyear.pkt import REC,SYNC
from skyear.presence import WIN,HOP
from skyear.any_drone import features
from skyear.clean_presence import updates,correction
from skyear.hybrid import Hybrid
from skyear.physics_ensemble import ensemble_score
from skyear.presence import array_scores
from scipy.special import logit
root=Path(sys.argv[1]).resolve()
out=Path(sys.argv[2]).resolve()
out.mkdir(exist_ok=True,parents=True)
boards=['A8','B2','C9']
def init():
 global detector
 torch.set_num_threads(1)
 detector=PhysicsEnsemble(json.loads(Path('runs/physics/config.json').read_text()))
def audio(p):
 if not p.exists() or p.stat().st_size<1048:return None,{}
 data=np.memmap(p,dtype=REC,mode='r',shape=p.stat().st_size//1048)
 a=data['p']
 ok=(a[:,:4]==SYNC).all(1)
 seq=a[:,4:8].copy().view('<u4')[:,0].astype('int64')[ok]
 if not len(seq):return None,{}
 d=np.diff(seq)%(1<<32)
 discontinuities=int(((d>400000)|(d==0)).sum())
 idx=np.r_[0,np.cumsum(np.where((d>0)&(d<=400000),d,1))]
 info=dict(n=len(a),invalid=int((~ok).sum()),gaps=int(idx[-1]+1-len(idx)),breaks=discontinuities,span=float(data['t'][-1]-data['t'][0]),start=float(data['t'][0]))
 if discontinuities or idx[-1]>max(len(a)*2,8000):return None,info
 x=np.zeros((idx[-1]+1,4,9),dtype='float16')
 ids=np.flatnonzero(ok)
 for i in range(0,len(ids),32000):
    jj=ids[i:i+32000]
    raw=a[jj,16:].copy().view('<i2').reshape(-1,4,128)
    loc=idx[i:i+len(jj)]
    x[loc,:,0]=raw.mean(-1,dtype='f')
    x[loc,:,1:]=raw[:,:,[0,18,36,54,73,91,109,127]]
 return x.reshape(-1,9),info
def score(p):
 name=p.name
 dest=out/(name+'.npz')
 if dest.exists():return name+' already done'
 arrays=[]; qc={}
 for board in boards:
    a,qc[board]=audio(p/(board+'.pkt'))
    arrays.append(a)
 (out/(name+'.json')).write_text(json.dumps(qc,indent=2))
 starts=[v['start'] for v in qc.values() if 'start' in v]
 if starts and max(starts)-min(starts)>.01:
    for j,(a,v) in enumerate(zip(arrays,qc.values())):
        if a is None:continue
        delay=round((v['start']-min(starts))*16000)
        arrays[j]=np.pad(a,((delay,0),(0,0))) if delay<80000 else None
 if name=='check_2':
    for b,a in zip(boards,arrays):
        if a is not None:np.save(out/(b+'.npy'),a)
 n=max([0]+[1+(len(a)-WIN)//HOP for a in arrays if a is not None])
 if n<1:return name+' short or discontinuous'
 pieces=[]
 for i in range(0,n,40):
    chunk=[None if a is None or len(a)<i*HOP+WIN else a[i*HOP:(i+39)*HOP+WIN] for a in arrays]
    raw,valid,lost=Hybrid.score(detector,chunk)
    x=np.zeros((*valid.shape,126),'f')
    for j,a in enumerate(chunk):
        for k in np.flatnonzero(valid[:,j]):x[k,j]=features(a[k*HOP:k*HOP+WIN])
    pen=correction(chunk,valid)
    aux=logit(np.clip(array_scores(detector.aux,x,valid),.005,.995))
    neural=detector.committee.evidence(x,valid)
    pieces.append((x,valid,lost,raw,aux,neural,pen))
 x,v,l,r,u,h,g=[np.concatenate(z) for z in zip(*pieces)]
 z=ensemble_score(r,u,h,g,detector.config)
 rows=list(updates(z,v,l,g,detector.config))
 np.savez_compressed(dest,x=x,valid=v,gaps=l,primary=r,aux=u,neural=h,penalty=g,base=z,alarm=[s['alarm'] for s in rows],scores=[s['score'] if s['score'] is not None else np.nan for s in rows])
 return (name,n,sum(s['alarm'] for s in rows),sum(s['state']=='BLIND' for s in rows))
if __name__=='__main__':
 sources=sorted(root.glob('raw_*030909PM'))+list(root.glob('check_2'))
 with ProcessPoolExecutor(min(len(sources),7),initializer=init) as pool:
    for r in pool.map(score,sources):print(r,flush=True)
