"""Server-only temporal detector. Carry only past valid features from each individual board."""
import numpy as np, torch
from temporal import LENGTH,restore
from compact import read
from pathlib import Path
from skyear.any_drone import extract
from skyear.presence import WIN,HOP
from skyear.clean_presence import correction,updates
from skyear.physics_ensemble import PhysicsEnsemble
from road_capped import merge

REF=read(Path('runs/physics/config.json'))
UNIT={'traffic_floor':0.,'traffic_high':1.}
def combine(raw,base=None):
    return REF['threshold']+1.4*raw if base is None else merge(base,raw,UNIT,REF)
def unpack(arrays):
    n=max([0]+[1+(len(a)-WIN)//HOP for a in arrays if a is not None])
    mask=np.zeros((n,3),bool)
    loss=np.ones(mask.shape)
    x=np.zeros((*mask.shape,126),'f')
    for j,a in enumerate(arrays):
        if a is None or len(a)<WIN:continue
        z,m,g=extract(a)
        x[:len(z),j],mask[:len(z),j],loss[:len(z),j]=z,m,g
    return x,mask,loss
class History:
    def __init__(self):
        self.net,self.cfg=restore()
    @torch.inference_mode()
    def evidence(self,x,mask):
        # The first six updates use prefixes. Losing a board restarts only its own context.
        output=np.zeros(mask.shape)
        groups=[[] for _ in range(LENGTH+1)]
        for j in range(mask.shape[1]):
            length=0
            for i,ok in enumerate(mask[:,j]):
                if not ok:length=0;continue
                length=min(LENGTH,length+1)
                groups[length].append((i,j))
        for n,items in enumerate(groups):
            if not items:continue
            for start in range(0,len(items),512):
                ii,jj=np.asarray(items[start:start+512]).T
                clips=x[ii[:,None]+np.arange(1-n,1),jj[:,None]]
                z=self.net(torch.as_tensor(clips,dtype=torch.float32))[:,-1].numpy()
                output[ii,jj]=(z-self.cfg['traffic_floor'])/max(.6,self.cfg['traffic_high']-self.cfg['traffic_floor'])
        count=mask.sum(1)
        return np.divide(output.sum(1),count,out=np.full(len(count),np.nan),where=count>0)
class Detector:
    def __init__(self,filtered=False):
        self.config=REF
        self.head=History()
        self.base=PhysicsEnsemble(REF) if filtered else None
    def process(self,arrays,state=None):
        x,v,g=unpack(arrays)
        if self.base is not None:
            z,valid,_,p=self.base.combined(arrays,state.penalties if state is not None else ())
            if not np.array_equal(valid,v):raise ValueError('Inconsistent input masks')
        else:
            z=None
            p=correction(arrays,v) if len(v) else np.empty(0)
        if state is not None:
            if not len(v) or not v.any() or state.previous is None: state.frames=None
            if getattr(state,'frames',None) is not None:
                old,mask=state.frames
                x=np.concatenate([old,x]);vseq=np.concatenate([mask,v])
            else:vseq=v
            state.frames=(x[-(LENGTH-1):].copy(),vseq[-(LENGTH-1):].copy()) if v.any() else None
            raw=self.head.evidence(x,vseq)[-1:] if len(v) else np.empty(0)
        else:raw=self.head.evidence(x,v)
        return combine(raw,z),v,g,p
    def step(self,state,t,arrays):
        if len(arrays)!=3 or any(a is not None and a.shape!=(WIN,9) for a in arrays):
            raise ValueError('Three boards with two seconds each or None expected')
        if getattr(state,'stamp',None) is not None and not 0<t-state.stamp<.95:state.reset()
        state.stamp=t
        y,v,g,p=self.process(arrays,state)
        if not len(y):return state.step(t,np.nan,np.zeros(3,bool),np.ones(3),0.)
        return state.step(t,y[0],v[0],g[0],p[0])
    def replay(self,arrays):
        yield from updates(*self.process(arrays),REF)
