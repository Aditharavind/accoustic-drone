from evaluate import Bench,data,archive,SPLIT,D,K,json,time
from pathlib import Path
from engine import *
from filtered import history_score,margin,logits,load,DEST as PREV
CHANGE=Path('runs/change_1218')
def save(key,value):
    p=ROOT/(key+'.json')
    p.with_suffix('.tmp').write_text(json.dumps(value,allow_nan=False,indent=1))
    p.with_suffix('.tmp').replace(p)
def load_batch(folder,key,i,stop):
    rows=[];metadata=[]
    for j in range(i,stop):
        p=folder/'cache'/f'{key}_{j:04}.npz'
        if not p.is_file():raise FileNotFoundError(str(p))
        q=archive(p) if key=='challenge' else data(p)
        metadata+=json.loads(str(q.pop('meta')))
        rows.append(q)
    return {k:np.concatenate([r[k] for r in rows]) for k in rows[0]},metadata
def predict(z,good,nets):
    out=np.full((*good.shape,2),-np.inf,dtype='f')
    if good.shape[-1]<=GAP:return out
    usable=np.lib.stride_tricks.sliding_window_view(good,GAP+1,axis=-1).all(-1)
    if usable.any():
        a=z[...,:-GAP,:,:][usable];b=z[...,GAP:,:,:][usable]
        out[...,GAP:,:][usable]=raw(nets,a,b)
    return out
def peak(values,cfg):
    z=mix(values,cfg)
    safe=np.pad(z,[(0,0)]*(z.ndim-1)+[(2,0)],constant_values=-np.inf)
    b,c=safe[...,1:-1],safe[...,:-2]
    # Require contiguous valid comparisons. The second highest of three is the vote threshold.
    return np.where(np.isfinite(z)&np.isfinite(b),np.maximum(np.minimum(z,b),np.minimum(c,np.maximum(z,b))),-np.inf)
def apply(a,good,votes,cfg):
    extra=votes>cfg['threshold']
    result=np.zeros_like(a)
    length=np.zeros(a.shape[:-1],int)
    for i in range(a.shape[-1]):
        ok=good[...,i]
        length=np.where(a[...,i]&ok,length+1,0)
        result[...,i]=extra[...,i]|(a[...,i]&(~ok|(length>=cfg['consecutive'])|result[...,i-1]))
    return result
def metric(y,meta):
    control=y[:,0].any(-1)
    pos=y[:,1:]
    if 'start' in meta[0]:
        start=np.array([m['start'] for m in meta])[:,None,None]
        t=np.arange(y.shape[-1])/2+2
        during=(t>start)&(t<=start+5)
    else:
        start=0
        t=np.arange(y.shape[-1])/2+2
        during=True
    gross=(pos&during).any(-1)
    onset=pos&~np.pad(pos[...,:-1],[(0,0),(0,0),(1,0)])&during
    credited=onset.any(-1)&~control[:,None]
    delay=np.where(credited,t[onset.argmax(-1)]-np.asarray(start).reshape(-1,1),np.nan)
    return control,gross,credited,delay
class Trial:
    def __init__(self):
        self.nets=models();self.base=Bench();self.net=load()
        self.cut=read(PREV/'config.json')['balanced']['cut']
    def score(self,x,precomputed=None):
        clean=x['valid'].all(-1)&(x['gaps'].max(-1)<=.01)
        if precomputed is None:
            u=self.base.run(x)['current']
            z=history_score(margin(logits(self.net,x['fine'])),clean)
            a=u&(z<=self.cut)
        else:a=precomputed
        assert not (a&~x['valid'].any(-1)).any()
        return a,clean,predict(x['fine'],clean,self.nets)
    def groups(self,key,folder,n):
        prior=PREV/'cache'/(key+'_scores.npz')
        prev=data(prior) if prior.is_file() else None
        if prev is not None:
            base=prev['a']&(prev['f']<=self.cut)
            previous_meta=json.loads(str(prev['meta']))
        out=[];meta=[]
        for i in range(0,n,8):
            row,m=load_batch(folder,key,i,min(n,i+8))
            old=base[len(meta):len(meta)+len(m)] if prev is not None else None
            z=self.score(row,old if i else None)
            if old is not None and i==0:assert np.array_equal(old,z[0]),key
            meta+=m;out.append(z)
            if i%64==0:print(key,i,n)
        assert len(set(m['seed'] for m in meta))==len(meta)
        if prev is not None:assert meta==previous_meta
        a,good,s=[np.concatenate(q) for q in zip(*out)]
        np.savez(ROOT/'cache'/(key+'_pred.npz'),a=a,good=good,s=s,meta=json.dumps(meta))
        return a,good,s,meta
    def calibration(self):
        a,good,s,meta=self.groups('dynamic',PREV,288)
        extra=[]
        for i in range(0,100,5):
            x,_=load_batch(CHANGE,'cal',i,i+5)
            extra.append(predict(x['fine'],x['valid'].all(-1),self.nets))
        noise=np.concatenate(extra)
        real=[]
        for sid in SPLIT['calibration']+['R001','check_2']:
            x=archive(D/'cache'/('real_'+sid+'.npz'))
            sl=slice(60) if sid=='R001' else slice(28,39) if sid=='check_2' else slice(None)
            real.append(predict(x['fine'][sl],x['valid'][sl].all(-1)&(x['gaps'][sl].max(-1)<=.01),self.nets))
        c,g,h,_=metric(a,meta)
        print('original',c.sum(),g.sum(0),h.sum(0))
        choices=[]
        for alpha in (.25,.5,.75):
            cfg=dict(alpha=alpha)
            control=np.sort(peak(noise,cfg).max(axis=-1).flatten())
            real_max=max(float(peak(row,cfg).max()) for row in real)
            votes=peak(s,cfg)
            for allow in (0,2,4,8,14,22):
                threshold=max(real_max+.03,float(control[-1-allow])+.001)
                for count in (1,2,3):
                    rule=dict(alpha=alpha,threshold=threshold,consecutive=count)
                    y=apply(a,good,votes,rule)
                    f,q,r,_=metric(y,meta)
                    report=dict(**rule,activated=int((control>threshold).sum()),real_peak=real_max,controls=int(f.sum()),weak=int(r[:,0].sum()),equal=int(r[:,1].sum()),lost=(h&~r).sum(0).tolist(),gross=q.sum(0).tolist())
                    choices.append(report)
        def quality(row):
            return 2*row['weak']+row['equal']-2*row['controls']-.55*sum(row['lost'])-.2*row['activated']
        eligible=[r for r in choices if r['controls']<=int(c.sum()) and r['activated']<=4 and r['consecutive']<=2]
        alt=[r for r in choices if r['controls']<=int(c.sum())+9 and r['consecutive']==1 and r['activated']<=14]
        candidate=max(eligible,key=quality)
        sensitive=max(alt,key=lambda r:2*r['weak']+r['equal']-.45*r['controls'])
        settings=dict(candidate=candidate,sensitive=sensitive,base=dict(controls=int(c.sum()),weak=int(h[:,0].sum()),equal=int(h[:,1].sum())))
        save('sweep',choices);save('settings',settings);print(settings)
if __name__=='__main__':Trial().calibration()
