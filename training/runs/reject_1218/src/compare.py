"""Held-out comparison after calibration. No test-dependent tuning."""
from calibrate import *
import csv
def store(stem,obj):
    (DEST/(stem+'.json')).write_text(json.dumps(obj,indent=1))
class Compare(Run):
    def __init__(self):
        super().__init__()
        self.cfg=read(DEST/'config.json')
        assert self.cfg['sha256']==digest(DEST/'traffic.pt')
    prefix=''
    def flags(self,a,f):
        return dict(prior=a,**{p:a&(f<=self.cfg[p]['cut']) for p in ['balanced','strict']})
    def scenes(self,split,n,root):
        a,f,meta=self.groups(split,n,root)
        flags=self.flags(a,f)
        labels=dict(finalroad=['weak','equal'],unseen=['weak','equal'],dynamic=['weak','equal'],road=['weak','equal'],entry=['weak','equal'],pure=['drone_only','weak','equal'],
                    far=['ref20','ref30'],challenge=['weak','equal','loud'],esc=[])[split]
        positive=[2,3,4] if split=='pure' else list(range(1,a.shape[1]))
        ctrls=[0,1] if split=='pure' else [0]
        paired=[0,1,1] if split=='pure' else [0]*len(positive)
        timed=split in ['road','entry','far','dynamic','unseen','finalroad']
        if timed:
            t=2.+np.arange(a.shape[-1])*.5
            start=np.array([m.get('start',3.) for m in meta])[:,None]
            during=(t>start)&(t<=start+5)
        def metrics(s):
            if timed:
                assert not ((s!=s[:,:1])&(t<=start)[:,None,:]).any()
            controls=s[:,ctrls].any(-1)
            y=s[:,positive]
            hit=(y&during[:,None,:]).any(-1) if timed else y.any(-1)
            onset=y&~np.pad(y[:,:,:-1],[(0,0),(0,0),(1,0)])
            if timed:onset&=during[:,None,:]
            good=onset.any(-1)&~controls[:,paired]
            delay=np.where(good,(t[onset.argmax(-1)]-start if timed else 2.+onset.argmax(-1)/2.),np.nan)
            return controls,hit,good,delay
        res={k:metrics(s) for k,s in flags.items()}
        def report(idx):
            summary={}
            for k,(ctrl,hit,good,delay) in res.items():
                ref=res['prior']
                summary[k]=dict(n=int(idx.sum()),control=ctrl[idx].sum(0).tolist(),gross=hit[idx].sum(0).tolist(),
                    credited=good[idx].sum(0).tolist(),lost_credit=(ref[2]&~good)[idx].sum(0).tolist(),
                    new_credit=(good&~ref[2])[idx].sum(0).tolist(),
                    median_s=[float(np.nanmedian(x)) if np.isfinite(x).any() else None for x in delay[idx].T])
                if split=='pure':
                    summary[k]['new_traffic_alert']=int((ctrl[idx,1]&~ctrl[idx,0]).sum())
            return summary
        result=dict(positive=labels,all=report(np.ones(len(meta),dtype=bool)))
        for key in ['kind','count']:
            for val in sorted(set(m.get(key) for m in meta)-{None}):
                result[key+'_'+str(val)]=report(np.array([m.get(key)==val for m in meta]))
        if split in ['road','entry','far']:
            old=read(ROOT/(split+'_detail.json'))
            assert len(old)==len(meta)
            for i,r in enumerate(old):
                ctrl,hit,good,delay=res['prior']
                assert r['seed']==meta[i]['seed'] and r['current']['control']==ctrl[i,0]
                assert r['current']['delay']==[float(x) if np.isfinite(x) else None for x in delay[i]],(split,i,r,delay[i])
        store(self.prefix+split+'_results',result)
        print(split,result['all'])
    def actual(self,field):
        ref=read(ROOT/('field_results.json' if field else 'recordings.json'))
        seg={s['key']:s['start'] for s in read(D/'segments.json')}
        out={};rows=[]
        for k in ref:
            name=k if field else 'real_'+('R001' if k=='R001b' else k.split('@')[0])
            v=archive(D/'cache'/(name+'.npz'))
            sl=slice(66,None) if k=='R001b' else slice(44,None) if k=='check_2@test' else slice(None)
            v={key:a[sl] for key,a in v.items()}
            a,f=self.score(v,verify=k in ('R008','R001b'))
            assert ref[k]['current']==int(a.sum()),(k,ref[k],a.sum())
            flags=self.flags(a,f)
            out[k]=dict(n=len(a),blind=int((~v['valid'].any(-1)).sum()),**{p:int(y.sum()) for p,y in flags.items()})
            if field:
                for i,m in enumerate(v['valid']):
                    rows.append([k[6:],round(seg.get(k,0.)+2+i*.5,3),int(m.sum()),*[int(y[i]) if m.any() else '' for y in flags.values()]])
        store(self.prefix+('field_results' if field else 'recordings'),out)
        if field:
            with open(DEST/(self.prefix+'field_comparison.csv'),'w') as fd:
                w=csv.writer(fd);w.writerow(['session','relative_s','arrays_used',*flags.keys()]);w.writerows(rows)
        print('field' if field else 'recorded',{k:sum(r[k] for r in out.values()) for k in list(out.values())[0]})
if __name__=='__main__':
    import sys
    b=Compare()
    for key in sys.argv[1:]:
        if key in ['field','recorded']:b.actual(key=='field')
        else:b.scenes(key,*dict(unseen=(288,DEST),finalroad=(288,DEST),road=(288,ROOT),far=(96,ROOT),entry=(144,D),pure=(144,DEST),esc=(100,D),challenge=(144,D))[key])
