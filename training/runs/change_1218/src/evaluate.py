"""Compare identical audio and receiver update order across all profiles."""
import json,time,csv
from pathlib import Path
from online import *
from integrate import Engines,replay_scores
from any_mix import SPLIT
import torch
torch.set_num_threads(3)
torch.set_num_interop_threads(1)
torch.set_flush_denormal(True)
K=Path('runs/kalman_1218')
def data(p):
    with np.load(p) as f:return dict(f)
def archive(p):
    v=data(p)
    a=data(K/'cache'/p.name)
    assert np.array_equal(v['valid'],a['valid'])
    return dict(a,fine=v['fine'])
modes=('previous','snapshot','current')
def assess(dataset,runs):
    n=len(runs)
    q={}
    for k in modes:
        r=[row[k] for row in runs]
        t={}
        for j,label in enumerate(['weak','equal']):
            times=[a['delay'][j] for a in r if a['delay'][j] is not None]
            t[label]=dict(detected=len(times),median_delay=float(np.median(times)) if times else None)
        q[k]=dict(n=n,controls=sum(a['control'] for a in r),**t)
    return q
class Bench:
    def __init__(self):
        self.classifiers={name:load_model(name) for name in modes[1:]}
        self.eng=Engines()
        self.cfg=read(D/'config.json')['selected']
    def run(self,v,verify=False):
        shape=v['valid'].shape
        n=shape[-2]
        z=self.eng.predict(v)
        seq={k:a.reshape(-1,n,*a.shape[len(shape)-1:]) for k,a in z.items()}
        seq['fine']=v['fine'].reshape(-1,n,16,1024)
        good=seq['valid'].all(-1)&(seq['gaps'].max(-1)<=.01)
        pairs=np.lib.stride_tricks.sliding_window_view(good,LAG+1,axis=1).all(-1) if n>LAG else np.zeros((len(good),0),bool)
        out={k:np.zeros_like(good) for k in modes}
        for i in range(len(good)):
            inp={k:a[i] for k,a in seq.items()}
            out['previous'][i]=[row['alarm'] for row in replay_scores(inp,self.cfg)]
        if pairs.any():
            fine=seq['fine']
            delta=vectors(fine[:,:-LAG][pairs],fine[:,LAG:][pairs])
        for name,(model,cut) in self.classifiers.items():
            hot=np.zeros_like(good)
            if pairs.any():hot[:,LAG:][pairs]=model.score(delta)>cut
            # Clear votes on every gap, only use valid adjacent comparisons.
            state=np.zeros(len(good),int)
            for i in range(n):
                state=np.where(good[:,i],(state*2+hot[:,i])%8,0)
                out[name][:,i]=out['previous'][:,i]|np.isin(state,[3,5,6,7])
            assert (out[name]|~out['previous']).all()
            if verify:
                s=DecisionState(self.cfg)
                for j in range(n):
                    obs={k:a[0,j] for k,a in seq.items()}
                    row=update(s,2+j/2,obs,self.cfg,model,cut)
                    assert row['alarm']==out[name][0,j],(name,j,row)
        return {k:y.reshape(*shape[:-1]) for k,y in out.items()}
    def scenes(self,split):
        root,n={'entry':(D,144),'road':(ROOT,288),'far':(ROOT,96)}[split]
        results=[]
        for i in range(0,n,8):
            paths=[root/'cache'/f'{split}_{j:04d}.npz' for j in range(i,i+8)]
            for _ in range(300):
                if all(p.exists() for p in paths):break
                time.sleep(2)
            rows=[data(p) for p in paths]
            info=[json.loads(str(q.pop('meta')))[0] for q in rows]
            v={k:np.concatenate([q[k] for q in rows]) for k in rows[0]}
            signals=self.run(v,verify=(i%64==0))
            for m,meta in enumerate(info):
                start=meta.get('start',3.)
                record=dict(meta)
                for name,S in signals.items():
                    c=bool(S[m,0].any())
                    t=2+np.arange(S.shape[-1])/2
                    assert np.all(S[m,:,t<=start]==S[m,0,t<=start][:,None])
                    delays=[]
                    for y in S[m,1:]:
                        times=t[(t>start)&(t<=start+5)&y&~np.r_[False,y[:-1]]]
                        delays.append(float(times[0]-start) if not c and len(times) else None)
                    record[name]=dict(control=c,delay=delays)
                results.append(record)
            if i%48==0:print(split,i+8,'of',n)
        assert len({z['seed'] for z in results})==n
        summary={'all':assess(split,results)}
        for key in ('kind','count'):
            for value in set(z.get(key) for z in results)-{None}:
                summary[key+'_'+str(value)]=assess(split,[z for z in results if z[key]==value])
        if split=='entry':
            ref=read(D/'entry_detail.json')['selected']
            assert all(z['previous']==dict(control=r['control'],delay=r['delay']) for z,r in zip(results,ref,strict=True))
        (ROOT/(split+'_results.json')).write_text(json.dumps(summary,indent=2))
        (ROOT/(split+'_detail.json')).write_text(json.dumps(results))
        print(split,summary['all'])
    def recorded(self):
        out={}
        ref=read(D/'recordings.json')
        for k in ref:
            name='R001' if k=='R001b' else k.split('@')[0]
            v=archive(D/'cache'/('real_'+name+'.npz'))
            sl=slice(66,None) if k=='R001b' else slice(44,None) if k=='check_2@test' else slice(None)
            v={key:a[sl] for key,a in v.items()}
            flags=self.run(v,verify=k in ('R008','R001b'))
            out[k]={name:int(x.sum()) for name,x in flags.items()}
            out[k]['n']=len(flags['previous'])
            assert ref[k]['selected']['active']==out[k]['previous']
            print(k,out[k])
        (ROOT/'recordings.json').write_text(json.dumps(out,indent=1))
    def field(self):
        old=read(D/'field_results.json')['sessions']
        seg={s['key']:s['start'] for s in read(D/'segments.json')}
        out={}
        with (ROOT/'field_comparison.csv').open('w') as f:
            writer=csv.writer(f)
            writer.writerow(['session','relative_s','arrays_used',*modes])
            for name,item in old.items():
                v=archive(D/'cache'/(name+'.npz'))
                flags=self.run(v,verify='030736PM' in name)
                out[name]={k:int(a.sum()) for k,a in flags.items()}
                assert out[name]['previous']==item['selected']
                for i,m in enumerate(v['valid']):
                    writer.writerow([name[6:],round(seg.get(name,0.)+2+i/2,3),int(m.sum()),*[int(flags[k][i]) if m.any() else '' for k in modes]])
        print('field total', {k:sum(r[k] for r in out.values()) for k in modes})
        (ROOT/'field_results.json').write_text(json.dumps(out,indent=1))
if __name__=='__main__':
    bench=Bench()
    bench.recorded()
    bench.scenes('entry')
    bench.field()
    bench.scenes('road')
