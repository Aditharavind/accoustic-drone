"""Compare frozen model variants at separately calibrated scene-level control thresholds."""
import json, torch, numpy as np
from temporal import D,restore,read_groups
from compact import Heads
torch.set_num_threads(3)
@torch.inference_mode()
def predict(net,baseline,x,control):
    flat=x.flatten(0,1)
    causal=torch.cat([net(b) for b in flat.split(256)]).reshape(-1,3,7).numpy()
    fresh=torch.cat([net(b) for b in flat.reshape(-1,1,126).split(1024)]).reshape(-1,3,7).numpy()
    single=x.numpy().reshape(-1,1,126)
    old=baseline.evidence(single,np.ones(single.shape[:2],bool)).reshape(-1,3,7)
    trained=torch.cat([control(b) for b in flat.reshape(-1,1,126).split(1024)]).reshape(-1,3,7).numpy()
    return dict(trained_no_context=trained,temporal=causal,no_history=fresh,previous_pair=old)
def main():
    net,cfg=restore()
    control,_=restore(D/'no_context')
    previous=Heads(['mlp','transformer'])
    x,meta=read_groups(0,20)
    v,vm=read_groups(20,40)
    val=predict(net,previous,v,control)
    test=predict(net,previous,x,control)
    report={}
    farhits={}
    snr=np.array([r['snr'][0] for r in meta])
    active=np.array([r['active'] for r in meta])>=.25
    for key,z in test.items():
        threshold=float(np.quantile(np.sort(val[key],axis=-1)[:,0,-3],.96))
        # Three positive windows for all conditions, including the control.
        # For transient clips also require positive evidence when the source is present.
        positive=z>threshold
        ctrl=positive[:,0].sum(1)>=3
        far=((positive[:,1]&active).sum(1)>=3)&~ctrl
        near=((positive[:,2]&active).sum(1)>=3)&~ctrl
        farhits[key]=far
        def subset(mask):
            return dict(n=int(mask.sum()),controls=int(ctrl[mask].sum()),far=int(far[mask].sum()),near=int(near[mask].sum()))
        report[key]=dict(q=threshold,all=subset(np.ones(len(meta),bool)),weak=subset((snr>=-20)&(snr<-8)),at500=subset(np.array([r['far']==500 for r in meta])),
            single=subset(np.array([len(r['sources'])==1 for r in meta])),
            multiple=subset(np.array([len(r['sources'])>1 for r in meta])),
            onoff=subset(np.array([r['start']>0 or r['end']<5 for r in meta])),
            machinery=subset(np.array([r['machine']!='none' for r in meta])),
            traffic=subset(np.array([r['vehicle']!='none' for r in meta])))
        print(key,report[key]['all'],report[key]['weak'],report[key]['at500'],flush=True)
    report['deltas']={}
    for k in ('no_history','previous_pair','trained_no_context'):
        d=farhits['temporal'].astype(int)-farhits[k].astype(int)
        rng=np.random.default_rng(9825)
        v=np.concatenate([rng.choice(d,(250,len(d))).mean(1) for _ in range(20)])
        report['deltas'][k]=dict(gains=int((d>0).sum()),losses=int((d<0).sum()),difference_pp=100*d.mean(),ci=np.round(np.quantile(v,[.025,.975])*100,2).tolist())
    (D/'sequences.json').write_text(json.dumps(report,indent=1))
if __name__=='__main__':main()
