"""Locked 1,000 group test, held out until checkpoint selection. Score each audio window independently."""
import numpy as np,torch,json
from compact import D,load,read
from skyear.physics_ensemble import Committee
from skyear.hybrid import digest
torch.set_num_threads(2)
paired=[]
curves=[]
def compare_operating_points(pred,valid,m):
    points=[]
    for q in [.90,.95,.98,.99]:
        t=float(np.quantile(valid[:,0],q))
        high,far,near=(pred>t).T
        pos=far&~high
        faint=(m[:,0]>=-20)&(m[:,0]<-8)
        points.append(dict(validation_control_fraction=round(1-q,2),threshold=t,control=int(high.sum()),
            additional_far=int(pos.sum()),weak_far=int((pos&faint).sum()),weak_n=int(faint.sum()),
            additional_near=int((near&~high).sum())))
    curves.append(points)
def summary(score,threshold,met):
    control,far,near=score.T>threshold
    correct=far&~control
    paired.append(correct)
    def subset(mask):
        return dict(n=int(mask.sum()),control=int(control[mask].sum()),far=int(far[mask].sum()),added=int(correct[mask].sum()),near=int((near&~control)[mask].sum()))
    return dict(all=subset(np.ones(len(met),bool)),weak=subset((met[:,0]>=-20)&(met[:,0]<-8)),at500=subset(met[:,3]==500),
        multiple=subset(met[:,4]>1),single=subset(met[:,4]==1),site=subset(met[:,7]>0),other=subset(met[:,7]==0),
        cold=subset(met[:,5]<10),hot=subset(met[:,5]>35),dry=subset(met[:,6]<35),humid=subset(met[:,6]>80))
def data(name):
    with np.load(D/f'million_1218_{name}.npz') as f:return f['x'],f['meta']
def main():
    x,m=data('test')
    vx,_=data('val')
    val=[];test=[]
    assert len(m)==1000
    r={}
    with torch.inference_mode():
        for k in ['plain','mlp','transformer']:
            model,cfg=load(k)
            assert cfg['dataset_sha256']==digest(D/'dataset.json')
            pred=model(torch.from_numpy(x)).numpy()
            valid=model(torch.from_numpy(vx)).numpy()
            thresh=float(np.quantile(valid[:,0],.98))
            compare_operating_points(pred,valid,m)
            r[k]=summary(pred,thresh,m)
            if k!='plain':
                scale=max(.6,cfg['traffic_high']-cfg['traffic_floor'])
                val.append((valid-cfg['traffic_floor'])/scale)
                test.append((pred-cfg['traffic_floor'])/scale)
        compare_operating_points(np.mean(test,0),np.mean(val,0),m)
        r['pair']=summary(np.mean(test,0),np.quantile(np.mean(val,0)[:,0],.98),m)
        for k,family in [('traffic','traffic_1218'),('weather','climate_1218')]:
            c=read(Path('runs')/family/'config.json')
            net=Committee(c)
            mask=np.ones((len(x),3,1),bool)
            a=net.evidence(x[:,:,None,:],mask)
            va=net.evidence(vx[:,:,None,:],mask)
            compare_operating_points(a,va,m)
            r[k]=summary(a,np.quantile(va[:,0],.98),m)
            if k=='traffic':
                traffic=(a-c['traffic_floor'])/max(.6,c['traffic_high']-c['traffic_floor'])
                tval=(va-c['traffic_floor'])/max(.6,c['traffic_high']-c['traffic_floor'])
            else:
                weather=(a-c['traffic_floor'])/max(.6,c['traffic_high']-c['traffic_floor'])
                wval=(va-c['traffic_floor'])/max(.6,c['traffic_high']-c['traffic_floor'])
        compare_operating_points(.4*traffic+.6*weather,.4*tval+.6*wval,m)
        r['existing_joint_heads']=summary(.4*traffic+.6*weather,np.quantile((.4*tval+.6*wval)[:,0],.98),m)
    # Resample whole groups. These intervals describe the simulated distribution only.
    assert len(r)==len(paired)==len(curves)
    (D/'operating_points.json').write_text(json.dumps(dict(zip(r,curves)),indent=2))
    by_name=dict(zip(r,paired))
    diffs={}
    for x,y in [('mlp','plain'),('transformer','mlp'),('pair','existing_joint_heads'),('mlp','existing_joint_heads'),('transformer','existing_joint_heads')]:
        delta=by_name[x].astype(int)-by_name[y].astype(int)
        rng=np.random.default_rng(9019)
        values=np.concatenate([rng.choice(delta,size=(250,len(delta))).mean(1) for _ in range(20)])
        diffs[x+' vs '+y]=dict(gained=int((delta>0).sum()),lost=int((delta<0).sum()),
            difference_pp=float(delta.mean()*100),interval_pp=np.round(100*np.quantile(values,[.025,.975]),2).tolist())
    (D/'paired.json').write_text(json.dumps(diffs,indent=2))
    for k,v in r.items():print(k,v['all'],v['weak'],v['at500'])
    (D/'heldout.json').write_text(json.dumps(r,indent=2))
if __name__=='__main__':
    from pathlib import Path
    main()
