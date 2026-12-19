import hashlib,json,time
from collections import Counter
import sys
import numpy as np,torch
import torch.nn.functional as F
from auxiliary import load,loss,save,dump
from temporal import D,OLD,Temporal,read_groups,real_sequences,digest
from any_mix import BANK,SPLIT
from night_mix import NEW
E=16
B=125
def verify():
    counts=Counter()
    seeds=set()
    fingerprints=set()
    manifest=hashlib.sha256()
    with np.load(BANK) as bank:folds=bank['folds']
    for i in range(200):
        p=D/'blocks'/f'{i:03d}.npz'
        manifest.update(digest(p).encode())
        with np.load(p) as f:
            x=f['x'];meta=json.loads(str(f['meta']))
            assert x.shape==(25,3,7,126) and np.isfinite(x).all() and len(meta)==25
            for seq,r in zip(x,meta):
                seeds.add(r['seed'])
                fingerprints.add(hashlib.blake2b(seq.tobytes(),digest_size=16).digest())
                assert r['background'] in SPLIT['test' if i<20 else 'train']+['check_2']
                assert r['near']<r['far']<=500 and r['snr'][0]<r['snr'][1]
                assert -10<=r['temperature_c']<=45 and 15<=r['rh_pct']<=95
                assert all(k in SPLIT['train']+NEW and i>=40 for k in r['sources'] if '__' in k or k.startswith('R'))
                if r['noise'] is not None:
                    fold=folds[r['noise']]
                    assert fold==(5 if i<20 else 4) if i<40 else fold<=3
                if i>=40:
                    counts['groups']+=1
                    counts['500m']+=int(r['far']==500)
                    counts['multiple']+=int(len(r['sources'])>1)
                    counts['machinery']+=int(r['machine']!='none')
                    counts['vehicles']+=int(r['vehicle']!='none')
                    counts['wind']+=int(r['wind_db'] is not None)
                    counts['late_start']+=int(r['start']>0)
                    counts['early_end']+=int(r['end']<5)
    assert len(seeds)==len(fingerprints)==5000
    return manifest.hexdigest(),dict(counts)
def targets(meta):
    return torch.tensor([[*r['snr'],r['near'],r['far']] for r in meta],dtype=torch.float32),torch.tensor([r['active'] for r in meta],dtype=torch.float32)
def time_loss(z,m,a):
    neg,far,near=z.unbind(1)
    on=((a-.08)/.65).clamp(0,1)
    audible=((m[:,:2]+29)/19).clamp(.025,1)
    weight=1-on[:,None,:]+on[:,None,:]*audible[:,:,None]
    pos=F.binary_cross_entropy_with_logits(z[:,1:],on[:,None,:].expand_as(z[:,1:]),reduction='none')*weight
    ctrl=F.softplus(neg)
    cls=ctrl.mean()+.08*ctrl.mean(1).topk(12).values.mean()+pos[:,0].mean()+.54*pos[:,1].mean()
    # Use physical ordering only where sound actually overlaps this analysis window.
    delta=.65*(m[:,1]-m[:,0])+.35*20*torch.log10(m[:,3]/m[:,2])
    gap=(delta/20).clamp(.08,1.6)[:,None]
    order=(F.softplus(gap+far-near)*audible[:,1:2]*on).mean()
    separation=(F.softplus(.55+neg-far)*audible[:,:1]*on).mean()
    return cls+.48*(order+separation)
@torch.no_grad()
def frozen(net,x):
    return torch.cat([net.spectral(v) for v in x.reshape(-1,126).split(2048)]).reshape(*x.shape[:-1])
def score(z,meta):
    # Choose a control threshold using only the 500 validation scenes.
    scene=np.sort(z,axis=-1)[:,:,-3]
    q=float(np.quantile(scene[:,0],.96))
    mask=scene[:,0]<=q
    weak=np.array([-20<=r['snr'][0]<-8 for r in meta])
    hit=(scene[:,1]>q)&mask
    medium=np.array([r['snr'][0]>=-8 for r in meta])
    return dict(weak=float(hit[weak].mean()),medium=float(hit[medium].mean()),
        near=float(((scene[:,2]>q)&mask).mean()),threshold=q,
        floor=float(np.quantile(z[:,0],.90)),high=float(np.quantile(z[:,0],.98)))
def main():
    baseline='--no-context' in sys.argv
    out=D/'no_context' if baseline else D
    out.mkdir(exist_ok=True)
    torch.set_num_threads(5)
    torch.manual_seed(4216)
    signature,stats=verify()
    X,meta=read_groups(40,200)
    V,vm=read_groups(20,40)
    R,Y,W=real_sequences()
    M,A=targets(meta)
    U,P,Q=load('train')
    assert U.shape==(336000,3,126)
    summary=dict(train=stats,validation=500,test=500,real_sequences=len(Y),previous_windows=U.shape[0]*3,
                 signature=signature,previous_data=digest(OLD/'dataset.json'))
    dump(summary,out/'dataset.json')
    print(summary,flush=True)
    model=Temporal(True)
    def predict(x,f):
        if not baseline:return model(x,f)
        return model(x.reshape(-1,1,126),f.reshape(-1,1)).reshape(x.shape[:2])
    with torch.no_grad():
        FX=frozen(model,X);FV=frozen(model,V);FR=frozen(model,R)
    optim=torch.optim.AdamW([dict(params=model.frame.parameters(),lr=.00035),
        dict(params=[p for k,p in model.named_parameters() if not k.startswith(('frame.','spectral.'))],lr=.0018)],weight_decay=.008)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(optim,E,eta_min=.00005)
    resume=out/'resume.pt'
    log=[];best=-1.
    # A single deterministic pass over every previous triplet spread across all epochs.
    order=torch.randperm(len(U),generator=torch.Generator().manual_seed(117)).view(E,-1)
    if resume.exists():
        ck=torch.load(resume,weights_only=True,map_location='cpu')
        assert ck['signature']==signature
        model.load_state_dict(ck['model']);optim.load_state_dict(ck['optim']);sched.load_state_dict(ck['sched'])
        torch.set_rng_state(ck['rng'])
        log=ck['log'];best=ck['best']
    for epoch in range(len(log),E):
        t=time.monotonic()
        model.train()
        tot=0.
        for idx,old in zip(torch.randperm(len(X)).split(B),order[epoch].tensor_split(len(X)//B),strict=True):
            rr=torch.multinomial(W,96,replacement=True)
            z=predict(torch.cat([X[idx].flatten(0,1),R[rr]]),torch.cat([FX[idx].flatten(0,1),FR[rr]]))
            syn=time_loss(z[:B*3].reshape(B,3,7),M[idx],A[idx])
            real=F.binary_cross_entropy_with_logits(z[B*3:],Y[rr,None].expand(-1,7))
            static=loss(model.frame(U[old]),P[old],Q[old],True)
            total=syn+.67*real+.4*static
            optim.zero_grad(set_to_none=True)
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
            optim.step()
            tot+=total.item()
        sched.step()
        model.eval()
        with torch.inference_mode():
            pred=predict(V.flatten(0,1),FV.flatten(0,1)).reshape(len(V),3,7).numpy()
        s=score(pred,vm)
        s.update(epoch=epoch+1,loss=tot/(len(X)//B),seconds=round(time.monotonic()-t,2))
        s['selection']=.45*s['weak']+.35*s['medium']+.20*s['near']
        log.append(s)
        if s['selection']>best:
            best=s['selection']
            save(model.state_dict(),out/'model.pt')
        save(dict(signature=signature,model=model.state_dict(),optim=optim.state_dict(),sched=sched.state_dict(),rng=torch.get_rng_state(),log=log,best=best),resume)
        dump(log,out/'log.json')
        print(epoch+1,round(s['selection'],4),s['seconds'],flush=True)
    selected=max(log,key=lambda a:a['selection'])
    dump(dict(validation=selected,sha256=digest(out/'model.pt'),traffic_floor=selected['floor'],traffic_high=selected['high'],
        epochs=E,weights=sum(p.numel() for p in model.parameters()),history_seconds=2 if baseline else 5,hop_seconds=.5),out/'config.json')
if __name__=='__main__':main()
