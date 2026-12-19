"""Balanced physics-aware ablation on all original training groups and real array windows."""
import os,time,sys,json,math,hashlib
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from acoustic_models import make

D=Path(os.getenv('SKY_DATA','runs/million_1218'))
DEVICE=os.getenv('SKY_DEVICE','cpu')
EPOCHS=14
BATCH=3072
FAMILY=['night_1218','physics','traffic_1218','climate_1218','million_1218']
def read(path):
    with np.load(path) as f:return {k:torch.from_numpy(f[k]) for k in f.files}
def load(split):
    rows=[read(D/f'{k}_{split}.npz') for k in FAMILY]
    x=torch.cat([r['x'] for r in rows])
    meta=torch.cat([r['meta'] for r in rows])
    # All groups get one visit per epoch. Cap the impact of the large night collection.
    mass=torch.cat([torch.full((len(row['x']),),p/len(row['x'])) for row,p in zip(rows,[.36,.10,.14,.13,.27])])
    return x.to(DEVICE),meta.to(DEVICE),(mass*len(x)).to(DEVICE)
def loss(z,m,w,enable):
    neg,far,near=z.unbind(-1)
    snr=m[:,:2]
    audible=((snr+29)/19).clamp(.025,1.)
    # Same source mixture, gains and interferers in each triplet. The measured
    # SNR change includes atmospheric absorption and free-field spreading.
    drop=snr[:,1]-snr[:,0]
    free=20*torch.log10(m[:,3]/m[:,2])
    margin=((.65*drop+.35*free)/20).clamp(.08,1.6)
    false=F.softplus(neg)
    pos=F.softplus(-z[:,1:])*audible
    cls=((false+.97*pos[:,0]+.45*pos[:,1])*w).mean()+.06*false.topk(max(len(z)//10,1)).values.mean()
    if not enable:return cls
    ordering=F.softplus(far-near+margin)*audible[:,1]
    separation=F.softplus(neg-far+.55)*audible[:,0]
    return cls+.55*((ordering+separation)*w).mean()
def save(obj,p):
    tmp=p.with_suffix('.part')
    torch.save(obj,tmp)
    tmp.replace(p)
def dump(obj,p):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=1,allow_nan=False))
    tmp.replace(p)
def metric(z,m,weights):
    # Select operating point on validation backgrounds only. Each window is scored independently.
    a,f,n=z.T
    q=np.quantile(a,.98)
    w=weights.copy()
    def mean(t,mask):return float(np.average(t[mask],weights=w[mask])) if mask.any() else 0.
    quiet=a<=q
    audible=m[:,0]>=-20
    weak=audible&(m[:,0]<-8)
    far=mean((f>q)&quiet,audible)
    faint=mean((f>q)&quiet,weak)
    near=mean((n>q)&quiet,m[:,1]>=-10)
    return dict(threshold=float(q),near=near,far=far,weak=faint,selection=.45*far+.3*faint+.25*near,order=float((n>f).mean()))
def fit(name):
    out=D/name
    out.mkdir(exist_ok=True)
    seed=2048
    torch.manual_seed(seed)
    g=torch.Generator(device=DEVICE).manual_seed(91265)
    model=make(name).to(DEVICE)
    model.center.copy_(center)
    model.scale.copy_(scale)
    optim=torch.optim.AdamW(model.parameters(),lr=.0025,weight_decay=.006,fused=DEVICE=='cuda')
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optim,EPOCHS,eta_min=.00012)
    resume=out/'resume.pt'
    history=[];best=-1.
    if resume.exists():
        ck=torch.load(resume,map_location=DEVICE,weights_only=True)
        assert ck['signature']==signature
        model.load_state_dict(ck['model'])
        optim.load_state_dict(ck['optim'])
        scheduler.load_state_dict(ck['schedule'])
        g.set_state(ck['g'].cpu())
        torch.set_rng_state(ck['cpu'].cpu())
        if DEVICE=='cuda':torch.cuda.set_rng_state(ck['cuda'].cpu())
        history=ck['history'];best=ck['best']
    print('training',name,'starting at epoch',len(history)+1,flush=True)
    for epoch in range(len(history),EPOCHS):
        t=time.monotonic()
        model.train()
        # Draw balanced, session-weighted real audio and include every real window.
        ix=torch.randperm(len(X),generator=g,device=DEVICE)
        steps=math.ceil(len(X)/BATCH)
        ii=torch.cat([torch.arange(len(rx),device=DEVICE),torch.multinomial(rw,steps*512-len(rx),replacement=True,generator=g)])
        ii=ii[torch.randperm(len(ii),generator=g,device=DEVICE)].view(steps,512)
        total=torch.zeros((),device=DEVICE)
        for j,ids in enumerate(ix.split(BATCH)):
            obs=ii[j]
            z=model(torch.cat([X[ids].reshape(-1,126),rx[obs]]))
            term=loss(z[:-512].view(-1,3),M[ids],W[ids],name!='plain')
            term=term+.65*F.binary_cross_entropy_with_logits(z[-512:],ry[obs])
            optim.zero_grad(set_to_none=True)
            term.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
            optim.step()
            total+=term.detach()
        scheduler.step()
        model.eval()
        with torch.inference_mode():scores=torch.cat([model(batch) for batch in VX.split(2048)]).cpu().numpy()
        assert np.isfinite(scores).all()
        stats=metric(scores,VM,VW)
        stats.update(epoch=epoch+1,seconds=round(time.monotonic()-t,2),loss=float(total.item()/steps))
        history.append(stats)
        if stats['selection']>best:
            best=stats['selection']
            save({k:v.cpu() for k,v in model.state_dict().items()},out/'model.pt')
        save(dict(signature=signature,model=model.state_dict(),optim=optim.state_dict(),schedule=scheduler.state_dict(),g=g.get_state(),cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state() if DEVICE=='cuda' else None,history=history,best=best),resume)
        dump(history,out/'log.json')
        print(name,epoch+1,round(stats['selection'],4),stats['seconds'],flush=True)
    selected=max(history,key=lambda s:s['selection'])
    model.load_state_dict(torch.load(out/'model.pt',weights_only=True,map_location=DEVICE))
    model.eval()
    with torch.inference_mode():scores=torch.cat([model(batch) for batch in VX.split(2048)]).cpu().numpy()
    cfg=dict(kind=name,seed=seed,epochs=EPOCHS,parameter_count=sum(p.numel() for p in model.parameters()),validation=selected,
        traffic_floor=float(np.quantile(scores[:,0],.90)),traffic_high=float(np.quantile(scores[:,0],.98)),
        sha256=hashlib.sha256((out/'model.pt').read_bytes()).hexdigest(),dataset_sha256=signature)
    dump(cfg,out/'config.json')
if __name__=='__main__':
    torch.set_num_threads(int(os.getenv('FIT_THREADS','4')) if DEVICE=='cpu' else 2)
    if DEVICE=='cuda':
        torch.cuda.set_per_process_memory_fraction(.56)
        torch.set_float32_matmul_precision('high')
    signature=hashlib.sha256((D/'dataset.json').read_bytes()).hexdigest()
    X,M,W=load('train')
    VX,vm,vw=load('val')
    VM,VW=vm.cpu().numpy(),vw.cpu().numpy()
    real=read(D/'real.npz')
    rx,ry,rw=[real[k].to(DEVICE) for k in ('x','y','w')]
    assert X.shape==(336000,3,126) and VX.shape==(7000,3,126) and len(rx)==11457
    scale,center=torch.std_mean(X.reshape(-1,126),dim=0)
    scale.clamp_(min=.01)
    for name in sys.argv[1:] or ['mlp','plain','transformer']:fit(name)
