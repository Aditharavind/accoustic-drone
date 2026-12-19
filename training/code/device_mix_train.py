"""Train three binary presence heads with a propagation consistency objective."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
import os
from night_mix import ROOT as DATA,NEW,VAL_BLOCKS,BLOCKS,SIZE
stage=os.environ['NIGHT_STAGE']
assert stage=='mixed'
BLOCKS=704
ROOT=DATA/stage
ROOT.mkdir(exist_ok=True)
from any_mix import SPLIT,BANK,OUT
from skyear.hybrid import digest
from skyear.physics_ensemble import EvidenceNet,Committee

SETTINGS=[(8311,160,.3),(8312,224,.55),(8313,128,.85)]


def load():
    global train,valid,real,labels,weights,snr,margin,groups
    blocks=[]
    meta=[]
    with np.load(BANK) as f:
        folds=f['folds']
    for j in range(BLOCKS):
        with np.load(DATA/'blocks'/f'{j:03d}.npz') as f:
            blocks.append(f['x'])
            info=json.loads(str(f['meta']))
            for r in info:
                assert r['background'] in SPLIT['train']
                assert r['near']<r['far']<=500 and r['snr'][0]<r['snr'][1]
                if r['noise'] is not None:
                    assert (folds[r['noise']]==4 if j<VAL_BLOCKS else folds[r['noise']]<=3)
                assert all(k in SPLIT['train']+NEW for k in r['sources'] if '__' in k or k.startswith('R'))
            meta.extend(info)
    ix=VAL_BLOCKS*SIZE
    x=torch.from_numpy(np.concatenate(blocks))
    valid,train=x[:ix],x[ix:]
    meta=meta[ix:]
    assert len(set(r['seed'] for r in meta))==len(train)
    # Partition by source origin BEFORE sampling. All beds contain real ambient audio.
    def kind(r):
        n=sum(t['profile']=='recorded' for t in r['tuning'])
        return 0 if n==0 else 1 if n==len(r['sources']) else 2
    tags=np.array([kind(r) for r in meta])
    groups=[torch.from_numpy(np.flatnonzero(tags==i)) for i in range(3)]
    assert all(len(g)>1000 for g in groups)
    print('synthetic only, recorded only, jointly mixed drone sources',list(map(len,groups)),flush=True)
    snr=torch.tensor([r['snr'] for r in meta])
    margin=((snr[:,1]-snr[:,0])/20).clamp(.1,1.5)
    xs,ys,ws=[],[],[]
    for sid in SPLIT['train']+NEW:
        with np.load(OUT/'features'/(sid+'.npz')) as f:
            v=f['x'][f['valid']]
        xs.append(v)
        ys.extend([int(sid in NEW or '__drone__' in sid)]*len(v))
        ws.extend([(2 if sid in NEW else 1)/len(v)]*len(v))
    real=torch.from_numpy(np.concatenate(xs))
    labels=torch.tensor(ys,dtype=torch.float32)
    weights=torch.tensor(ws)
    for k in [0,1]:
        mask=labels==k
        weights[mask]/=weights[mask].sum()
    report=dict(source_groups=dict(zip(['synthetic','recorded','joint'],map(len,groups))),
                batch_triplets=[256,128,128],unmodified_real_per_step=512,
                joint_with_new=sum(kind(r)==2 and bool(set(r['sources']).intersection(NEW)) for r in meta),
                train_sessions=SPLIT['train']+NEW,real_array_windows=len(labels),train_triplets=len(train),
                validation_triplets=len(valid),train_counts=dict(Counter(len(r['sources']) for r in meta)),
                at_500=sum(r['far']==500 for r in meta),with_wind=sum(r['wind'] is not None for r in meta),
                with_esc=sum(r['noise'] is not None for r in meta),with_motor=sum(r['machine'] for r in meta),
                profiles=dict(Counter(t["profile"] for r in meta for t in r["tuning"])),
                sources=dict(Counter(k for r in meta for k in r['sources'])))
    (ROOT/'training.json').write_text(json.dumps(report,indent=2))
    print('training',len(train),'validation',len(valid),'real',len(labels),flush=True)


def propagation_loss(logits,levels,physical_margin):
    """For a fixed noise bed, prefer stronger evidence as the identical source moves nearer."""
    neg,far,near=logits.unbind(1)
    reliability=((levels+32)/20).clamp(.05,1.)
    penalty=F.softplus(neg)
    # Emphasize audible distant positives and the most confusing backgrounds.
    cls_far,cls_near=(F.softplus(-logits[:,1:])*reliability).mean(0)
    classification=penalty.mean()+.10*penalty.topk(max(1,len(neg)//10)).values.mean()+.80*cls_far+.40*cls_near
    order=(F.softplus(physical_margin+far-near)*reliability[:,1]).mean()
    separation=(F.softplus(.5+neg-far)*reliability[:,0]).mean()
    return classification,order+separation


def fit(setting,output=ROOT):
    seed,width,physics=setting
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    net=EvidenceNet(width)
    pool=torch.cat([real,train.reshape(-1,126)])
    net.center.copy_(pool.mean(0))
    net.scale.copy_(pool.std(0).clamp(min=.01))
    optim=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.005)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optim,T_max=24,eta_min=.0001)
    path=output/f'head_{seed}.pt'
    best=-1
    log=[]
    resume=output/f'resume_{seed}.pt'
    if resume.exists():
        saved=torch.load(resume,map_location="cpu",weights_only=True)
        assert saved['blocks']==BLOCKS
        net.load_state_dict(saved['model'])
        optim.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler'])
        torch.set_rng_state(saved['rng'])
        log,best,selected=saved['log'],saved['best'],saved['selected']
        print(seed,'resuming after',len(log),flush=True)
    for epoch in range(len(log),24):
        net.train()
        # Each epoch covers each purely synthetic group once. Cycle minority types
        # with shuffled draws, and use the same negative for both propagated versions.
        steps=(len(groups[0])+255)//256
        def draws(group,n):
            return torch.cat([group[torch.randperm(len(group))] for _ in range((steps*n+len(group)-1)//len(group))])[:steps*n].view(steps,n)
        batches=torch.cat([draws(g,n) for g,n in zip(groups,[256,128,128])],1)
        for ix in batches:
            # Triplets remain aligned under all shuffling.
            examples=train[ix]
            sample=torch.multinomial(weights,512,replacement=True)
            logits=net(examples)
            cls,rank=propagation_loss(logits,snr[ix],margin[ix])
            observed=F.binary_cross_entropy_with_logits(net(real[sample]),labels[sample])
            loss=cls+physics*rank+1.05*observed
            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
            optim.step()
        scheduler.step()
        net.eval()
        with torch.inference_mode():
            pred=net(valid).numpy()
        neg,far,near=pred.T
        q=np.quantile(neg,.98)
        auc=float(roc_auc_score(np.tile([0,1,1],len(valid)),pred.ravel()))
        far_hit=float((far>q).mean())
        near_hit=float((near>q).mean())
        score=.35*auc+.4*far_hit+.25*near_hit
        stats=dict(epoch=epoch+1,validation_auc=auc,far_tpr=far_hit,near_tpr=near_hit,
                   order_fraction=float((near>far).mean()),score=score)
        log.append(stats)
        if score>best:
            best=score
            selected=stats
            torch.save(net.state_dict(),path.with_suffix('.part'))
            path.with_suffix('.part').replace(path)
        torch.save(dict(model=net.state_dict(),optimizer=optim.state_dict(),scheduler=scheduler.state_dict(),
                        rng=torch.get_rng_state(),log=log,best=best,selected=selected,blocks=BLOCKS),resume.with_suffix('.part'))
        resume.with_suffix('.part').replace(resume)
        if epoch%4==3:
            print(seed,epoch+1,round(score,4),flush=True)
    (output/f'epochs_{seed}.json').write_text(json.dumps(log,indent=2))
    return dict(seed=seed,width=width,physics_weight=physics,selected=selected,
                path=str(path),sha256=digest(path))


if __name__=='__main__':
    torch.set_num_threads(1)
    load()
    with ProcessPoolExecutor(3) as pool:
        heads=list(pool.map(fit,SETTINGS))
    cfg=json.loads((OUT/'config.json').read_text())
    cfg['networks']=heads
    committee=Committee(cfg)
    scores=committee.evidence(valid.numpy()[:,:,None,:],np.ones((*valid.shape[:2],1),bool))
    cfg['neural_floor']=float(np.quantile(scores[:,0],.95))
    cfg['neural_scale']=max(1.,float(np.quantile(scores[:,0],.995)-cfg['neural_floor']))
    print('validation logits',np.quantile(scores,[.05,.5,.95,.995],axis=0),flush=True)
    comparisons={}
    for name,model in [('prior',Committee(json.loads(Path('runs/physics/config.json').read_text()))),('candidate',committee)]:
        z=model.evidence(valid.numpy()[:,:,None,:],np.ones((*valid.shape[:2],1),bool))
        q=np.quantile(z[:,0],.98)
        with_meta=[]
        for j in range(VAL_BLOCKS):
            with np.load(DATA/'blocks'/f'{j:03d}.npz') as block:
                with_meta.extend(json.loads(str(block['meta'])))
        def measure(predicate):
            mask=np.asarray([predicate(r) for r in with_meta])
            return dict(total=int(mask.sum()),background=int((z[mask,0]>q).sum()),
                        far_new=int(((z[mask,1]>q)&(z[mask,0]<=q)).sum()),near=int((z[mask,2]>q).sum()))
        comparisons[name]=dict(all=measure(lambda r:True),single=measure(lambda r:len(r['sources'])==1),
          multiple=measure(lambda r:len(r['sources'])>1),weak=measure(lambda r:-20<=r['snr'][0]<-10),
          sim500=measure(lambda r:r['far']==500),unseen_rpm=measure(lambda r:any(t['profile']=='hunting' for t in r['tuning'])))
    (ROOT/'tuning_validation.json').write_text(json.dumps(comparisons,indent=2))
    (ROOT/'config.part').write_text(json.dumps(cfg,indent=2))
    (ROOT/'config.part').replace(ROOT/'config.json')
