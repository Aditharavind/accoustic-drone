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
from night_mix import NEW
ROOT=DATA=Path('runs/climate_1218')
BLOCKS,VAL_BLOCKS,SIZE=132,12,100
from any_mix import SPLIT,BANK,OUT
from skyear.hybrid import digest
from skyear.physics_ensemble import EvidenceNet,Committee

SETTINGS=[(9341,160,.35),(9342,224,.65),(9343,128,.95)]


def load():
    global train,valid,real,labels,weights,snr,margin
    blocks=[]
    meta=[]
    with np.load(BANK) as f:
        folds=f['folds']
    for j in range(BLOCKS):
        with np.load(DATA/'blocks'/f'{j:03d}.npz') as f:
            blocks.append(f['x'])
            info=json.loads(str(f['meta']))
            for r in info:
                assert -10<=r['temperature_c']<=45 and 15<=r['rh_pct']<=95
                assert np.isfinite(r['snr']).all()
                assert r['background'] in SPLIT['train']+['check_2']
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
    snr=torch.tensor([r['snr'] for r in meta])
    margin=((snr[:,1]-snr[:,0])/20).clamp(.1,1.5)
    xs,ys,ws=[],[],[]
    for sid in SPLIT['train']+NEW:
        with np.load(OUT/'features'/(sid+'.npz')) as f:
            v=f['x'][f['valid']]
        xs.append(v)
        ys.extend([int(sid in NEW or '__drone__' in sid)]*len(v))
        ws.extend([(2 if sid in NEW else 1)/len(v)]*len(v))
    with np.load(Path('runs/traffic_1218/data/check_2.npz')) as f:
        # only windows wholly inside the first 15 seconds
        bg=f['x'][:27][f['valid'][:27]]
    xs.append(bg)
    ys.extend([0]*len(bg))
    ws.extend([2/len(bg)]*len(bg))
    real=torch.from_numpy(np.concatenate(xs))
    labels=torch.tensor(ys,dtype=torch.float32)
    weights=torch.tensor(ws)
    for k in [0,1]:
        mask=labels==k
        weights[mask]/=weights[mask].sum()
    report=dict(train_sessions=SPLIT['train']+NEW,real_array_windows=len(labels),train_triplets=len(train),
                validation_triplets=len(valid),train_counts=dict(Counter(len(r['sources']) for r in meta)),
                at_500=sum(r['far']==500 for r in meta),site=sum(r["background"]=="check_2" for r in meta),
                with_esc=sum(r['noise'] is not None for r in meta),vehicles=dict(Counter(r["vehicle"] for r in meta)),
                
                machines=dict(Counter(r['machine'] for r in meta)),
                climate_c=[min(r['temperature_c'] for r in meta),max(r['temperature_c'] for r in meta)],
                rh_pct=[min(r['rh_pct'] for r in meta),max(r['rh_pct'] for r in meta)],
                overlapping_traffic=sum(r['machine']!='none' and r['vehicle']!='none' for r in meta),
                sources=dict(Counter(k for r in meta for k in r['sources'])))
    (ROOT/'training.json').write_text(json.dumps(report,indent=2))
    print('training',len(train),'validation',len(valid),'real',len(labels),flush=True)


def propagation_loss(logits,levels,physical_margin):
    """For a fixed noise bed, prefer stronger evidence as the identical source moves nearer."""
    neg,far,near=logits.unbind(1)
    reliability=((levels+26)/16).clamp(.05,1.)
    penalty=F.softplus(neg)
    # Emphasize audible distant positives and the most confusing backgrounds.
    cls_far,cls_near=(F.softplus(-logits[:,1:])*reliability).mean(0)
    classification=penalty.mean()+.10*penalty.topk(max(1,len(neg)//10)).values.mean()+1.1*cls_far+.45*cls_near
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
        for ix in torch.randperm(len(train)).split(512):
            # Triplets remain aligned under all shuffling.
            examples=train[ix]
            sample=torch.multinomial(weights,256,replacement=True)
            logits=net(examples)
            cls,rank=propagation_loss(logits,snr[ix],margin[ix])
            observed=F.binary_cross_entropy_with_logits(net(real[sample]),labels[sample])
            loss=cls+physics*rank+.7*observed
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
    cfg['climate_quantiles']={str(q):float(np.quantile(scores[:,0],q)) for q in (.70,.75,.80,.85,.90,.95,.98)}
    cfg['traffic_floor']=float(np.quantile(scores[:,0],.85))
    cfg['traffic_high']=float(np.quantile(scores[:,0],.98))
    cfg['vehicle_validation']={'groups':len(valid),'control_hits':int((scores[:,0]>cfg['traffic_high']).sum()),'far_hits':int((scores[:,1]>cfg['traffic_high']).sum()),'near_hits':int((scores[:,2]>cfg['traffic_high']).sum())}
    (ROOT/'config.part').write_text(json.dumps(cfg,indent=2))
    (ROOT/'config.part').replace(ROOT/'config.json')
