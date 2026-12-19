"""Train and select on source-disjoint groups. Test exactly once after selection."""
import os,time,json,random,math,hashlib
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from robust_net import WhineNet
from sklearn.metrics import roc_auc_score
ROOT=Path('runs/sky8v2')
OUT=ROOT/'candidate_c'
OUT.mkdir(exist_ok=True)
COUNTS={'train':240,'val':24,'test':24}

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def save_json(obj,p):
    temp=p.with_suffix('.writing')
    temp.write_text(json.dumps(obj,indent=2,allow_nan=False))
    temp.replace(p)

def data(part,extra=False):
    x=[];meta=[]
    counts={'train':120,'val':16,'test':16} if extra else COUNTS
    directory=ROOT/('hard' if extra else 'scenes')
    if extra=='motor':
        directory=ROOT/'motor'
        counts={'train':40}
    for k in range(counts[part]):
        with np.load(directory/f'{part}_{k:03}.npz',allow_pickle=False) as f:
            q=f['x']
            assert q.shape==(80,3,6,896) and np.isfinite(q).all()
            x.append(q)
            meta.extend(json.loads(str(f['meta'])))
    assert len({m['seed'] for m in meta})==len(x)*80
    return torch.from_numpy(np.concatenate(x,axis=0)),meta

def integrity(metas):
    seen=set()
    for records in metas:
        keys=set()
        for a in records:
            keys.add(('background',a['background']))
            keys.update(('esc',s) for s in a['noise'] if s.startswith('esc:'))
            for r in a['rotors']:
                if 'recording' in r:keys.add(('recording',r['recording']))
        if seen&keys:raise RuntimeError('overlapping source recordings')
        seen.update(keys)

@torch.inference_mode()
def predict(model,x):
    model.eval()
    return torch.cat([model(z.float()).sigmoid() for z in x.flatten(0,1).split(768)]).view(-1,3).cpu().numpy()
def assess(p,t):
    result=dict(groups=len(p),false=int((p[:,0]>t).sum()))
    for j,name in [(1,'faint'),(2,'louder')]:
        y=np.r_[np.zeros(len(p)),np.ones(len(p))]
        auc=roc_auc_score(y,np.r_[p[:,0],p[:,j]])
        result[name]=dict(auc=float(auc),credited=int(((p[:,j]>t)&(p[:,0]<=t)).sum()),
                          above_background=float(np.mean(p[:,j]>p[:,0])))
    return result

def report(p,labels,t):
    def by(keys):
        return {str(v):assess(p[keys==v],t) for v in np.unique(keys)}
    return dict(overall=assess(p,t),kind=by(np.array([r['kind'] for r in labels])),
                temperatures=by(np.array([min(45,int(r['temperature_c']//5)*5) for r in labels])),
                recorded=by(np.array(['recording' in r['rotors'][0] for r in labels])),
                multi=by(np.array([len(r['rotors'])>1 for r in labels])),
                phone=by(np.array([any(s.startswith('phone:') for s in r['noise']) for r in labels])))

def main():
    start=time.monotonic()
    assert json.loads((ROOT/'scenes/COMPLETE').read_text())==COUNTS
    seed=9121903
    torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    gpu=torch.cuda.is_available()
    dev='cuda' if gpu else 'cpu'
    if gpu:
        torch.cuda.set_per_process_memory_fraction(.14)
        torch.set_float32_matmul_precision('high')
    else:torch.set_num_threads(8)
    print('DEVICE',torch.cuda.get_device_name() if gpu else dev,flush=True)
    x,tr=data('train')
    y,va=data('val')
    extra,more=data('train',True)
    x=torch.cat([x,extra]);tr+=more
    extra,more=data('train','motor')
    x=torch.cat([x,extra]);tr+=more
    assert len({row['seed'] for row in tr})==len(tr)==32000
    extra,more=data('val',True)
    y=torch.cat([y,extra]);va+=more
    integrity([tr,va])
    x=x.to(dev);y=y.to(dev)
    model=WhineNet().to(dev)
    params=sum(p.numel() for p in model.parameters())
    print('training groups',len(x),'validation groups',len(y),'parameters',params,flush=True)
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.009)
    epochs=26
    batch=160
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,.0025,epochs=epochs,steps_per_epoch=math.ceil(len(x)/batch),pct_start=.13)
    state=OUT/'resume.pt'
    best=-1.;first=0;records=[]
    if state.exists():
        old=torch.load(state,weights_only=False,map_location=dev)
        model.load_state_dict(old['net']);opt.load_state_dict(old['opt']);sched.load_state_dict(old['schedule'])
        records=old['records'];first=len(records);best=old['best']
        print('Resuming at epoch',first+1)
    for step in range(first,epochs):
        torch.manual_seed(seed+step)
        model.train()
        losses=[]
        for ids in torch.randperm(len(x),device=dev).split(batch):
            q=x[ids].float()
            # Augment all variants in a group equally to prevent shortcut labels.
            mask=(torch.rand(len(ids),1,1,28,device=dev)>.052).float().repeat_interleave(32,dim=3)
            q=q*mask
            q=q+torch.randn(len(ids),1,6,1,device=dev)*.04
            q=q*(1+torch.randn(len(ids),1,6,1,device=dev)*.14)
            q=q+torch.randn(len(ids),1,6,896,device=dev)*.018
            scores=model(q.flatten(0,1)).view(-1,3)
            bg,weak,strong=scores.unbind(1)
            cls=2.*F.softplus(bg)+.70*F.softplus(-weak)+F.softplus(-strong)
            rank=F.softplus(.65+bg-weak)+.5*F.softplus(1.+bg-strong)+.25*F.relu(weak-strong)
            loss=(cls+.65*rank+.025*scores.abs().sum(1)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),3.)
            opt.step();sched.step()
            losses.append(loss.detach())
        val=predict(model,y)
        threshold=float(np.quantile(val[:,0],.99,method='higher'))
        metric=assess(val,threshold)
        priority=.35*metric['faint']['auc']+.15*metric['louder']['auc']+(.30*metric['faint']['credited']+.20*metric['louder']['credited'])/len(val)
        record=dict(epoch=step+1,loss=float(torch.stack(losses).mean()),val=metric,selection=priority,
                    threshold=threshold,seconds=round(time.monotonic()-start,1))
        records.append(record)
        if priority>best:
            best=priority
            torch.save(model.state_dict(),OUT/'best.tmp')
            (OUT/'best.tmp').replace(OUT/'best.pt')
        print('epoch',step+1, 'loss %.3f'%record['loss'],'val',metric['false'],metric['faint']['credited'],metric['louder']['credited'],'seconds',record['seconds'],flush=True)
        torch.save(dict(net=model.state_dict(),opt=opt.state_dict(),schedule=sched.state_dict(),best=best,records=records),OUT/'resume.tmp')
        (OUT/'resume.tmp').replace(state)
        save_json(records,OUT/'learning.json')
    choice=max(records,key=lambda r:r['selection'])
    model.load_state_dict(torch.load(OUT/'best.pt',map_location=dev,weights_only=True))
    t=choice['threshold']
    z,te=data('test')
    challenge,ch=data('test',True)
    integrity([tr,va,te+ch])
    val=predict(model,y);test=predict(model,z.to(dev))
    harder=predict(model,challenge.to(dev))
    package=OUT/'whine.pt'
    torch.save(model.cpu().state_dict(),OUT/'whine.part')
    (OUT/'whine.part').replace(package)
    cfg=dict(version=2,mode="monitor",epoch=choice['epoch'],threshold=t,sha256=digest(package),params=params,seed=seed,
             feature_sha256=digest(ROOT/'whine_features.py'),net_sha256=digest(ROOT/'robust_net.py'))
    save_json(cfg,OUT/'whine.json')
    result=dict(model=cfg,training_groups=len(tr),validation=report(val,va,t),test=report(test,te,t),new_test=report(harder,ch,t))
    save_json(result,OUT/'evaluation.json')
    print('FINAL',cfg,'test',result['test']['overall'],'elapsed',round(time.monotonic()-start,2))
if __name__=='__main__':main()
