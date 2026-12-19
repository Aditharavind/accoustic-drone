from spectrum_net import *
from any_mix import SPLIT
from night_mix import NEW
import json,time,sys,os
from sklearn.metrics import roc_auc_score
torch.set_num_threads(5)
torch.set_num_interop_threads(1)
torch.set_flush_denormal(True)
def recordings():
    data=[];target=[];weight=[]
    for sid in SPLIT['train']+NEW+['check_2']:
        with np.load(D/'cache'/('real_'+sid+'.npz')) as f:
            ok=f['valid'].all(1)
            if sid=='check_2':ok[27:]=False
            a=f['fine'][ok]
        if not len(a):continue
        data.append(a)
        target.extend([int(sid in NEW or '__drone__' in sid)]*len(a))
        weight.extend([(2 if sid in NEW or sid=='check_2' else 1)/len(a)]*len(a))
    target=np.array(target)
    weight=np.array(weight)
    for label in (0,1):weight[target==label]/=weight[target==label].sum()
    return torch.from_numpy(np.concatenate(data).astype('f')),torch.tensor(target,dtype=torch.float32),weight/weight.sum()
from reject_net import build,logits,DEST,margin
def dataset(key,n):
    a=[];m=[]
    for i in range(n):
        with np.load(DEST/'cache'/f'{key}_{i:04d}.npz') as f:
            a.append(f['fine'])
            m+=json.loads(str(f['meta']))
    assert len(set(z['seed'] for z in m))==6*n
    return np.concatenate(a),m
def run():
    from skyear.gpu_health import sample,skip_reason
    rng=np.random.default_rng(6071);torch.manual_seed(6071)
    device='cpu'
    state=sample();print('GPU',state)
    if not skip_reason(state) and torch.cuda.is_available():
        device='cuda'
        torch.cuda.set_per_process_memory_fraction(.035)
        torch.backends.cudnn.allow_tf32=True
    raw,m=dataset('train',440)
    val,vm=dataset('val',60)
    assert not set(z['seed'] for z in m)&set(z['seed'] for z in vm)
    x=torch.from_numpy(raw.astype('f'))
    xr,yr,wr=recordings()
    net=build()
    stats=x[::4].reshape(-1,C,F)
    net.mean.copy_(stats.mean((0,2),keepdim=True))
    net.std.copy_(stats.std((0,2),keepdim=True).clamp(min=.001))
    net.to(device)
    x,xr,yr=[a.to(device) for a in (x,xr,yr)]
    print('Device',device,'train groups',len(x),'real windows',len(xr),'val groups',len(val))
    labels=torch.tensor([0,1,2,3,3],device=device)
    weight=torch.tensor([.85,1.35,1.,.48,1.],device=device)
    opt=torch.optim.AdamW(net.parameters(),lr=.0025,weight_decay=.007)
    epochs=20
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.00013)
    best=-1;hist=[]
    for epoch in range(epochs):
        t=time.monotonic();net.train();losses=[]
        for idx in torch.randperm(len(x),device=device).split(48):
            n=len(idx)
            real=rng.choice(len(xr),size=n//2,replace=True,p=wr)
            u=torch.cat([x[idx].flatten(0,1),xr[real]],0)
            if rng.random()<.75:
                stretch=torch.empty(n+len(real),1,device=device).uniform_(.91,1.09)
                steps=torch.cat([stretch[:n].repeat_interleave(5,dim=0),stretch[n:]],0)
                loc=(torch.arange(F,device=device)*steps).round().long()
                u=u.gather(2,torch.minimum(loc,2*(F-1)-loc)[:,None,:].expand(-1,C,-1))
            if rng.random()<.35:
                lo=int(rng.integers(0,F-54));u[:,:,lo:lo+int(rng.integers(10,54))]=net.mean
            z=net(u)
            ce=(fn.cross_entropy(z[:5*n],labels.repeat(n),reduction='none').reshape(n,5)*weight).mean()
            p=z[:,2:].logsumexp(1)-z[:,:2].logsumexp(1)
            bg,traffic,drone,weak,strong=p[:5*n].reshape(n,5).unbind(1)
            rank=(.5*fn.softplus(.45+traffic-weak)+fn.softplus(.8+traffic-strong)+
                  .6*fn.softplus(.3+weak-strong)+fn.softplus(.8+bg-drone)).mean()/3.1
            reg=fn.binary_cross_entropy_with_logits(p[5*n:],yr[real])
            loss=ce+.5*rank+.31*reg
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),2.)
            opt.step()
            losses.append(loss.detach())
        sched.step();net.eval()
        z=logits(net,val);a=margin(z)
        cut=float(np.quantile(a[:,2:],.95))
        rates=(a>cut).mean(0)
        auc=roc_auc_score(np.tile([1,0],len(a)),a[:,[1,3]].ravel())
        score=.45*auc+.55*rates[1]
        rec=dict(epoch=epoch+1,loss=float(torch.stack(losses).mean()),auc=float(auc),suppression=rates.tolist(),score=float(score),seconds=round(time.monotonic()-t,2))
        if score>best:
            best=score
            p=DEST/'traffic.pt'
            torch.save(net.state_dict(),p.with_suffix('.tmp'));os.replace(p.with_suffix('.tmp'),p)
            rec['sha256']=digest(p)
        hist.append(rec);print(json.dumps(rec))
        (DEST/'training.json').write_text(json.dumps(hist,indent=1))
    print('Selected',max(hist,key=lambda r:r['score']))
if __name__=='__main__':run()
