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
def train(kind,pilot=False):
    seed=61107 if kind=='harmonic' else 61037
    rng=np.random.default_rng(seed);torch.manual_seed(seed)
    name=('pilot_' if pilot else '')+kind
    groups=[];meta=[]
    n=120 if pilot else 600
    for j in range(n):
        path=D/'cache'/f'train_{j:04}.npz'
        for _ in range(600):
            if path.exists():break
            time.sleep(1)
        with np.load(path) as f:
            groups.append(f['fine'][:,:,0])
            meta.extend(json.loads(str(f['meta'])))
    assert len(set(z['seed'] for z in meta))==10*n
    allx=np.concatenate(groups); del groups
    held=200 if pilot else 500
    x=torch.from_numpy(allx[:-held].astype('f'))
    val=allx[-held:]
    weak=torch.tensor(np.clip([(m['levels'][0]+21)/19 for m in meta],.22,.86),dtype=torch.float32)
    xr,yr,wr=recordings()
    net=SpectrumNet(kind)
    stats=x[::5].reshape(-1,C,F)
    net.mean.copy_(stats.mean((0,2),keepdim=True))
    net.std.copy_(stats.std((0,2),keepdim=True).clamp(min=.001))
    device='cpu'
    if '--cuda' in sys.argv:
        from skyear.gpu_health import sample,skip_reason
        state=sample()
        print('Admission',state)
        if not skip_reason(state) and torch.cuda.is_available():
            device='cuda'
            torch.cuda.set_per_process_memory_fraction(.028)
            torch.backends.cudnn.allow_tf32=True
    net=net.to(device)
    x,xr,yr,weak=[a.to(device) for a in (x,xr,yr,weak)]
    print('Training on',device)
    opt=torch.optim.AdamW(net.parameters(),lr=.0025,weight_decay=.007)
    epochs=3 if pilot else 14
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.00016)
    print('Fit',name,len(x),'triplets',len(xr),'real windows',len(val),'validation groups')
    best=-1.;log=[]
    for epoch in range(epochs):
        start=time.monotonic();net.train();losses=[]
        for idx in torch.randperm(len(x),device=device).split(64):
            n=len(idx)
            real=rng.choice(len(xr),size=n//2,replace=True,p=wr)
            u=torch.cat([x[idx].flatten(0,1),xr[real]],0)
            # Same frequency shift across all three members of a matched group.
            if rng.random()<.8:
                stretch=torch.empty(n+len(real),1,device=device).uniform_(.90,1.09)
                steps=torch.cat([stretch[:n].repeat_interleave(3,dim=0),stretch[n:]],0)
                loc=(torch.arange(F,device=device)*steps).round().long()
                loc=torch.minimum(loc,2*(F-1)-loc)
                u=u.gather(2,loc[:,None,:].expand(-1,C,-1))
            if rng.random()<.4:
                lo=int(rng.integers(0,F-54));u[:,:,lo:lo+int(rng.integers(10,54))]=net.mean
            z=net(u)
            neg,low,high=z[:3*n].reshape(n,3).unbind(1)
            w=weak[idx]
            # The same source at higher received power should have stronger evidence.
            loss=(1.55*fn.softplus(neg)+w*fn.softplus(-low)+fn.softplus(-high)).mean()/3.
            rank=(w*fn.softplus(.6+neg-low)+.7*fn.softplus(.25+low-high)+fn.softplus(1.+neg-high)).mean()/2.7
            reg=fn.binary_cross_entropy_with_logits(z[3*n:],yr[real])
            total=loss+.46*rank+.28*reg
            opt.zero_grad(set_to_none=True)
            total.backward()
            nn.utils.clip_grad_norm_(net.parameters(),2.)
            opt.step()
            losses.append(float(total.detach()))
        sched.step()
        net.eval()
        pred=scores(net,val)
        cut=np.quantile(pred[:,0],.96)
        add=((pred[:,1:]>cut)&(pred[:,:1]<=cut)).mean(0)
        auc=roc_auc_score(np.tile([0,1],len(pred)),pred[:,:2].ravel())
        metric=.5*auc+.32*add[0]+.18*add[1]
        rec=dict(epoch=epoch+1,loss=float(np.mean(losses)),weak_auc=auc,weak=add[0],strong=add[1],score=metric,seconds=round(time.monotonic()-start,2))
        if metric>best:
            best=metric
            p=D/(name+'.pt')
            torch.save(net.state_dict(),p.with_suffix('.tmp'))
            p.with_suffix('.tmp').replace(p)
            rec['save']=True
        log.append(rec)
        (D/(name+'.json')).write_text(json.dumps(log,indent=1))
        print(json.dumps(rec))
if __name__=='__main__':
    for name in (['spectral','harmonic'] if sys.argv[1]=='both' else [sys.argv[1]]):
        train(name,'--pilot' in sys.argv)
        if torch.cuda.is_initialized():torch.cuda.empty_cache()
