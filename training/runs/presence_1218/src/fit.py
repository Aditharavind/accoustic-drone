from arrival import *
from skyear.gpu_health import sample,skip_reason
import json,time,os,sys
from sklearn.metrics import roc_auc_score
torch.set_num_threads(6)
torch.set_num_interop_threads(1)
torch.set_flush_denormal(True)
def load():
    train=[];val=[];labels=[];test=[];known=set()
    for folder,key,n,stop in [(Path('runs/change_1218'),'train',400,350),(ROOT,'pairs',720,660)]:
        for j in range(n):
            path=folder/'cache'/f'{key}_{j:04}.npz'
            for _ in range(900):
                if path.exists():break
                time.sleep(1)
            with np.load(path,allow_pickle=False) as f:
                meta=json.loads(str(f['meta']))
                assert not set(m['seed'] for m in meta)&known
                known.update(m['seed'] for m in meta)
                (train if j<stop else val).append(f['fine'])
                (labels if j<stop else test).extend(meta)
    assert len(known)==6720
    return np.concatenate(train),np.concatenate(val),labels,test
def fit(raw,val,meta,device,kind):
    seed={'local':31489,'harmonics':44371}[kind]
    rng=np.random.default_rng(seed);torch.manual_seed(seed)
    net=DifferenceCNN(kind)
    stats=torch.from_numpy(raw[::10].astype('f')).reshape(-1,16,1024)
    net.mean.copy_(stats.mean((0,2),keepdim=True))
    net.std.copy_(stats.std((0,2),keepdim=True).clamp(min=.0001))
    net.to(device)
    x=torch.as_tensor(raw,device=device)
    weak=torch.as_tensor(np.clip([(m['levels'][0]+20)/13 for m in meta],.28,.90),dtype=torch.float,device=device)
    epochs=18
    optimizer=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,epochs,eta_min=.0001)
    hist=[];best=-1.
    for epoch in range(epochs):
        net.train();t=time.monotonic();losses=[]
        for idx in torch.randperm(len(x),device=device).split(56):
            n=len(idx)
            a=x[idx].float()
            if rng.random()<.8:
                scale=torch.empty(n,1,1,1,device=device).uniform_(.92,1.09)
                ix=(torch.arange(1024,device=device)*scale).round().long()
                a=a.gather(-1,torch.minimum(ix,2046-ix).expand(-1,4,16,-1))
            if rng.random()<.35:
                j=int(rng.integers(0,985))
                a[:,:,:,j:j+int(rng.integers(6,40))]=net.mean
            prev=a[:,:1].expand(-1,3,-1,-1).reshape(-1,16,1024)
            now=a[:,1:].reshape(-1,16,1024)
            neg,faint,equal=net(prev,now).reshape(n,3).unbind(1)
            w=weak[idx]
            cls=(1.72*F.softplus(neg)+w*F.softplus(-faint)+F.softplus(-equal)).mean()/3.2
            rank=(w*F.softplus(.7+neg-faint)+.75*F.softplus(.4+faint-equal)+F.softplus(1+neg-equal)).mean()/2.4
            hard=F.softplus(neg).topk(max(1,n//8)).values.mean()
            loss=cls+.43*rank+.06*hard
            optimizer.zero_grad(set_to_none=True);loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),2.)
            optimizer.step();losses.append(loss.detach())
        schedule.step();net.eval()
        z=score(net,np.repeat(val[:,0],3,axis=0),val[:,1:].reshape(-1,16,1024)).reshape(-1,3)
        auc=float(roc_auc_score(np.tile([0,1],len(z)),z[:,:2].flatten()))
        cut=np.quantile(z[:,0],.98)
        hit=((z[:,1:]>cut)&(z[:,:1]<=cut)).mean(0)
        measure=.35*auc+.40*hit[0]+.25*hit[1]
        r=dict(epoch=epoch+1,loss=float(torch.stack(losses).mean()),auc=auc,detected=hit.tolist(),quality=float(measure),seconds=round(time.monotonic()-t,2))
        if measure>best:
            best=measure
            path=ROOT/(kind+'.pt')
            torch.save(net.state_dict(),path.with_suffix('.part'));os.replace(path.with_suffix('.part'),path)
            r['sha256']=digest(path)
        hist.append(r)
        print(kind,r,flush=True)
        (ROOT/(kind+'.json')).write_text(json.dumps(hist,indent=2))
    return max(hist,key=lambda z:z['quality'])
def main():
    x,val,meta,vm=load()
    assert len(x)==6060 and len(val)==660
    gpu=sample()
    for _ in range(5):
        if not skip_reason(gpu):break
        time.sleep(3);gpu=sample()
    target='cpu'
    if not skip_reason(gpu) and torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(.043)
        torch.backends.cudnn.allow_tf32=True
        target='cuda'
    report=dict(train=len(x),val=len(val),recorded=sum(m['real'] for m in meta),multi=sum(m['count']>1 for m in meta),device=target,gpu=gpu)
    print(report)
    for kind in ['local','harmonics']:
        report[kind]=fit(x,val,meta,target,kind)
        if target=='cuda':torch.cuda.empty_cache()
    (ROOT/'fit.json').write_text(json.dumps(report,indent=2));print(report)
if __name__=='__main__':main()
