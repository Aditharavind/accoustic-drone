from evaluate import Bench,archive,read,data,D,ROOT,json,np,time
from filtered import history_score,DEST,digest,margin,logits,load
class Run:
    def __init__(self):
        self.net=load()
        self.old=Bench()
    def score(self,v,verify=False):
        z=margin(logits(self.net,v['fine']))
        clean=v['valid'].all(-1)&(v['gaps'].max(-1)<=.01)&np.isfinite(z)
        f=history_score(z,clean)
        return self.old.run(v,verify=verify)['current'],f
    def groups(self,split,n,root,batch=8):
        meta=[];orig=[];scores=[]
        for i in range(0,n,batch):
            rows=[]
            for j in range(i,min(i+batch,n)):
                p=root/'cache'/f'{split}_{j:04}.npz'
                for _ in range(180):
                    if p.exists():break
                    time.sleep(1)
                obj=archive(p) if split in ['tune','challenge'] else data(p)
                meta+=json.loads(str(obj.pop('meta')))
                rows.append(obj)
            x={k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
            a,f=self.score(x,verify=i==0)
            orig.append(a);scores.append(f)
            if i%48==0:print(split,i,n,flush=True)
        assert len(set(z['seed'] for z in meta))==len(meta)
        a=np.concatenate(orig);f=np.concatenate(scores)
        assert len(a)==len(meta)
        path=DEST/'cache'/(split+getattr(self,'suffix','')+'_scores.npz')
        np.savez(path,a=a,f=f,meta=json.dumps(meta))
        return a,f,meta
def choose(a,f):
    before=a.any(-1)
    credit=before[:,1:]&~before[:,:1]
    grid=[]
    for threshold in np.arange(-5.,6.01,.125):
        flagged=a&(f<=threshold)
        y=flagged.any(-1)
        lost=~y[:,1:]
        rec=dict(cut=float(threshold),false=int(y[:,0].sum()),lost=(lost&before[:,1:]).sum(0).tolist(),lost_clean=(lost&credit).sum(0).tolist(),kept=y[:,1:].sum(0).tolist(),credited=(y[:,1:]&~y[:,:1]).sum(0).tolist())
        grid.append(rec)
    def select(limits):
        valid=[z for z in grid if (z['lost']<=np.array(limits)*before[:,1:].sum(0)).all() and (z['lost_clean']<=np.array(limits)*credit.sum(0)).all()]
        return min(valid,key=lambda z:(z['false'],sum(z['lost_clean']),sum(z['lost']),-z['cut']))
    info=dict(sha256=digest(DEST/'traffic.pt'),n=len(a),original=before.sum(0).tolist(),credited=credit.sum(0).tolist(),balanced=select([.05,.02]),strict=select([.20,.08]))
    (DEST/'calibration.json').write_text(json.dumps(grid,indent=1))
    (DEST/'config.json').write_text(json.dumps(info,indent=2))
    print(info)
if __name__=='__main__':
    a,f,m=Run().groups('cal',96,DEST)
    choose(a,f)
