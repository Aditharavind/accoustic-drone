from compare import *
from sequence_net import Verifier
from sequential import apply_rule,two_of_three,bounded
class Temporal(Compare):
    prefix='seq_'
    suffix='_seq'
    def __init__(self,cal=False):
        super().__init__()
        self.model=Verifier()
        self.model.net=self.net
        self.model.nets=self.old.eng.nets
        if not cal:
            self.options=read(DEST/'sequence.json')
            assert self.options['sha256']==digest(DEST/'verifier.npz')
    def score(self,v,verify=False):
        h=self.model.encode(v['fine'])
        clean=v['valid'].all(-1)&(v['gaps'].max(-1)<=.01)
        s=self.model.series(v['fine'],h,clean)
        return self.old.run(v,verify=verify)['current'],s
    def flags(self,a,f):
        return dict(prior=a,guarded=bounded(a,f,self.options['confirm']),**{k:apply_rule(a,f,self.options[k]) for k in ['confirm','sequence']})
    def cases(self,key):
        return self.groups(key,96 if key=='cal' else 288,DEST)
    def real_peak(self):
        from any_mix import SPLIT
        maxima=[]
        for k in SPLIT['calibration']+['R001']:
            v=archive(D/'cache'/('real_'+k+'.npz'))
            if k=='R001':v={k:a[:60] for k,a in v.items()}
            a,s=self.score(v)
            maxima.append(float(two_of_three(s).max()))
        return maxima

def metrics(y,meta):
    control=y[:,0].any(-1)
    pos=y[:,1:]
    if 'start' in meta[0]:
        start=np.array([m['start'] for m in meta])[:,None,None]
        t=2.+np.arange(y.shape[-1])/2
        region=(t>start)&(t<=start+5)
        gross=(pos&region).any(-1)
        onset=(pos&region&~np.pad(pos[:,:,:-1],[(0,0),(0,0),(1,0)])).any(-1)
    else:
        gross=onset=pos.any(-1)
    return control,gross,onset&~control[:,None]
def selection():
    b=Temporal(cal=True)
    real=b.real_peak()
    datasets=[b.cases(key) for key in ('cal','dynamic')]
    print('calibration ready',real)
    def report(low,high):
        cut=dict(low=float(low),high=float(high))
        for key,(a,s,meta) in zip(['static','dynamic'],datasets):
            c,g,h=metrics(a,meta)
            f,q,r=metrics(apply_rule(a,s,cut),meta)
            cut[key]=dict(false=int(f.sum()),added_false=int((f&~c).sum()),detected=r.sum(0).tolist(),lost=(h&~r).sum(0).tolist(),lost_gross=(g&~q).sum(0).tolist())
        return cut
    base=report(-99.,99.)
    def eligible(row):
        for key in ['static','dynamic']:
            old=base[key];new=row[key]
            lim=np.asarray(old['detected'])*[.06,.025]
            if new['false']>old['false'] or new['added_false']>2:return False
            if np.any(np.maximum(new['lost'],new['lost_gross'])>lim):return False
        return True
    # First pick the most effective rejection threshold that retains the calibration detections.
    def order(row):
        keys=[row[k] for k in ['static','dynamic']]
        return (sum(k['false'] for k in keys),sum(sum(k['lost']) for k in keys),row['low'])
    grid=[base]+[report(lo,99.) for lo in np.arange(-6.,1.01,.125)]
    confirm=min(filter(eligible,grid),key=order)
    # Admit a separate new alert path only if it improves the weighted detection count
    # under both control budgets and never triggers in the real calibration recordings.
    candidate=[confirm]+[report(confirm['low'],hi) for hi in np.arange(-1.,8.01,.125) if hi>max(real)+.05 and hi>confirm['low']]
    def objective(row):
        return sum(2*r['detected'][0]+r['detected'][1]-4*r['false'] for r in [row['static'],row['dynamic']]),row['high']
    chosen=max(filter(eligible,candidate),key=objective)
    result=dict(sha256=digest(DEST/'verifier.npz'),real=real,prior=base,confirm=confirm,sequence=chosen)
    store('sequence_grid',grid+candidate)
    store('sequence',result)
    print(result)
if __name__=='__main__':
    import sys
    if sys.argv[1]=='calibrate':selection()
    else:
        b=Temporal()
        for key in sys.argv[1:]:
            if key in ['field','recorded']:b.actual(key=='field')
            else:b.scenes(key,*dict(road=(288,ROOT),far=(96,ROOT),entry=(144,D),pure=(144,DEST),esc=(100,D),challenge=(144,D),unseen=(288,DEST),finalroad=(288,DEST))[key])
