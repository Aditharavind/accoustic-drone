"""Frozen development challenge with recorded drone sources never used to fit the auxiliary net."""
import numpy as np, torch, json, sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from scipy.fft import rfft,irfft
from eval_public import collect
import generate_v2 as g
from whine_features import features,FS,N
D=Path('runs/sky8v2')
def case(i):
    rng=np.random.default_rng(781381+i)
    kind=g.KINDS[i%10]
    n=5*FS
    c=float([10,15,20,25,30,35,40,45,50][i%9])
    f=np.fft.rfftfreq(n,1/FS)
    bgs=backgrounds[i%4]
    k=int(rng.integers(min(map(len,bgs))-n+1))
    b=g.unit(np.stack([x[k:k+n,1] for x in bgs]))
    def transmit(x,m):
        delay=rng.uniform(-.55,.55,3)/g.speed(c)
        gain=10**(-g.air_db_m(f,c,rng.uniform(15,95))*m/20)
        direct=np.exp(-2j*np.pi*delay[:,None]*f)
        echo=1+rng.uniform(.05,.36)*np.exp(-2j*np.pi*rng.uniform(.003,.02,(3,1))*f)
        return g.unit(irfft((rfft(x)*gain*direct*echo).astype('complex64'),n=n))
    def loop(z):
        # Overlap-add short procedural clips, with smooth 100ms joins.
        a=g.unit(z).copy()
        ramp=np.linspace(0,1,1600)
        a[:1600]*=ramp
        a[-1600:]*=ramp[::-1]
        out=np.zeros(n+N,'f')
        for pos in range(0,n,N-1600):out[pos:pos+N]+=a
        return out[:n]
    road=kind if kind!='mixed' else str(rng.choice(g.KINDS[:6]))
    if road in g.KINDS[:6]:
        x=loop(g.small_motor(rng,road,True)[0]) if road in ('auto_rickshaw','scooter') else g.vehicle(n,rng,road,g.speed(c),unseen=True)[0]
        b+=transmit(x,rng.uniform(5,70))*10**(rng.uniform(-3,15)/20)
    if kind in ('phone','mixed'):
        b+=transmit(loop(g.phone(rng,True)[0]),rng.uniform(.6,6))*10**(rng.uniform(0,12)/20)
    if kind=='construction':
        b+=transmit(g.machine(n,rng,g.MACHINES[i//10%6],novel=True),rng.uniform(5,60))*10**(rng.uniform(-3,15)/20)
    b=g.unit(b)
    wave=public[i//10]
    k=int(rng.uniform(.2,.8)*(len(wave)-n))
    src=transmit(wave[k:k+n],rng.uniform(10,180))
    return np.stack([[features(500*sound[:,j:j+N]) for j in range(0,n-N+1,FS//2)] for sound in (b,b+src*.31622777,b+src)])
def make():
    global backgrounds,public
    backgrounds=[[np.load(f/(a+'.npy'),mmap_mode='r') for a in g.bank.BOARDS] for f in sorted(Path('features/cache').glob('20261207_line__background__*'))]
    public=[wav for label,clips in collect('data_public').items() for wav in clips]
    assert len(public)==24 and len(backgrounds)==4 and min(map(len,public))>=5*FS
    with ProcessPoolExecutor(max_workers=12,mp_context=mp.get_context('fork')) as pool:
        features_=np.stack(list(pool.map(case,range(240))))
    assert features_.shape==(240,3,7,6,896) and np.isfinite(features_).all()
    np.save(D/'sequence.npy',features_)
    print(features_.shape)
def check(name):
    from robust_net import WhineMonitor
    if name=='candidate':
        from whine_net import WhineMonitor
    monitor=WhineMonitor(D/name)
    def run(x):
        with torch.inference_mode():
            return torch.cat([monitor.model(t).sigmoid() for t in torch.from_numpy(x).split(256)]).numpy()>monitor.threshold
    x=np.load(D/'sequence.npy')
    pos=run(x.reshape(-1,6,896)).reshape(240,3,7)
    cont=(pos[:,:,2:]&pos[:,:,1:-1]&pos[:,:,:-2]).any(-1)
    def count(q):
        return dict(pairs=len(q),control=int(q[:,0].sum()),minus10=int((q[:,1]&~q[:,0]).sum()),equal=int((q[:,2]&~q[:,0]).sum()))
    result={kind:count(cont[j::10]) for j,kind in enumerate(g.KINDS)}
    result['all']=count(cont)
    with np.load(D/'recorded.npz') as f:
        y=run(f['R001'][66:])
        result['R001b']=dict(persistent=int((y[2:]&y[1:-1]&y[:-2]).sum()),windows=len(y))
    print(name,result['all'],result['R001b'])
    (D/name/'sequence.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':
    torch.set_num_threads(3)
    if 'make' in sys.argv:make()
    for name in sys.argv[1:]:
        if name!='make':check(name)
