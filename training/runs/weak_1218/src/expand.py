"""Paired presence scenes over a range of temperature and relative humidity."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import json,time
import numpy as np
from scipy.fft import rfft,irfft
import traffic_mix as road
from traffic_mix import FS,WIN,features,base,mix
from climate_paths import paths,vehicle
D=Path('runs/million_1218')
MACHINES=('jackhammer','excavator','concrete_mixer','circular_saw','compressor','pile_driver')
def air_db_m(hz,c,rh):
    """ISO 9613-1 at 101.325 kPa. RH and water concentration in percent."""
    if not -20<=c<=50 or not 0<rh<=100: raise ValueError('Invalid climate')
    kelvin=c+273.15
    theta=kelvin/293.15
    water=rh*10**(4.6151-6.8346*(273.16/kelvin)**1.261)
    oxygen=24+40400*water*(.02+water)/(.391+water)
    nitrogen=(9+280*water*np.exp(-4.17*(theta**(-1/3)-1)))/np.sqrt(theta)
    f2=np.square(np.asarray(hz,dtype=float))
    relax=.01275*np.exp(-2239.1/kelvin)*oxygen/(oxygen**2+f2)
    relax+=.1068*np.exp(-3352/kelvin)*nitrogen/(nitrogen**2+f2)
    return 8.686*f2*(1.84e-11*np.sqrt(theta)+theta**(-2.5)*relax)
def speed(c):
    return 343.2*np.sqrt((273.15+c)/293.15)
def travel(src,m,c,rh):
    if not 10<=m<=500:raise ValueError('Expected 10 to 500 m')
    hz=np.fft.rfftfreq(len(src),1/FS)
    gain=(10./m)*10**(-air_db_m(hz,c,rh)*(m-10)/20)
    return irfft(rfft(src,axis=0)*gain.astype('f')[:,None],n=len(src),axis=0)
def machine(n,rng,kind,novel=False):
    t=np.arange(n,dtype='f')/FS
    def rand(a,b):return float(rng.uniform(a,b))
    def colored(fc):
        f=np.fft.rfftfreq(n,1/FS)/fc
        a=irfft(rfft(rng.standard_normal(n,dtype='f'))*(f/(1+f**2.7)).astype('f'),n)
        return a/max(a.std(),1e-6)
    def motor(freq,orders,drift):
        hz=freq*(1+drift*np.sin(rand(1,7)*t+rand(0,6))+rand(-.04,.04)*(t/t[-1]-.5))
        phase=(2*np.pi/FS)*np.cumsum(hz,dtype=float)
        return sum(rand(.3,1)*np.sin(k*phase+rand(0,6))/k**.65 for k in range(1,orders+1) if k*hz.max()<7300)
    def strikes(rate,decay):
        times=np.arange(-2/rate,t[-1]+2/rate,1/rate)+rand(0,1/rate)
        times+=rng.normal(0,.04/rate,len(times))
        idx=np.searchsorted(times,t,side='right')-1
        assert idx.min()>=0
        elapsed=t-times[idx]
        return rng.uniform(.55,1.2,len(times))[idx]*np.exp(-elapsed*decay)
    load=.5+.5*np.sin(rand(.7,4)*t+rand(0,6))
    diesel=motor(rand(23,67),18,.03)
    if kind=='jackhammer':
        x=colored(1350)+.5*motor(rand(85,165),8,.03)
        y=x*strikes(rand(12,28) if not novel else rand(29,36),rand(42,94))+.22*diesel
    elif kind=='excavator':
        y=diesel*(.3+load)+load*(.65*motor(rand(350,850),5,.21)+.45*colored(530))+.2*colored(93)
    elif kind=='concrete_mixer':
        y=diesel+(.1+load)*colored(260)+.8*strikes(rand(2,7),16)*colored(1420)
    elif kind=='circular_saw':
        y=motor(rand(45,110),14,.08)+(.2+load)*(motor(rand(1300,3500),4,.07)+colored(2900))
    elif kind=='compressor':
        y=motor(rand(22,56),28,.004)+.25*colored(320)+load**5*colored(2300)
    elif kind=='pile_driver':
        y=.22*diesel+strikes(rand(.9,2.5),rand(8,22))*(2*colored(95)+colored(1050))
    else:raise ValueError(kind)
    if novel:y+=.33*np.roll(y,int(rand(.006,.060)*FS))+.15*colored(160)
    assert np.isfinite(y).all() and np.abs(y).max()<100
    return y.astype('f')
def prepare():
    global tools,holdout
    road.prepare()
    holdout=[k for k in mix.SPLIT['test'] if '__background__' in k]
    tools=np.isin(mix.cats,['chainsaw','hand_saw','engine','vacuum_cleaner','washing_machine'])
def group(i,val):
    test=i<1000
    seed=95100000+i
    rng=np.random.default_rng(seed)
    c=float(rng.uniform(-10,45))
    rh=float(rng.uniform(15,95))
    sound=speed(c)
    sid='check_2' if rng.random()<.25 else str(rng.choice(holdout if test else base.bg_ids))
    bg=(road.site if sid=='check_2' else mix.clips[sid])[rng.integers(3)]
    if sid=='check_2':bg=bg[22*FS:] if test else bg[16*FS:21*FS] if val else bg[:15*FS]
    bg=mix.crop(bg,WIN,rng)
    pool=np.flatnonzero(mix.folds==5) if test else base.validation if val else base.esc
    if rng.random()<.42:pool=pool[tools[pool]]
    idx=int(rng.choice(pool)) if rng.random()<.62 else None
    wind=rng.uniform(-16,9) if rng.random()<.58 else None
    bed=mix.bed(bg,idx,rng,rng.uniform(-13,10),wind)
    kind='none'
    vehicle_kind='none'
    if rng.random()<.65:
        kind=str(rng.choice(MACHINES))
        raw=machine(WIN,rng,kind,novel=test)
        v=paths(raw,rng,sound)
        ref=rng.uniform(-9,19)
        bed+=travel(v,rng.uniform(10,95),c,rh)*(mix.rms(bg)/mix.rms(v)*10**(ref/20))
    if rng.random()<.56:
        vehicle_kind=str(rng.choice(list(road.VEHICLES)))
        v=paths(vehicle(WIN,rng,vehicle_kind,sound,unseen=test)[0],rng,sound)
        bed+=v*(mix.rms(bg)/mix.rms(v)*10**(rng.uniform(-12,10)/20))
    motor=rng.random()<.16
    if motor:
        gen=base.motor(rng)
        bed+=gen*(mix.rms(bg)/mix.rms(gen)*10**(rng.uniform(-15,7)/20))
    sources=[]
    tuning=[]
    total=np.zeros_like(bg)
    for j in range(int(rng.choice([1,2,3,4],p=[.62,.23,.11,.04]))):
        if not val and rng.random()<.22:
            key=str(rng.choice(base.real_ids))
            tuning.append("recorded")
            src=mix.crop(mix.clips[key][rng.integers(3)],WIN,rng)
        else:
            mono,key,params=road.tuned(WIN,rng,val)
            tuning.append(params["profile"])
            src=paths(mono,rng,sound)
        total+=src*(mix.rms(bg)/mix.rms(src)*10**(rng.uniform(5,37)/20))
        sources.append(key)
    near=int(rng.integers(10,70))
    far=500 if rng.random()<.30 else int(rng.integers(80,500))
    a=travel(total,far,c,rh)
    b=travel(total,near,c,rh)
    levels=[float(20*np.log10(mix.rms(z)/mix.rms(bed))) for z in (a,b)]
    audio=[bed,bed+a,bed+b]
    gain=min(1,30000/max(np.abs(z).max() for z in audio))
    return np.stack([features(z*gain) for z in audio]),dict(seed=seed,temperature_c=c,rh_pct=rh,machine=kind,vehicle=vehicle_kind,wind_db=wind,background=sid,noise=idx,near=near,far=far,snr=levels,sources=sources,tuning=tuning,motor=motor)
def block(j):
    dest=D/'blocks'/f'{j:03d}.npz'
    if not dest.exists():
        rows=[group(j*100+k,j<20) for k in range(100)]
        x=np.stack([r[0] for r in rows])
        assert x.shape==(100,3,126) and np.isfinite(x).all()
        with dest.with_suffix('.part').open('wb') as f:np.savez(f,x=x,meta=json.dumps([r[1] for r in rows]))
        dest.with_suffix('.part').replace(dest)
    return j
if __name__=='__main__':
    prepare()
    (D/'blocks').mkdir(parents=True,exist_ok=True)
    expected=np.array([.1,.3,1.1,2.8,5.,9.,22.9,76.6])
    actual=air_db_m(np.array([63,125,250,500,1000,2000,4000,8000]),20,70)*1000
    print('20C 70% dB/km',actual,flush=True)
    assert np.allclose(actual,expected,atol=.1,rtol=.02)
    start=time.monotonic()
    with ProcessPoolExecutor(48) as pool:
        for j in pool.map(block,range(300)):print(j+1,300,round(time.monotonic()-start,1),flush=True)
