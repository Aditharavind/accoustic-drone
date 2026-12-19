"""SkyEar 8 v2. Reproducible matched scenes, disjoint source IDs across splits."""
import json, os, time, math, multiprocessing as mp
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from scipy.fft import rfft, irfft
import night_mix as original
import any_mix as bank
from expand import machine,MACHINES,air_db_m,speed
from climate_paths import vehicle
from tuning5 import tuned
from whine_features import features,N,FS

ROOT=Path('runs/sky8v2')
OUT=ROOT/'motor'
COUNTS={'train':40}
KINDS=['auto_rickshaw','motorcycle','scooter','car','truck','bus','phone','mixed','construction','ambient']
BLOCK=80
T=np.arange(N,dtype='f')/FS
F=np.fft.rfftfreq(N,1/FS).astype('f')
SEEDS={'train':521920000,'val':321950000,'test':321980000}

def prepare():
    global splits
    original.prepare()
    bank.clips['check_2']=[np.load('runs/traffic_1218/data/'+name+'.npy',mmap_mode='r') for name in bank.BOARDS]
    # Calibration excerpt, first 30 s only. Never use the rest of R001 in fitting.
    bank.clips['R001']=[np.load(f'runs/clean_presence/cache/R001_{j}.npy',mmap_mode='r')[:30*FS] for j in range(3)]
    splits={}
    for key,day,drones,folds in [
        ('train','20261205',original.real_ids[:8]+original.real_ids[10:14],(1,2,3)),
        ('val','20261204',[original.real_ids[8],'R005'],(4,)),
        ('test','20261206',[original.real_ids[9],'R011'],(5,))]:
        backgrounds=[sid for sid in original.bg_ids if sid.startswith(day)]
        if key!='train':continue
        backgrounds=['R001']
        esc=np.flatnonzero(np.isin(bank.folds,folds))
        assert len(esc) and backgrounds and len(drones)>=2
        for name in backgrounds+drones:
            assert min(map(len,bank.clips[name]))>=N
        splits[key]=(backgrounds,drones,esc)
    for col in range(3):
        x=[set(splits[k][col]) for k in splits]
        assert len(x)==1 and list(splits)==['train']
    OUT.mkdir(exist_ok=True)
    meta={k:dict(backgrounds=x[0],drones=x[1],esc_count=len(x[2]),shards=COUNTS[k]) for k,x in splits.items()}
    (OUT/'sources.json').write_text(json.dumps(meta,indent=2))

def rms(x):
    return max(.000001,float(np.sqrt(np.mean(x*x))))

def unit(x):
    y=np.asarray(x,dtype='f')
    return y/rms(y)

def clip(key,rng):
    a=bank.clips[key]
    i=int(rng.integers(min(map(len,a))-N+1))
    return np.stack([x[i:i+N,1] for x in a]).astype('f'),i

def phone(rng,novel):
    # Original generated melodies, percussion, ringing tones, small-speaker rolloff and saturation.
    mode=str(rng.choice(['song','ring','dance','chord']))
    root=440*2**((rng.integers(46,75)-69)/12)
    beat=60/rng.uniform(75,168)
    if mode in ['ring','dance']:beat*=.5
    idx=(T/beat).astype(int)
    scale=([0,2,3,7,8,12,14] if novel else [0,2,4,5,7,9,12])
    melody=rng.choice(scale,idx.max()+1)
    tone=root*2**(melody[idx]/12)
    env=np.minimum(1,(T%beat)*100)*np.exp(-(T%beat)*rng.uniform(.4,5))
    wave=np.zeros(N,'f')
    for ratio in ([1.,1.5,1.25] if mode in ('song','chord') else [1.,2.]):
        phase=2*np.pi*np.cumsum(tone*ratio*(1+.005*np.sin(34*T)))/FS
        for h in range(1,6):
            wave+=np.sin(phase*h+rng.uniform(0,6.28))*env*(tone*ratio*h<7400)/h
    if mode!='ring':
        q=T%beat
        kick=np.sin(6.283*(68*q+2.4*(1-np.exp(-46*q))))*np.exp(-15*q)
        wave+=rng.uniform(.2,1.2)*kick + rng.normal(size=N)*np.exp(-50*(T%(.5*beat)))*.27
    cutoff=rng.uniform(210,850)
    shape=1/(1+(cutoff/np.maximum(F,1))**4)/(1+(F/rng.uniform(3500,7200))**6)
    freq=rng.uniform(1200,3700)
    shape*=1+2*np.exp(-.5*((F-freq)/450)**2)
    filtered=irfft(rfft(wave)*shape,n=N)
    return np.tanh(unit(filtered)*rng.uniform(.3,2.2)),mode

def small_motor(rng,kind,novel):
    # Vary the cycle, order spectrum, pass-by, gear changes and throttle envelope.
    rpm=rng.uniform(950,5500 if kind=='auto_rickshaw' else 8000)
    electric=rng.random()<.23
    base=rpm/60*(rng.choice([3,5,8]) if electric else rng.choice([.5,1,1.5]))
    moving=rng.random()<.74
    u=np.interp(T,np.linspace(0,2,6 if novel else 4),rng.uniform(.75,1.3,6 if novel else 4))
    if not moving:u=1+.02*np.sin(9*T)
    hz=base*u*(1+.015*np.sin(6.28*rng.uniform(3,11)*T))
    phase=2*np.pi*np.cumsum(hz)/FS
    signal=np.zeros(N,'f')
    for k in range(1,16):
        signal+=rng.uniform(.15,1.5)*np.sin(k*phase+rng.uniform(0,6.28))*(k*hz<7400)/k**.65
    road=irfft(rfft(rng.standard_normal(N,dtype='f'))/(1+(F/rng.uniform(500,3200))**2),n=N)
    signal+=unit(road)*rng.uniform(.1,.9)
    if kind=='auto_rickshaw' and not electric:
        signal+=.45*np.tanh(4*np.sin(phase))*(1+.25*np.sin(.5*phase))
    if moving:signal/=np.hypot(1,(T-rng.uniform(-.3,2.3))*rng.uniform(.4,3))
    return signal, 'electric' if electric else 'combustion'

def render(wav,rng,c,rh,metres):
    # Separate delays and a reflection for each independent board clock.
    x=rfft(unit(wav))
    x*=np.power(10.,-air_db_m(F,c,rh)*metres/20).astype('f')
    delay=rng.uniform(-.6,.6,3)/speed(c)
    early=rng.uniform(.001,.020,3)
    gain=rng.uniform(.04,.58,(3,1))
    p=np.exp((-2j*np.pi*delay[:,None]*F).astype('complex64'))
    p*=1+gain*np.exp((-2j*np.pi*early[:,None]*F).astype('complex64'))
    return irfft(p*x,n=N,axis=1).astype('f')*rng.uniform(.7,1.2,(3,1)).astype('f')

def stationary_motor(rng,held):
    # Low-RPM engines with firing and shaft harmonics, enclosure resonances and load drift.
    f0=float(rng.choice([16.67,20.83,25,30,50,60]) if rng.random()<.72 else rng.uniform(15,72))
    f0*=rng.uniform(.93,1.07)
    wander=np.interp(T,np.linspace(0,2,8 if held else 5),rng.normal(0,rng.uniform(.0003,.016),8 if held else 5))
    phi=np.cumsum(2*np.pi*f0*(1+wander)/FS)
    orders=rng.choice(np.arange(1,65),size=int(rng.integers(13,33)),replace=False)
    z=np.zeros(N,'f')
    for n in orders:
        amp=rng.lognormal(0,.9)/n**.64
        z+=amp*np.sin(n*phi+rng.uniform(0,6.28))
    z+=rng.uniform(.1,1.2)*np.sin(rng.choice([4,8,9])*phi)
    body=irfft(rfft(rng.standard_normal(N,dtype='f'))/(1+(F/rng.uniform(220,2800))**2),n=N)
    return unit(z)+unit(body)*rng.uniform(.1,1.6)

def scene(i,split,return_audio=False):
    seed=SEEDS[split]+i
    rng=np.random.default_rng(seed)
    kind=KINDS[i%10]
    b=(i%80)//10
    c=10+5*b+rng.uniform(0,5)
    if i//80%8==0: c=float([10,15,20,25,30,35,40,45][b])
    if b==7 and i//80%8==1:c=50.
    rh=float(rng.uniform(15,95))
    held=split!='train'
    bgids,realids,esc=splits[split]
    sid=str(rng.choice(bgids))
    bed,offset=clip(sid,rng)
    assert offset+N<=30*FS
    bed=unit(bed)
    noises=[]
    def add(x,name,distance,level):
        v=render(x,rng,c,rh,distance)
        bed[:]+=unit(v)*10**((level-rng.uniform(5,28))/20)
        noises.append(name)
    if rng.random()<.08:
        add(stationary_motor(rng,held),'stationary_motor',rng.uniform(4,120),rng.uniform(-1,24))
    if rng.random()<.58:
        k=int(rng.choice(esc))
        add(bank.crop(bank.bank[k],N,rng),'esc:'+str(k),rng.uniform(2,105),rng.uniform(-15,8))
    if rng.random()<.50:
        wind=irfft(rfft(rng.standard_normal((3,N),dtype='f'))/(1+(F/110)**3),n=N)
        bed+=unit(wind)*10**(rng.uniform(-24,-1)/20)
        noises.append('wind')
    road=kind
    if kind=='mixed':road=str(rng.choice(KINDS[:6]))
    if road in KINDS[:6]:
        if road in ('auto_rickshaw','scooter'):
            x,sub=small_motor(rng,road,held)
        else:
            x,_=vehicle(N,rng,road,speed(c),unseen=held)
            sub='engine'
        add(x,road+':'+sub,rng.uniform(3,100),rng.uniform(-4,16))
    if kind in ('mixed','phone') or (kind!='ambient' and rng.random()<.29):
        x,sub=phone(rng,held)
        add(x,'phone:'+sub,rng.uniform(.35,12),rng.uniform(-8,14))
    if kind=='construction' or (kind!='ambient' and rng.random()<.14):
        typ=str(rng.choice(MACHINES))
        add(machine(N,rng,typ,novel=held),typ,rng.uniform(6,110),rng.uniform(-7,10))
    sources=[]
    drone=np.zeros_like(bed)
    for j in range(int(rng.choice([1,2,3],p=[.70,.22,.08]))):
        m=int(rng.choice([15,30,60,90,120,200,300,400,500]))
        if j==0 and not split=='test' and rng.random()<.28:
            key=str(rng.choice(realids))
            real,where=clip(key,rng)
            mono=real[int(rng.integers(3))]
            source=dict(recording=key,offset=where)
        else:
            mono,key,meta=tuned(N,rng,held)
            source=dict(family=key,style=meta['profile'],seed=meta['seed'],bpf=meta['bpf'])
        # Distance changes spectral loss. SNR is controlled separately, not a range prediction.
        source['absorption_path_m']=m
        drone+=unit(render(mono,rng,c,rh,m))*rng.uniform(.3,1.)
        sources.append(source)
    if rng.random()<.45:
        slope=np.clip((T-rng.uniform(-.5,.75))/rng.uniform(.18,.8),0,1)
        drone*=slope if rng.random()<.7 else slope[::-1]
    # Apply the same smooth capture response and channel noise to both classes.
    bed+=rng.uniform(.0005,.052)*rms(bed)*rng.standard_normal(bed.shape,dtype='f')
    eq=(10**(np.interp(F,np.linspace(0,8000,17),rng.uniform(-6,6,17))/20)).astype('f')
    bed=unit(irfft(rfft(bed)*eq,n=N))
    drone=unit(irfft(rfft(drone)*eq,n=N))
    snr=[float(rng.uniform(-18,-7)),float(rng.uniform(-5,8))]
    audio=np.stack([bed,bed+drone*10**(snr[0]/20),bed+drone*10**(snr[1]/20)])
    gain=min(30000/np.max(np.abs(audio)),rng.uniform(80,1700))
    audio=np.rint(audio*gain).astype('<i2')
    meta=dict(seed=seed,kind=kind,temperature_c=c,rh_pct=rh,background=sid,offset=offset,
              noise=noises,rotors=sources,snr_db=snr)
    if return_audio:return meta,audio
    return meta,np.stack([features(row) for row in audio]).astype('e')

def save(job):
    split,j=job
    file=OUT/f'{split}_{j:03}.npz'
    if file.exists():
        with np.load(file,allow_pickle=False) as f:
            if f['x'].shape==(BLOCK,3,6,896) and len(json.loads(str(f['meta'])))==BLOCK:return str(file)
    records=[scene(j*BLOCK+k,split) for k in range(BLOCK)]
    data=np.stack([x for _,x in records])
    assert np.isfinite(data).all() and data.shape==(BLOCK,3,6,896)
    with file.with_suffix('.partial').open('wb') as f:
        np.savez(f,x=data,meta=json.dumps([m for m,_ in records],separators=(',',':')))
    file.with_suffix('.partial').replace(file)
    return file.name

if __name__=='__main__':
    prepare()
    tasks=[(s,j) for j in range(max(COUNTS.values())) for s,n in COUNTS.items() if j<n]
    start=time.monotonic()
    with ProcessPoolExecutor(int(os.getenv('SKY_JOBS','24')),mp_context=mp.get_context('fork')) as pool:
        for k,fut in enumerate(as_completed([pool.submit(save,job) for job in tasks]),1):
            name=fut.result()
            if k==1 or k%5==0 or k==len(tasks):print(k,len(tasks),name,k*BLOCK,'groups',round(time.monotonic()-start,1),'s',flush=True)
    (OUT/'COMPLETE.tmp').write_text(json.dumps(COUNTS))
    (OUT/'COMPLETE.tmp').replace(OUT/'COMPLETE')
