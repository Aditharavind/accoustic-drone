"""Deterministic paired mixtures for binary presence. Synthetic distances are scenario inputs."""
from pathlib import Path
import json
import numpy as np
import torch
from scipy.fft import rfft,irfft
from skyear.any_drone import propagate
from skyear.noise import DIFFUSE
from skyear.presence import FS,WIN
from skyear.synth import synth_mono

OUT = Path('runs/any_drone')
CACHE = Path('features/cache')
BANK = Path('data_noise/esc50/noise_bank.npz')
SPLIT = json.loads(Path('reports/hybrid_comparison.json').read_text())['day7']['forest_split']
BOARDS = ('A8','B2','C9')


def init():
    global bank,cats,folds,clips
    torch.set_num_threads(1)
    with np.load(BANK) as data:
        bank,cats,folds = data['clips'],data['cats'],data['folds']
    clips = {sid:[np.load(CACHE/sid/(a+'.npy'),mmap_mode='r') for a in BOARDS]
             for sid in sum(SPLIT.values(),[])}


def crop(audio,n,rng):
    pos = int(rng.integers(len(audio)-n+1))
    return audio[pos:pos+n].astype('f')


def rms(x):
    return max(1e-6,float(np.sqrt((x[:,1:]**2).mean())))


def paths(mono,rng,diffuse=False):
    """Approximate unknown aperture by random projected delays for a virtual 128-mic plate."""
    n = len(mono)
    if diffuse:
        x = np.stack([np.roll(mono,rng.integers(n)) for _ in range(8)],1)
        return np.column_stack([x.mean(1)/4,x]).astype('f')
    # Oversampled delay histogram for the mean beam, individual channels use fractional delays.
    delays = rng.uniform(.15,.40)*np.sqrt(rng.random(128))*np.cos(rng.uniform(0,2*np.pi,128))
    delays *= rng.uniform(.05,1)/343
    delays += rng.normal(0,.00003,128)
    gains = 10**(rng.normal(0,1.5,128)/20)
    f = np.fft.rfftfreq(n,1/FS).astype('f')
    grid = np.linspace(0,FS/2,257)
    phase = np.exp(-2j*np.pi*grid[:,None]*delays)
    phase *= np.exp(1j*rng.normal(size=phase.shape)*np.minimum(grid[:,None]/3000,1.2))
    h = np.column_stack([(phase*gains).mean(1),phase[:,:8]*gains[:8]])
    transfer = np.stack([np.interp(f,grid,v) for v in h.T]).astype('complex64')
    return irfft(transfer*rfft(mono.astype('f'))[None,:],n=n,axis=1).T.copy()


def wind(n,rng):
    f = np.fft.rfftfreq(n,1/FS)
    gain = (1+(f/rng.uniform(30,200))**2)**-1.2
    gain[0] = 0
    x = irfft(rfft(rng.normal(size=(9,n)).astype('f'))*gain.astype('f'),n=n).T
    x[:,0] /= np.sqrt(128)
    return x*np.exp(np.interp(np.arange(n),np.linspace(0,n,9),rng.normal(0,.6,9))).astype('f')[:,None]


def bed(bg,noise_id,rng,noise_db,wind_db):
    ref = rms(bg)
    y = bg.copy()
    if noise_id is not None:
        v = paths(crop(bank[noise_id],len(y),rng),rng,cats[noise_id] in DIFFUSE)
        y += v*(ref/rms(v)*10**(noise_db/20))
    if wind_db is not None:
        v = wind(len(y),rng)
        y += v*(ref/rms(v)*10**(wind_db/20))
    return y


def synthetic(n,rng,classes=None):
    seed = int(rng.integers(2**31))
    src,meta = synth_mono(1,n,seed=seed,classes=classes)
    return src[0].numpy(),meta['cls'][0]


def pair(i):
    from skyear.any_drone import features
    rng = np.random.default_rng(728100+i)
    train = SPLIT['train']
    sid = rng.choice([s for s in train if '__background__' in s])
    bg = crop(clips[sid][rng.integers(3)],WIN,rng)
    ix = np.flatnonzero(folds<=4)
    noise_id = int(ix[i%len(ix)]) if i<3200 else None
    wind_db = rng.uniform(-15,12) if rng.random()<.5 else None
    neg = bed(bg,noise_id,rng,rng.uniform(-15,12),wind_db)
    n = int(rng.choice([1,2,3,4],p=[.55,.25,.13,.07]))
    pos = neg.copy()
    sources,distances = [],[]
    for j in range(n):
        if rng.random()<.30:
            key = rng.choice([s for s in train if '__drone__' in s])
            v = crop(clips[key][rng.integers(3)],WIN,rng)
        else:
            mono,key = synthetic(WIN,rng)
            v = paths(mono,rng)
        d = float(rng.choice([10,25,50,100,150,200,300,400,500]))
        ref_db = rng.uniform(4,31)
        pos += propagate(v*(rms(bg)/rms(v)*10**(ref_db/20)),d)
        distances.append(d)
        sources.append(str(key))
    snr = 20*np.log10(max(1e-6,rms(pos-neg)/rms(neg)))
    # Avoid shortcut features from gain or saturation, share the same scale within each pair.
    scale = min(1.,30000/max(np.abs(pos).max(),np.abs(neg).max(),1.))
    return (np.stack([features(neg*scale),features(pos*scale)]),
            dict(seed=728100+i,background=str(sid),noise_id=noise_id,wind_db=wind_db,
                 sources=sources,distances=distances,snr_db=float(snr)))


def batch(start):
    return [pair(i) for i in range(start,start+10)]


if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    OUT.mkdir(exist_ok=True)
    init()
    with ProcessPoolExecutor(14) as pool:
        rows = []
        for items in pool.map(batch,range(0,4000,10)):
            rows.extend(items)
            if len(rows)%200==0:
                print(len(rows),flush=True)
            if len(rows)%1000==0:
                np.savez(OUT/f'pairs_{len(rows)}.npz',x=np.stack([r[0] for r in rows[-1000:]]),
                         meta=json.dumps([r[1] for r in rows[-1000:]]))
