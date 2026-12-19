"""Vary the acoustic envelope and speed of synthetic sources before spatial rendering."""
import numpy as np
from scipy.fft import rfft,irfft
from skyear.synth import synth_mono,FS

def tuned(n,rng,val):
    seed=int(rng.integers(2**31))
    # Smooth speed changes, including a held-out oscillatory throttle profile.
    style=str(rng.choice(['steady','sweep','pulse','hunting' if val else 'steps']))
    t=np.arange(n)/FS
    speed=rng.uniform(.78,1.19)
    delta=rng.uniform(.05,.23)*rng.choice([-1,1])
    if style=='steady':
        profile=np.zeros(n)
    elif style=='sweep':
        profile=np.linspace(-1,1,n)
    elif style=='pulse':
        profile=np.tanh(12*(t-.2*n/FS))-np.tanh(12*(t-.7*n/FS))-1
    elif style=='hunting':
        profile=np.sin(2*np.pi*rng.uniform(1,3)*t)
    else:
        profile=np.interp(t,np.linspace(0,n/FS,8),rng.uniform(-1,1,8))
    rate=speed*(1+delta*profile)
    index=np.cumsum(rate)
    size=max(n,int(index[-1])+2)
    size=256*((size+255)//256)
    v,meta=synth_mono(1,size,seed=seed)
    spec=rfft(v[0].numpy())
    hz=np.fft.rfftfreq(size,1/FS)
    stop=FS/2/max(1,rate.max())
    spec*=np.clip((stop-hz)/(.12*stop),0,1)
    bpf=meta['bpf'][0]
    missing=rng.random()<.35
    if missing:
        spec*=1-.97*np.exp(-.5*((hz-bpf)/(.13*bpf))**2)
    # Random broad resonances and attenuated partials.
    eq=rng.uniform(-9,9,12)
    spec*=10**(np.interp(np.log2(np.maximum(1,hz)),np.linspace(4,13,12),eq)/20)
    mono=np.interp(index,np.arange(size),irfft(spec,n=size))
    fade=rng.random()<.28
    if fade:
        mono*=.05+.95*np.exp(-.5*((t-rng.uniform(.2,n/FS-.2))/rng.uniform(.14,.47))**2)
    return mono.astype('f'),meta['cls'][0],dict(profile=style,rate=speed,depth=delta,
          missing=missing,fade=fade,bpf=bpf,rotors=meta['rotors'][0],blades=meta['blades'][0],seed=seed)
