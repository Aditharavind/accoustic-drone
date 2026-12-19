import numpy as np
from scipy.fft import rfft, irfft
from skyear.presence import FS
from traffic_mix import VEHICLES
def paths(mono,rng,sound,diffuse=False):
    """Approximate unknown aperture by random projected delays for a virtual 128-mic plate."""
    n = len(mono)
    if diffuse:
        x = np.stack([np.roll(mono,rng.integers(n)) for _ in range(8)],1)
        return np.column_stack([x.mean(1)/4,x]).astype('f')
    # Oversampled delay histogram for the mean beam, individual channels use fractional delays.
    delays = rng.uniform(.15,.40)*np.sqrt(rng.random(128))*np.cos(rng.uniform(0,2*np.pi,128))
    delays *= rng.uniform(.05,1)/sound
    delays += rng.normal(0,.00003,128)
    gains = 10**(rng.normal(0,1.5,128)/20)
    f = np.fft.rfftfreq(n,1/FS).astype('f')
    grid = np.linspace(0,FS/2,257)
    phase = np.exp(-2j*np.pi*grid[:,None]*delays)
    phase *= np.exp(1j*rng.normal(size=phase.shape)*np.minimum(grid[:,None]/3000,1.2))
    h = np.column_stack([(phase*gains).mean(1),phase[:,:8]*gains[:8]])
    transfer = np.stack([np.interp(f,grid,v) for v in h.T]).astype('complex64')
    return irfft(transfer*rfft(mono.astype('f'))[None,:],n=n,axis=1).T.copy()


def vehicle(n,rng,kind,sound,unseen=False):
    # Approximate a four-stroke engine firing order, engine load, tire noise, braking and pass-by.
    cylinders,lo,hi=VEHICLES[kind]
    t=np.arange(n)/FS
    if unseen:cylinders={'car':3,'bus':4,'truck':8,'motorcycle':1}[kind]
    rpm=rng.uniform(lo,hi)
    speed=rng.uniform(4,27) if rng.random()>.2 else 0.
    closest=rng.uniform(3,30)
    x=speed*(t-rng.uniform(-.4,t[-1]+.4))
    d=np.hypot(x,closest)
    slope=rng.uniform(-.35,.48)
    rev=rpm*(1+slope*(t/t[-1]-.5)+.012*np.sin(2*np.pi*rng.uniform(2,6)*t))
    if rng.random()<.35:rev*=1-rng.uniform(.1,.35)*(.5+.5*np.tanh(15*(t-rng.uniform(.1,t[-1]))))
    freq=rev*cylinders/120/(1+x*speed/(sound*d))
    phase=(np.cumsum(freq)*2*np.pi/FS).astype('f')
    sig=np.zeros(n,dtype='f')
    for h in [.5,1,1.5,2,3,4,5,6,7,8,10,12,14,17,20]:
        if h*freq.max()<7000:
            sig+=rng.uniform(.15,1.3)*h**(-.7)*np.sin(h*phase+rng.uniform(0,6.28))
    f=np.fft.rfftfreq(n,1/FS)
    def noise(center):
        w=rfft(rng.standard_normal(n,dtype='f'))
        y=irfft(w*((f/center)/(1+(f/center)**2.5)).astype('f'),n=n)
        return y/max(y.std(),1e-6)
    sig+=rng.uniform(.12,1.6)*noise(rng.uniform(300,1600)) + rng.uniform(.05,.6)*noise(95)
    if kind in ('bus','truck') and rng.random()<.5:
        dt=t-rng.uniform(.1,t[-1])
        sig+=1.6*noise(2800)*np.exp(-np.maximum(dt,0)*3)*(dt>0)
    sig*=closest/d
    return sig,dict(vehicle=kind,rpm=rpm,speed=speed,cylinders=cylinders)
