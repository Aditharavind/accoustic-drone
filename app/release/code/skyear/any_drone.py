"""Binary rotor-sound evidence from two seconds of array audio. No identity or count head."""
import numpy as np
from scipy.fft import rfft, irfft
from .augment import absorption_db_per_m
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from collections import deque
from scipy.special import logit
from .hybrid import digest
from .clean_presence import CleanPresence, correction, updates
from .portable import BinaryForest
from .presence import FS, WIN, HOP, window_view, health, array_scores

FRAME = 4000
TAPER = np.hanning(FRAME).astype('f')
GRID = np.geomspace(24, 1550, 700)
LINES = np.rint(GRID[:,None]*np.arange(1,13)*FRAME/FS).astype(int)
MASK = LINES < 1750
INDEX = LINES.clip(max=1749)
WEIGHT = MASK / np.sqrt(np.arange(1,13))
WEIGHT = (WEIGHT/np.sqrt((WEIGHT**2).sum(1, keepdims=True))).astype('f')
BANDS = [(20,125),(125,375),(375,875),(875,1750)]


def db(power):
    return 10*np.log10(power+1e-12)


def features(x):
    """Use spectral contrasts, agreement over time and across mics. No absolute level."""
    if x.shape != (WIN,9):
        raise ValueError('Expected two seconds of nine-channel audio')
    z = rfft(window_view(x.astype('f',copy=False), FRAME, FRAME//2)*TAPER,axis=-1)[:,:,:1750]
    p = np.abs(z)**2
    indiv = p[:,1:].mean(1)
    plate = p[:,0]
    # Phase consistency across time for four disjoint microphone pairs.
    a,b = z[:,1:5],z[:,5:]
    cross = (a*b.conj()).mean(0)
    consistent = (np.abs(cross)**2 / ((np.abs(a)**2).mean(0)*(np.abs(b)**2).mean(0)+1e-12)).mean(0)
    beam = db(plate.mean(0))-db(indiv.mean(0))
    out = []
    for lo,hi in BANDS:
        c = consistent[lo:hi]
        q = beam[lo:hi]
        out.extend([c.mean(),c.std(),np.partition(c,-8)[-8:].mean(),q.mean(),q.std()])
    for power in (indiv,plate):
        log = db(power)
        local = np.clip(log-uniform_filter1d(log,25,axis=1),-25,25)
        avg = local.mean(0)
        peak = maximum_filter1d(avg,3)
        lines = np.clip(peak[INDEX],0,12)*MASK
        comb = (lines*WEIGHT).sum(1)
        best = lines[comb.argmax()]
        out.extend([comb.max(),comb.max()-np.median(comb),np.sort(best)[-3],(best>4).sum(),
                    np.partition(comb,-12)[-12],np.std(comb)])
        dyn = (np.clip(maximum_filter1d(local,3,axis=1)[:,INDEX],0,12)*WEIGHT).sum(-1).max(1)
        out.extend([dyn.mean(),dyn.std(),dyn.min()])
        # A true source can be spread across multiple nearby lines or move within a window.
        for lo,hi in BANDS:
            v = avg[lo:hi]
            top = np.argpartition(v,-8)[-8:]+lo
            band = local[:,lo:hi]
            level = db(power[:,lo:hi].mean(1))
            out.extend([v.max(),avg[top].mean(),np.square(v.clip(0,15)).mean(),
                        ((v==peak[lo:hi])&(v>4)).sum(),band.max(1).mean(),band.max(1).std(),
                        local[:,top].std(0).mean(),(local[:,top]>4).mean(),level.std(),
                        consistent[top].mean(),beam[top].mean()])
    return np.asarray(out,dtype='f')


def extract(x):
    x = np.ascontiguousarray(x,dtype='f')
    valid,gaps = health(x)
    valid &= window_view(np.isfinite(x[:,0]), WIN, HOP).all(1)
    f = np.zeros((len(valid),126),dtype='f')
    for i in np.flatnonzero(valid):
        f[i] = features(x[i*HOP:i*HOP+WIN])
    return f,valid,gaps


def fuse(original,extra,penalty,previous=()):
    """Only add support during periods clear of sustained machinery. Reset on blind audio."""
    recent = deque(previous,maxlen=7)
    result = np.array(original,dtype=float,copy=True)
    for i,value in enumerate(original):
        if not np.isfinite(value):
            recent.clear()
            continue
        recent.append(penalty[i])
        if max(recent)==0 and np.isfinite(extra[i]):
            result[i] += .65 * np.clip(extra[i]+.5,0.,1.)
    return result


class AnyDrone(CleanPresence):
    """Shared presence score for any number of sources, no drone identity or count output."""
    def __init__(self,config,device='cpu'):
        super().__init__(config,device)
        if digest(config['auxiliary']) != config['auxiliary_sha256']:
            raise ValueError('Incorrect binary presence checkpoint')
        self.aux = BinaryForest(config['auxiliary'])

    def combined(self,arrays,previous=()):
        primary,valid,lost = super().score(arrays)
        penalty = correction(arrays,valid)
        if not len(primary):
            return primary,valid,lost,penalty
        x = np.zeros((*valid.shape,self.aux.n_features_in_),dtype='f')
        for j,arr in enumerate(arrays):
            for i in np.flatnonzero(valid[:,j]):
                x[i,j] = features(arr[i*HOP:i*HOP+WIN])
        extra = logit(np.clip(array_scores(self.aux,x,valid),.005,.995))
        return fuse(primary,extra,penalty,previous),valid,lost,penalty

    def replay(self,arrays):
        yield from updates(*self.combined(arrays),self.config)

    def step(self,state,t,arrays):
        if len(arrays)!=3 or any(x is not None and x.shape!=(WIN,9) for x in arrays):
            raise ValueError('Expected three [32000,9] arrays or None for missing boards')
        raw,valid,lost,penalty=self.combined(arrays,state.penalties)
        if not len(raw):
            return state.step(t,np.nan,np.zeros(3,bool),np.ones(3),0.)
        return state.step(t,raw[0],valid[0],lost[0],penalty[0])


def propagate(source,meters,ref=10.):
    """Spreading and frequency loss relative to ref. Never normalize after propagation."""
    if meters < ref:
        raise ValueError('Distance must be at least the reference range')
    freq = np.fft.rfftfreq(len(source),1/FS)
    gain = (ref/meters)*10**(-absorption_db_per_m(freq)*(meters-ref)/20)
    return irfft(rfft(source,axis=0)*gain.astype('f')[:,None],n=len(source),axis=0)
