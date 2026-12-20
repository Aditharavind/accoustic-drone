"""Disconnected, synthetic plane-wave check through the real packet decoder."""
import time
import numpy as np
from sound_direction import array_geometry, BOARDS

def render(signal, azimuth, elevation, seed=101, pace=False, noise=140., temperature=32.,layout=None):
    positions, speed = array_geometry(temperature,layout)
    a, e = np.deg2rad([azimuth, elevation])
    wave = np.array([np.cos(e)*np.cos(a), np.cos(e)*np.sin(a), np.sin(e)])
    offsets = {}
    for name in BOARDS:
        samples = (positions[name] @ wave)*(16000/speed)
        whole = np.floor(samples).astype(int)
        offsets[name] = (whole+64, (samples-whole).astype('f'))
    rng = np.random.default_rng(seed)
    y = np.pad(np.asarray(signal, dtype='f'), (64,64))
    start = time.monotonic()
    for hop in range(len(signal)//8000):
        stamp = (hop+1)*.5
        for ix,name in enumerate(BOARDS,1):
            offset, frac = offsets[name]
            ix0 = offset + np.arange(8000*hop,8000*(hop+1))[:,None]
            x = y[ix0]*(1-frac) + y[ix0+1]*frac + noise*rng.standard_normal(ix0.shape,dtype='f')
            packets = np.zeros((2000,1048),np.uint8)
            packets[:,8:12] = [0xeb,0x90,0x55,0xcc]
            packets[:,12:16] = np.arange(hop*2000,(hop+1)*2000,dtype='<u4').view('u1').reshape(-1,4)
            packets[:,24:] = np.clip(x,-32000,32000).astype('<i2').view('u1').reshape(2000,-1)
            yield stamp, ix, 2000, packets.tobytes()
        if pace:
            time.sleep(max(0, start+stamp-time.monotonic()))
        yield stamp,0,0,b''

def angle_demo(pace, temperature=32.,layout=None):
    t = np.arange(12*16000)/16000
    phase = np.cumsum(252+2*np.sin(6*t)+.9*np.sin(13*t))*2*np.pi/16000
    tone = sum(np.sin(k*phase+.23*k*k)/np.sqrt(k) for k in range(1,12))
    return render(750*tone, 60, 20, pace=pace, temperature=temperature,layout=layout)
