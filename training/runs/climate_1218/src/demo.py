"""A fixed, purely synthetic session for exercising a disconnected dashboard."""
import json, torch
import numpy as np
from scipy.io import wavfile
from climate_mix import machine,paths,travel,speed,FS,D,mix
from skyear.synth import synth_mono

def main():
    torch.set_num_threads(1)
    rng=np.random.default_rng(77891)
    temp,rh=32,65
    n=24*FS
    t=np.arange(n,dtype='f')/FS
    tool=machine(n,rng,'jackhammer',True)
    rotor,meta=synth_mono(1,n,seed=29281)
    fade=np.clip(np.minimum(t-6,16-t)*2,0,1)
    arrays=[]
    for i in range(3):
        m=travel(paths(tool,rng,speed(temp)),25,temp,rh)
        d=travel(paths(rotor[0].numpy(),rng,speed(temp)),70,temp,rh)
        w=mix.wind(n,rng)
        y=m/mix.rms(m)+.28*w/mix.rms(w)+3.2*fade[:,None]*d/mix.rms(d)
        arrays.append(y)
    x=np.stack(arrays)
    x=(x*min(800,24000/np.abs(x).max())).round().astype('<i2')
    assert x.shape==(3,n,9)
    folder=D/'demo'
    folder.mkdir(exist_ok=True)
    np.savez_compressed(folder/'construction.npz',audio=x)
    wavfile.write(folder/'construction.wav',FS,x[0,:,1].copy())
    print('seed 29281, 6–16 s, temperature',temp,'humidity',rh,'blade pass',meta['bpf'][0])
if __name__=='__main__':main()
