"""Build features for whole sessions, keeping all arrays and folds together."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import numpy as np

from any_mix import CACHE, BOARDS, OUT, SPLIT
from skyear.any_drone import extract
from skyear.presence import WIN,HOP
from skyear.clean_presence import correction


def compute(arrays):
    n = max([0]+[1+(len(x)-WIN)//HOP for x in arrays if x is not None])
    x = np.zeros((n,3,126),dtype='f')
    valid = np.zeros((n,3),bool)
    gaps = np.ones((n,3))
    for j,samples in enumerate(arrays):
        if samples is not None and len(samples)>=WIN:
            z,ok,lost = extract(samples)
            x[:len(z),j],valid[:len(z),j],gaps[:len(z),j] = z,ok,lost
    return dict(x=x,valid=valid,gaps=gaps,penalty=correction(arrays,valid))


def field(sid):
    if sid.startswith('R'):
        paths = [Path('runs/clean_presence/cache')/f'{sid}_{i}.npy' for i in range(3)]
    else:
        paths = [CACHE/sid/(a+'.npy') for a in BOARDS]
    arr = [np.load(p,mmap_mode='r') for p in paths]
    values = compute(arr)
    np.savez(OUT/'features'/(sid+'.npz'),**values)
    return sid,len(values['x'])


if __name__=='__main__':
    (OUT/'features').mkdir(exist_ok=True)
    with ProcessPoolExecutor(10) as pool:
        for sid,n in pool.map(field,sum(SPLIT.values(),[])+[f'R{i:03d}' for i in range(1,13)]):
            print(sid,n,flush=True)
