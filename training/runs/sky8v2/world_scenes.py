"""Generate matched 5-7s chronological sequences for universal noisy environments (train=600, val=240).

Strictly source-disjoint from all held-out test splits (uses train/val LibriSpeech speakers,
UrbanSound8K folds 1-6 train / 7-8 val, ESC-50 folds 1-3 train / 4 val, tuned() drones).
"""
import json
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'app'))
import bpf
from lr_net import LRModel
import generate_hybrid as g
from generate_lr import _synth_generator, _resample_plates
from noisy_bank import NoisyWorldBank

ROOT = Path('runs/sky8v2')
OUT = ROOT / 'v86' / 'paired' / 'world'
LR_DIR = ROOT / 'lr86_world' / 'model'
FS = 16000
SIZES = {'train': 600, 'val': 240}
SUITES = ('speech_crowd', 'urban_real', 'bikes_cars', 'noisy_chaos')


def _init_worker():
    global LR_MODEL, NBANK, GEN_TRAIN
    torch.set_num_threads(1)
    LR_MODEL = LRModel(LR_DIR)
    NBANK = NoisyWorldBank()
    GEN_TRAIN = [np.load(f'runs/clean_presence/cache/R001_{i}.npy', mmap_mode='r')[:30 * FS] for i in range(3)]
    g.init()


def _rms(plates):
    return max(1e-6, float(np.mean([g.g.bank.rms(x.astype('f', copy=False)) ** 2 for x in plates]) ** 0.5))


def _score_variant(plates):
    feats, hrs, brs = bpf.extract_sequence(plates)
    with torch.inference_mode():
        h = torch.from_numpy(np.ascontiguousarray(hrs, dtype=np.float32))
        b = torch.from_numpy(np.ascontiguousarray(brs, dtype=np.float32))
        lr = LR_MODEL.model(h, b).numpy().astype(np.float32)
    assert np.isfinite(feats).all() and np.isfinite(lr).all()
    return feats, lr


def _make_one(job):
    split, i = job
    target = OUT / f'{split}_{i:04d}.npz'
    if target.is_file():
        return
    train = (split == 'train')
    suite = SUITES[i % 4]
    seed = (76000000 if train else 78000000) + i
    rng = np.random.default_rng(seed)
    n = (7 if i % 2 else 5) * FS
    start = 3 if i % 2 else 0
    m = n - start * FS
    temp = float(rng.uniform(10.0, 50.0))
    rh = float(rng.uniform(15.0, 95.0))
    bg_ids, _, esc_ids = g.g.splits[split]
    src_bg = g.g.bank.clips[str(rng.choice(bg_ids))]
    pos = int(rng.integers(0, min(map(len, src_bg)) - n + 1))
    bed = [a[pos:pos + n].astype('f') for a in src_bg]

    def render(mono):
        return [g.render(mono, rng, temp) for _ in bed]

    def add(mono, db):
        src = render(mono)
        gain = _rms(bed) / _rms(src) * (10.0 ** (db / 20.0))
        for a, b in zip(bed, src):
            a += b * gain

    if suite == 'speech_crowd':
        sp, _ = NBANK.sample_speech(split, n, rng)
        add(sp, float(rng.uniform(2.0, 17.0)))
        if rng.random() < 0.45:
            y = g.g.bank.bank[int(rng.choice(esc_ids))]
            add(g.lengthen(y, n), float(rng.uniform(-6.0, 6.0)))
    elif suite == 'urban_real':
        u1, _ = NBANK.sample_urban(split, n, rng)
        if u1 is not None:
            add(u1, float(rng.uniform(2.0, 16.0)))
        if rng.random() < 0.55:
            u2, _ = NBANK.sample_urban(split, n, rng)
            if u2 is not None:
                add(u2, float(rng.uniform(-2.0, 12.0)))
        if rng.random() < 0.5:
            y = g.g.bank.bank[int(rng.choice(esc_ids))]
            add(g.lengthen(y, n), float(rng.uniform(-4.0, 10.0)))
    elif suite == 'bikes_cars':
        v1 = str(rng.choice(['motorcycle', 'scooter', 'auto_rickshaw', 'car', 'truck', 'bus'],
                            p=[0.30, 0.25, 0.17, 0.14, 0.07, 0.07]))
        y1 = (g.lengthen(g.g.small_motor(rng, v1, not train)[0], n)
              if v1 in ('motorcycle', 'scooter', 'auto_rickshaw')
              else g.g.vehicle(n, rng, v1, g.g.speed(temp), not train)[0])
        add(y1, float(rng.uniform(3.0, 17.0)))
        if rng.random() < 0.65:
            v2 = str(rng.choice(['car', 'motorcycle', 'scooter', 'auto_rickshaw', 'bus', 'truck']))
            y2 = (g.lengthen(g.g.small_motor(rng, v2, not train)[0], n)
                  if v2 in ('motorcycle', 'scooter', 'auto_rickshaw')
                  else g.g.vehicle(n, rng, v2, g.g.speed(temp), not train)[0])
            add(y2, float(rng.uniform(-2.0, 13.0)))
    else:  # noisy_chaos
        car_k = str(rng.choice(['car', 'bus', 'truck']))
        add(g.g.vehicle(n, rng, car_k, g.g.speed(temp), not train)[0], float(rng.uniform(0.0, 13.0)))
        bike_k = str(rng.choice(['motorcycle', 'scooter', 'auto_rickshaw']))
        add(g.lengthen(g.g.small_motor(rng, bike_k, not train)[0], n), float(rng.uniform(0.0, 13.0)))
        sp, _ = NBANK.sample_speech(split, n, rng, n_speakers=int(rng.choice([2, 3, 4])))
        add(sp, float(rng.uniform(0.0, 13.0)))
        u1, _ = NBANK.sample_urban(split, n, rng)
        if u1 is not None:
            add(u1, float(rng.uniform(-2.0, 10.0)))
        if rng.random() < 0.20:
            add(_synth_generator(n, rng, novel=not train), float(rng.uniform(-2.0, 14.0)))

    src = g.g.tuned(m, rng, not train)[0]
    plates = render(src)
    dist = int(rng.choice([50, 100, 150, 200, 300, 400]))
    atten = [g.travel(x, dist, temp, rh) for x in plates]
    levels = [float(rng.uniform(-15.0, -7.0)), float(rng.uniform(-4.0, 5.0))] if train else [-10.0, 0.0]
    scale = _rms(bed) / _rms(atten)
    variants = [bed]
    for db in levels:
        arr = [a.copy() for a in bed]
        for a, b in zip(arr, atten):
            a[-m:] += b * scale * (10.0 ** (db / 20.0))
        variants.append(arr)
    gain = min(1.0, 29000.0 / max(float(abs(a).max()) for row in variants for a in row))
    scaled = [[np.rint(a * gain).astype('f') for a in row] for row in variants]

    z = np.stack([g.seq(row) for row in scaled])
    xs, lrs = [], []
    for row in scaled:
        xf, lr = _score_variant(row)
        xs.append(xf); lrs.append(lr)
    x = np.stack(xs); lr = np.stack(lrs)
    meta = dict(seed=seed, suite=suite, start=start, temperature=temp, rh=rh, path_m=dist, levels=levels)
    tmp = target.with_suffix('.tmp')
    with tmp.open('wb') as stream:
        np.savez(stream, z=z, x=x, lr=lr, meta=json.dumps(meta))
    tmp.replace(target)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    g.prepare()
    jobs = [(s, i) for s, n in SIZES.items() for i in range(n)]
    n_workers = int(os.getenv('SKY_JOBS', '28'))
    t0 = time.monotonic()
    print(f'Generating {len(jobs)} noisy-world train/val sequence groups with {n_workers} workers...', flush=True)
    with ProcessPoolExecutor(n_workers, mp_context=mp.get_context('fork'), initializer=_init_worker) as pool:
        futs = [pool.submit(_make_one, j) for j in jobs]
        for done, fut in enumerate(as_completed(futs), 1):
            fut.result()
            if done % 60 == 0 or done == len(jobs):
                print(f'  world_scenes {done}/{len(jobs)} ({time.monotonic()-t0:.1f}s)', flush=True)
    print(f'Done in {time.monotonic()-t0:.1f}s!', flush=True)


if __name__ == '__main__':
    main()
