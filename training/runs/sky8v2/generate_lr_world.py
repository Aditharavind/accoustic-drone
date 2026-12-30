"""Generate 390 strictly source-disjoint noisy-world shards (28,000 train + 3,200 val triples) for LRNet v3.

Covers real-world environments missing from v8.5:
  - 25% speech_crowd: 1-5 overlapping real LibriSpeech speakers (speaker-disjoint train/val/test)
  - 25% bikes_cars:   1-2 overlapping revving motorcycles, scooters (comb/elec), auto-rickshaws, cars, trucks, buses
  - 20% urban_real:   1-2 real UrbanSound8K street clips (fold-disjoint) + ESC-50 hard environmental clips
  - 30% noisy_chaos:  SIMULTANEOUS car/bus + motorcycle/scooter + 2-4 people talking + UrbanSound8K/ESC-50 (+ 20% gen)
"""
import json
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'app'))
import bpf
import generate_hard as g
from climate_paths import paths
from expand import travel
from render import render
from generate_lr import _lengthen, _rms, _synth_generator, _resample_plates
from noisy_bank import NoisyWorldBank

FS = 16000
N = 32000
OUT = Path('runs/sky8v2/lr86_world/data')
SHARDS = {'train': 350, 'val': 40}  # 80 triples/shard -> 28,000 train + 3,200 val
PER_SHARD = 80
MODES = ('speech_crowd', 'bikes_cars', 'urban_real', 'noisy_chaos')


def _prepare_globals():
    global NBANK, CLEAN_TRAIN_DRONES, CHECK2_TRAIN, CHECK2_VAL, GEN_TRAIN
    g.prepare()
    NBANK = NoisyWorldBank()
    assert len(NBANK.speech['train']) > 100 and len(NBANK.speech['val']) > 50
    GEN_TRAIN = [np.load(f'runs/clean_presence/cache/R001_{i}.npy', mmap_mode='r')[:30 * FS] for i in range(3)]
    CLEAN_TRAIN_DRONES = [sid for sid in g.splits['train'][1]
                          if not sid.startswith('R0') and min(map(len, g.bank.clips[sid])) >= N]
    c2_dir = Path('runs/traffic_1218/data')
    if (c2_dir / 'A8.npy').exists():
        c2 = [np.load(c2_dir / f'{b}.npy', mmap_mode='r') for b in g.bank.BOARDS]
        CHECK2_TRAIN = [a[:15 * FS] for a in c2]
        CHECK2_VAL = [a[16 * FS:21 * FS] for a in c2]
    else:
        CHECK2_TRAIN = CHECK2_VAL = None


def _make_one(split, idx):
    train = (split == 'train')
    seed = (82000000 if train else 85000000) + idx
    rng = np.random.default_rng(seed)
    temp = float(rng.uniform(10.0, 50.0))
    rh = float(rng.uniform(15.0, 95.0))
    bg_ids, _, esc_ids = g.splits[split]

    # Pick mode with weights: 25% speech_crowd, 25% bikes_cars, 20% urban_real, 30% noisy_chaos
    r_m = idx % 20
    if r_m < 5:
        mode = 'speech_crowd'
    elif r_m < 10:
        mode = 'bikes_cars'
    elif r_m < 14:
        mode = 'urban_real'
    else:
        mode = 'noisy_chaos'

    use_c2 = (CHECK2_TRAIN is not None) and (rng.random() < (0.12 if train else 0.16))
    src_bg = (CHECK2_TRAIN if train else CHECK2_VAL) if use_c2 else g.bank.clips[str(rng.choice(bg_ids))]
    pos = int(rng.integers(0, min(map(len, src_bg)) - N + 1))
    bed = [a[pos:pos + N].astype(np.float32) for a in src_bg]

    def render3(mono):
        use_plate = rng.random() < 0.60
        return [render(mono, rng, temp) if use_plate else paths(mono, rng, g.speed(temp)) for _ in range(3)]

    def add_plates(dst, src, db):
        gain = _rms(dst) / _rms(src) * (10.0 ** (db / 20.0))
        for a, b in zip(dst, src):
            a += b * gain

    def add_mono(dst, mono, db):
        add_plates(dst, render3(mono), db)

    has_gen = False
    if mode == 'speech_crowd':
        sp, _ = NBANK.sample_speech(split, N, rng)
        add_mono(bed, sp, float(rng.uniform(1.0, 18.0)))
        if rng.random() < 0.45:
            y = g.bank.bank[int(rng.choice(esc_ids))]
            add_mono(bed, y[:N] if len(y) >= N else _lengthen(y, N), float(rng.uniform(-8.0, 6.0)))
        if rng.random() < 0.20:
            add_mono(bed, _lengthen(g.phone(rng, not train)[0], N), float(rng.uniform(-4.0, 10.0)))

    elif mode == 'bikes_cars':
        v1 = str(rng.choice(['motorcycle', 'scooter', 'auto_rickshaw', 'car', 'truck', 'bus'],
                            p=[0.30, 0.26, 0.16, 0.14, 0.07, 0.07]))
        y1 = (g.small_motor(rng, v1, not train)[0] if v1 in ('motorcycle', 'scooter', 'auto_rickshaw')
              else g.vehicle(N, rng, v1, g.speed(temp), not train)[0])
        add_mono(bed, y1 if len(y1) == N else _lengthen(y1, N), float(rng.uniform(2.0, 18.0)))
        if rng.random() < 0.65:
            v2 = str(rng.choice(['motorcycle', 'scooter', 'auto_rickshaw', 'car', 'bus', 'truck']))
            y2 = (g.small_motor(rng, v2, not train)[0] if v2 in ('motorcycle', 'scooter', 'auto_rickshaw')
                  else g.vehicle(N, rng, v2, g.speed(temp), not train)[0])
            add_mono(bed, y2 if len(y2) == N else _lengthen(y2, N), float(rng.uniform(-2.0, 14.0)))
        if rng.random() < 0.30:
            sp, _ = NBANK.sample_speech(split, N, rng, n_speakers=int(rng.choice([1, 2])))
            add_mono(bed, sp, float(rng.uniform(-4.0, 10.0)))

    elif mode == 'urban_real':
        u1, _ = NBANK.sample_urban(split, N, rng)
        if u1 is not None:
            add_mono(bed, u1, float(rng.uniform(1.0, 17.0)))
        if rng.random() < 0.55:
            u2, _ = NBANK.sample_urban(split, N, rng)
            if u2 is not None:
                add_mono(bed, u2, float(rng.uniform(-3.0, 13.0)))
        if rng.random() < 0.60:
            y = g.bank.bank[int(rng.choice(esc_ids))]
            add_mono(bed, y[:N] if len(y) >= N else _lengthen(y, N), float(rng.uniform(-5.0, 11.0)))
        if rng.random() < 0.35:
            sp, _ = NBANK.sample_speech(split, N, rng, n_speakers=int(rng.choice([1, 2, 3])))
            add_mono(bed, sp, float(rng.uniform(-4.0, 10.0)))

    else:  # noisy_chaos: car/bus + bike/scooter + 2-4 people talking + urban street (+ optional gen)
        car_k = str(rng.choice(['car', 'bus', 'truck']))
        add_mono(bed, g.vehicle(N, rng, car_k, g.speed(temp), not train)[0], float(rng.uniform(-1.0, 14.0)))
        bike_k = str(rng.choice(['motorcycle', 'scooter', 'auto_rickshaw']))
        add_mono(bed, _lengthen(g.small_motor(rng, bike_k, not train)[0], N), float(rng.uniform(-1.0, 14.0)))
        sp, _ = NBANK.sample_speech(split, N, rng, n_speakers=int(rng.choice([2, 3, 4])))
        add_mono(bed, sp, float(rng.uniform(-1.0, 14.0)))
        u1, _ = NBANK.sample_urban(split, N, rng)
        if u1 is not None:
            add_mono(bed, u1, float(rng.uniform(-3.0, 11.0)))
        if rng.random() < 0.22:
            has_gen = True
            if train and rng.random() < 0.45:
                add_plates(bed, _resample_plates(GEN_TRAIN, float(rng.uniform(0.55, 2.60)), N, rng), float(rng.uniform(-2.0, 14.0)))
            else:
                add_mono(bed, _synth_generator(N, rng, novel=not train), float(rng.uniform(-2.0, 15.0)))

    # Clean drone source (1-2 drones)
    count = int(rng.choice([1, 2], p=[0.80, 0.20]))
    rotor_raw = [np.zeros((N, 9), dtype=np.float32) for _ in range(3)]
    for j in range(count):
        if train and j == 0 and CLEAN_TRAIN_DRONES and rng.random() < 0.30:
            sid = str(rng.choice(CLEAN_TRAIN_DRONES))
            clip = g.bank.clips[sid]
            cpos = int(rng.integers(0, min(map(len, clip)) - N + 1))
            raw = [a[cpos:cpos + N].astype(np.float32) for a in clip]
            y = raw if rng.random() < 0.5 else render3(raw[0][:, 1])
        else:
            y = render3(g.tuned(N, rng, not train)[0])
        sc = float(rng.uniform(0.45, 1.0)) / _rms(y)
        for a, b in zip(rotor_raw, y):
            a += b * sc

    # 25% fixed-source-level 200-400m over noisy world, 75% SNR-calibrated (-16..+6 dB) over noisy world!
    fixed_lr = rng.random() < 0.25
    if fixed_lr:
        dist = int(rng.choice([150, 200, 250, 300, 350, 400]))
        ref = _rms(bed) / _rms(rotor_raw)
        atten = [travel(x, dist, temp, rh) for x in rotor_raw]
        levels = [float(rng.uniform(18.0, 25.0)), float(rng.uniform(27.0, 36.0))] if train else [20.0, 30.0]
        scale = ref
    else:
        dist = int(rng.choice([25, 60, 100, 150, 200, 300]))
        atten = [travel(x, dist, temp, rh) for x in rotor_raw]
        scale = _rms(bed) / _rms(atten)
        levels = [float(rng.uniform(-16.0, -7.0)), float(rng.uniform(-5.0, 6.0))] if train else [-10.0, 0.0]

    variants = [bed]
    for db in levels:
        arr = [a.copy() for a in bed]
        factor = scale * (10.0 ** (db / 20.0))
        for a, b in zip(arr, atten):
            a += b * factor
        variants.append(arr)

    peak = max(float(np.abs(a).max()) for row in variants for a in row)
    gain = min(1.0, 29000.0 / max(1e-6, peak))
    hi_list, br_list = [], []
    for row in variants:
        scaled = [np.rint(a * gain).astype(np.float32) for a in row]
        _, _, (hr, br) = bpf.extract_window(scaled)
        hi_list.append(hr); br_list.append(br)
    meta = dict(seed=seed, mode=mode, has_gen=has_gen, fixed_lr=fixed_lr,
                dist=dist, temp=round(temp, 1), rh=round(rh, 1), levels=[round(v, 1) for v in levels])
    return np.stack(hi_list).astype(np.float16), np.stack(br_list).astype(np.float16), meta


def _worker(job):
    split, shard_idx = job
    path = OUT / f'{split}_{shard_idx:03d}.npz'
    if path.exists():
        return shard_idx
    his, brs, metas = [], [], []
    base = shard_idx * PER_SHARD
    for k in range(PER_SHARD):
        h, b, m = _make_one(split, base + k)
        his.append(h); brs.append(b); metas.append(m)
    hi = np.stack(his)
    br = np.stack(brs)
    assert np.isfinite(hi).all() and np.isfinite(br).all()
    tmp = path.with_suffix('.tmp')
    with tmp.open('wb') as f:
        np.savez(f, hi=hi, br=br, meta=json.dumps(metas))
    tmp.replace(path)
    return shard_idx


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    _prepare_globals()
    jobs = [(split, k) for split, n in SHARDS.items() for k in range(n)]
    t0 = time.monotonic()
    n_workers = int(os.getenv('SKY_JOBS', '64'))
    print(f'Generating {len(jobs)} noisy-world shards ({len(jobs)*PER_SHARD} triples) with {n_workers} workers...', flush=True)
    with ProcessPoolExecutor(n_workers, mp_context=mp.get_context('fork')) as pool:
        futs = [pool.submit(_worker, j) for j in jobs]
        for done, fut in enumerate(as_completed(futs), 1):
            fut.result()
            if done % 25 == 0 or done == len(jobs):
                print(f'  {done}/{len(jobs)} shards ({time.monotonic()-t0:.1f}s)', flush=True)
    (OUT / 'COMPLETE').write_text(json.dumps(SHARDS))
    print('Done!', flush=True)


if __name__ == '__main__':
    main()
