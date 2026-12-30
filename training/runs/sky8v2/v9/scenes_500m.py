"""Generate SkyEar 9.0 500 m chronological sequence suites:
  1. range500/test (240 groups): EXACT official range_check.py 500 m held-out test protocol!
     - 240 fresh backgrounds across all 10 urban kinds (g.make('test', 480+i))
     - 24 strictly held-out data_public drones propagated to 500 m via ISO 9613-1 at snr10 = [20, 30] dB
  2. far500/train (600 groups) + far500/val (240 groups):
     - Long 7 s / 9 s chronological sequences (so 4.5 s mean9 & deep_k=7..8 500 m integrators calibrate!)
     - 250-500 m fixed-source propagation + multipath + turbulence + wind + speech/urban/bikes/generator
     - 100% strictly source-disjoint from test pools!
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

_HERE = Path(__file__).resolve()
sys.path.insert(0, str(_HERE.parent.parent))
sys.path.insert(0, str(_HERE.parent))
_V9_APP = _HERE.parent / 'app_v9'
if _V9_APP.exists():
    sys.path.insert(0, str(_V9_APP))

import bpf
from lr_net import LRModel
import generate_hybrid as g
import domain_rand as dr
from generate_lr import _synth_generator, _resample_plates
from noisy_bank import NoisyWorldBank

ROOT = Path('runs/sky8v2')
V9 = ROOT / 'v9'
LR_DIR = V9 / 'lr_model'
FS = 16000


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


def _make_range500_test(i):
    """Exact official range_check.py 240-scene 500 m held-out test protocol."""
    target = V9 / 'paired' / 'range500' / f'test_{i:04d}.npz'
    if target.is_file():
        return
    clips = g.make('test', 480 + i, keep=True)
    bed = clips[0]
    seed = 7121230 + i
    rng = np.random.default_rng(seed)
    n = len(bed[0])
    temp = float(rng.choice([10, 20, 30, 40, 45, 50]))
    humidity = float(rng.uniform(15, 95))
    wave = g.pub[(i // 10) % 24]
    start = 3 if n == 7 * FS else 0
    length = n - FS * start
    pos = int((len(wave) - length) * rng.uniform(0.08, 0.92))
    source = [g.render(wave[pos:pos + length], rng, temp) for _ in bed]
    level = _rms(bed) / _rms(source)
    variants = [bed]
    for snr10 in (20, 30):
        audio = [a.copy() for a in bed]
        for a, b in zip(audio, source):
            a[-length:] += g.travel(b, 500, temp, humidity) * (level * (10.0 ** (snr10 / 20.0)))
        variants.append(audio)
    gain = min(1.0, 29500.0 / max(float(abs(a).max()) for row in variants for a in row))
    scaled = [[np.rint(a * gain).astype('f') for a in row] for row in variants]

    z = np.stack([g.seq(row) for row in scaled])
    xs, lrs = [], []
    for row in scaled:
        xf, lr = _score_variant(row)
        xs.append(xf); lrs.append(lr)
    meta = dict(seed=seed, start=start, kind=g.g.KINDS[i % 10], temperature=temp, rh=humidity,
                path_m=500, levels=[20, 30], fixed_source=True)
    tmp = target.with_suffix('.tmp')
    with tmp.open('wb') as stream:
        np.savez(stream, z=z, x=np.stack(xs), lr=np.stack(lrs), meta=json.dumps(meta))
    tmp.replace(target)


def _make_far500_tv(split, i):
    """Long 7-9 s 350-500 m chronological sequences for train (600) and val (240)."""
    target = V9 / 'paired' / 'far500' / f'{split}_{i:04d}.npz'
    if target.is_file():
        return
    train = (split == 'train')
    seed = (96000000 if train else 97000000) + i
    rng = np.random.default_rng(seed)
    n = (9 if i % 2 else 7) * FS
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

    # Realistic outdoor 500 m background: ambient + optional vehicles, speech, urban, or generator
    bg_type = i % 5
    if bg_type == 0:  # wind/ambient + ESC
        y = g.g.bank.bank[int(rng.choice(esc_ids))]
        add(g.lengthen(y, n), float(rng.uniform(-8.0, 7.0)))
    elif bg_type == 1:  # road vehicles
        vk = str(rng.choice(['car', 'truck', 'bus', 'motorcycle', 'scooter', 'auto_rickshaw']))
        yv = (g.lengthen(g.g.small_motor(rng, vk, not train)[0], n)
              if vk in ('motorcycle', 'scooter', 'auto_rickshaw')
              else g.g.vehicle(n, rng, vk, g.g.speed(temp), not train)[0])
        add(yv, float(rng.uniform(-2.0, 14.0)))
    elif bg_type == 2:  # people talking + urban street
        sp, _ = NBANK.sample_speech(split, n, rng, n_speakers=int(rng.choice([1, 2, 3])))
        add(sp, float(rng.uniform(-2.0, 14.0)))
        u1, _ = NBANK.sample_urban(split, n, rng)
        if u1 is not None:
            add(u1, float(rng.uniform(-5.0, 10.0)))
    elif bg_type == 3:  # real urban street
        u1, _ = NBANK.sample_urban(split, n, rng)
        if u1 is not None:
            add(u1, float(rng.uniform(0.0, 15.0)))
        if rng.random() < 0.5:
            y = g.g.bank.bank[int(rng.choice(esc_ids))]
            add(g.lengthen(y, n), float(rng.uniform(-6.0, 8.0)))
    else:  # generator / motor at 400-500 m site (or FPV + generator in train)
        if train and rng.random() < 0.45:
            p0 = int(rng.integers(0, 30 * FS - n + 1))
            src_g = [a[p0:p0 + n].astype('f') for a in GEN_TRAIN]
            gain = _rms(bed) / _rms(src_g) * (10.0 ** (float(rng.uniform(0.0, 16.0)) / 20.0))
            for a, b in zip(bed, src_g):
                a += b * gain
        else:
            add(_synth_generator(n, rng, novel=not train), float(rng.uniform(0.0, 16.0)))

    # Drone source (diverse tuned + multirotor)
    src = g.g.tuned(m, rng, not train)[0]
    plates = render(src)
    dist = int(rng.choice([350, 400, 450, 500], p=[0.15, 0.25, 0.25, 0.35])) if train else 500
    ref = _rms(bed) / _rms(plates)
    atten = [g.travel(x, dist, temp, rh) for x in plates]
    levels = [20, 30]
    variants = [bed]
    for db in levels:
        arr = [a.copy() for a in bed]
        for a, b in zip(arr, atten):
            a[-m:] += b * ref * (10.0 ** (db / 20.0))
        variants.append(arr)
    gain = min(1.0, 29000.0 / max(float(abs(a).max()) for row in variants for a in row))
    scaled = [[np.rint(a * gain).astype('f') for a in row] for row in variants]

    z = np.stack([g.seq(row) for row in scaled])
    xs, lrs = [], []
    for row in scaled:
        xf, lr = _score_variant(row)
        xs.append(xf); lrs.append(lr)
    meta = dict(seed=seed, suite='far500', bg_type=bg_type, start=start, temperature=temp, rh=rh,
                path_m=dist, levels=levels, fixed_source=True)
    tmp = target.with_suffix('.tmp')
    with tmp.open('wb') as stream:
        np.savez(stream, z=z, x=np.stack(xs), lr=np.stack(lrs), meta=json.dumps(meta))
    tmp.replace(target)


def _make_site_tv(split, i):
    """Official check_2[0:15s] train (120) and check_2[16:21s] val (16) roadside sequences."""
    target = V9 / 'paired' / 'site' / f'{split}_{i:04d}.npz'
    if target.is_file():
        return
    train = (split == 'train')
    seed = (98000000 if train else 99000000) + i
    rng = np.random.default_rng(seed)
    c2_dir = Path('runs/traffic_1218/data')
    c2 = [np.load(c2_dir / f'{b}.npy', mmap_mode='r') for b in g.g.bank.BOARDS]
    src_bg = [a[:15 * FS] for a in c2] if train else [a[16 * FS:21 * FS] for a in c2]
    n = 5 * FS
    start = 0
    m = n
    temp = float(rng.uniform(10.0, 50.0))
    rh = float(rng.uniform(15.0, 95.0))
    if train and i % 3 == 1:
        bed = _resample_plates(src_bg, float(rng.uniform(0.86, 1.16)), n, rng)
    else:
        pos = int(rng.integers(0, max(1, min(map(len, src_bg)) - n + 1)))
        bed = [a[pos:pos + n].astype('f') for a in src_bg]

    def render(mono):
        return [g.render(mono, rng, temp) for _ in bed]

    def add(mono, db):
        src = render(mono)
        gain = _rms(bed) / _rms(src) * (10.0 ** (db / 20.0))
        for a, b in zip(bed, src):
            a += b * gain

    # Mix 50% pure bare check_2 roadside, 50% check_2 + extra vehicle/speech/urban
    if i % 2 == 1:
        if rng.random() < 0.55:
            vk = str(rng.choice(['car', 'motorcycle', 'scooter', 'auto_rickshaw']))
            yv = (g.lengthen(g.g.small_motor(rng, vk, not train)[0], n)
                  if vk in ('motorcycle', 'scooter', 'auto_rickshaw')
                  else g.g.vehicle(n, rng, vk, g.g.speed(temp), not train)[0])
            add(yv, float(rng.uniform(-4.0, 9.0)))
        if rng.random() < 0.45:
            sp, _ = NBANK.sample_speech(split, n, rng, n_speakers=int(rng.choice([1, 2])))
            add(sp, float(rng.uniform(-4.0, 8.0)))

    src = g.g.tuned(m, rng, not train)[0]
    plates = render(src)
    dist = int(rng.choice([50, 100, 200, 300]))
    atten = [g.travel(x, dist, temp, rh) for x in plates]
    levels = [float(rng.uniform(-14.0, -7.0)), float(rng.uniform(-4.0, 4.0))] if train else [-10.0, 0.0]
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
    meta = dict(seed=seed, suite='site_bg', start=start, temperature=temp, rh=rh, path_m=dist, levels=levels)
    tmp = target.with_suffix('.tmp')
    with tmp.open('wb') as stream:
        np.savez(stream, z=z, x=np.stack(xs), lr=np.stack(lrs), meta=json.dumps(meta))
    tmp.replace(target)


def _run_job(job):
    kind, split, i = job
    if kind == 'range500':
        _make_range500_test(i)
    elif kind == 'site':
        _make_site_tv(split, i)
    else:
        _make_far500_tv(split, i)


def main():
    for part in ('range500', 'far500', 'site'):
        (V9 / 'paired' / part).mkdir(parents=True, exist_ok=True)
    g.prepare()
    jobs = [('range500', 'test', i) for i in range(240)]
    jobs += [('far500', 'train', i) for i in range(600)]
    jobs += [('far500', 'val', i) for i in range(240)]
    jobs += [('site', 'train', i) for i in range(120)]
    jobs += [('site', 'val', i) for i in range(16)]
    n_workers = int(os.getenv('SKY_JOBS', '28'))
    t0 = time.monotonic()
    print(f'Generating {len(jobs)} 500m & site sequence groups with {n_workers} workers...', flush=True)
    with ProcessPoolExecutor(n_workers, mp_context=mp.get_context('fork'), initializer=_init_worker) as pool:
        futs = [pool.submit(_run_job, j) for j in jobs]
        for done, fut in enumerate(as_completed(futs), 1):
            fut.result()
            if done % 100 == 0 or done == len(jobs):
                print(f'  500m scenes {done}/{len(jobs)} ({time.monotonic()-t0:.1f}s)', flush=True)
    print(f'DONE 500 m sequence generation in {time.monotonic()-t0:.1f}s!', flush=True)


if __name__ == '__main__':
    main()
