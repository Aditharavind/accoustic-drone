"""Generate & score 4 strictly held-out real-world noisy environment stress suites (400 matched groups).

Suites (ALL strictly held-out test sources — zero overlap with train or val!):
  1. speech_crowd (100): Real LibriSpeech test speakers (1 talker or 2-5 speaker crowd chatter) + outdoor bed
  2. urban_real   (100): Real UrbanSound8K fold 9-10 street/engine/siren/children/music/drill + ESC-50 fold 5
  3. bikes_cars   (100): Hard revving motorcycles, scooters (combustion & electric), auto-rickshaws, cars,
                         buses, trucks — frequently 2 overlapping vehicles simultaneously
  4. noisy_chaos  (100): EVERYTHING AT ONCE — car/bus/truck + motorcycle/scooter + 2-4 real people talking
                         + real UrbanSound8K street clip + ambient bed!

Each group has 3 matched 5s or 7s sequences:
  variant 0: noisy environment ONLY (no drone -> measures real-world false alerts!)
  variant 1: same noisy environment + faint drone (-10 dB)
  variant 2: same noisy environment + drone (0 dB)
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
from noisy_bank import NoisyWorldBank
import train_v85 as tv
from train_hybrid import measure

ROOT = Path('runs/sky8v2')
OUT = ROOT / 'stress_world'
LR_DIR = ROOT / 'lr85' / 'model'
FS = 16000
SUITES = ('speech_crowd', 'urban_real', 'bikes_cars', 'noisy_chaos')
N_PER_SUITE = 100


def _init_worker():
    global LR_MODEL, NBANK
    torch.set_num_threads(1)
    LR_MODEL = LRModel(LR_DIR)
    NBANK = NoisyWorldBank()
    g.init()


def _score_variant(plates):
    feats, hrs, brs = bpf.extract_sequence(plates)
    with torch.inference_mode():
        h = torch.from_numpy(np.ascontiguousarray(hrs, dtype=np.float32))
        b = torch.from_numpy(np.ascontiguousarray(brs, dtype=np.float32))
        lr = LR_MODEL.model(h, b).numpy().astype(np.float32)
    assert np.isfinite(feats).all() and np.isfinite(lr).all()
    return feats, lr


def _rms(plates):
    return max(1e-6, float(np.mean([g.g.bank.rms(x.astype('f', copy=False)) ** 2 for x in plates]) ** 0.5))


def _make_and_score(job):
    suite, i = job
    target = OUT / f'{suite}_{i:04d}.npz'
    if target.is_file():
        return
    seed = 62000000 + 10000 * SUITES.index(suite) + i
    rng = np.random.default_rng(seed)

    # Start from a clean held-out outdoor ambient bed (without random generator)
    n = (7 if i % 2 else 5) * FS
    start = 3 if i % 2 else 0
    m = n - start * FS
    temp = float(rng.uniform(10.0, 50.0))
    rh = float(rng.uniform(15.0, 95.0))
    bg_ids, _, esc_ids = g.g.splits['test']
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

    tags = []
    if suite == 'speech_crowd':
        sp, nspk = NBANK.sample_speech('test', n, rng)
        add(sp, float(rng.uniform(2.0, 16.0)))
        tags.append(f'spk={nspk}')
        if rng.random() < 0.4:
            y = g.g.bank.bank[int(rng.choice(esc_ids))]
            add(g.lengthen(y, n), float(rng.uniform(-6.0, 6.0)))

    elif suite == 'urban_real':
        u1, cl1 = NBANK.sample_urban('test', n, rng)
        if u1 is not None:
            add(u1, float(rng.uniform(2.0, 16.0)))
            tags.append(cl1)
        if rng.random() < 0.55:
            u2, cl2 = NBANK.sample_urban('test', n, rng)
            if u2 is not None:
                add(u2, float(rng.uniform(-2.0, 12.0)))
                tags.append(cl2)
        if rng.random() < 0.5:
            y = g.g.bank.bank[int(rng.choice(esc_ids))]
            add(g.lengthen(y, n), float(rng.uniform(-4.0, 10.0)))

    elif suite == 'bikes_cars':
        # Hard two-wheelers + cars (65% have TWO overlapping vehicles simultaneously!)
        v1 = str(rng.choice(['motorcycle', 'scooter', 'auto_rickshaw', 'car', 'truck', 'bus'],
                            p=[0.28, 0.24, 0.18, 0.14, 0.08, 0.08]))
        if v1 in ('motorcycle', 'scooter', 'auto_rickshaw'):
            y1 = g.lengthen(g.g.small_motor(rng, v1, True)[0], n)
        else:
            y1 = g.g.vehicle(n, rng, v1, g.g.speed(temp), True)[0]
        add(y1, float(rng.uniform(3.0, 17.0)))
        tags.append(v1)
        if rng.random() < 0.65:
            v2 = str(rng.choice(['car', 'motorcycle', 'scooter', 'auto_rickshaw', 'bus', 'truck']))
            if v2 in ('motorcycle', 'scooter', 'auto_rickshaw'):
                y2 = g.lengthen(g.g.small_motor(rng, v2, True)[0], n)
            else:
                y2 = g.g.vehicle(n, rng, v2, g.g.speed(temp), True)[0]
            add(y2, float(rng.uniform(-2.0, 13.0)))
            tags.append(v2)

    elif suite == 'noisy_chaos':
        # Simultaneous car/bus + motorcycle/scooter + 2-4 people talking + real urban street sound!
        car_kind = str(rng.choice(['car', 'bus', 'truck']))
        add(g.g.vehicle(n, rng, car_kind, g.g.speed(temp), True)[0], float(rng.uniform(0.0, 13.0)))
        bike_kind = str(rng.choice(['motorcycle', 'scooter', 'auto_rickshaw']))
        add(g.lengthen(g.g.small_motor(rng, bike_kind, True)[0], n), float(rng.uniform(0.0, 13.0)))
        sp, nspk = NBANK.sample_speech('test', n, rng, n_speakers=int(rng.choice([2, 3, 4])))
        add(sp, float(rng.uniform(0.0, 13.0)))
        u1, cl1 = NBANK.sample_urban('test', n, rng)
        if u1 is not None:
            add(u1, float(rng.uniform(-2.0, 10.0)))
        tags.extend([car_kind, bike_kind, f'spk={nspk}', cl1])

    # Add held-out public drone at -10 dB and 0 dB relative to the FULL noisy environment!
    wave = g.pub[(i // 4) % 24]
    offset = int(rng.uniform(0.08, 0.92) * (len(wave) - m))
    plates = render(wave[offset:offset + m])
    dist = int(rng.choice([50, 100, 150, 200, 300]))
    atten = [g.travel(x, dist, temp, rh) for x in plates]
    levels = [-10, 0]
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
    meta = dict(seed=seed, suite=suite, start=start, temperature=temp, rh=rh,
                path_m=dist, levels=levels, tags=tags)
    tmp = target.with_suffix('.tmp')
    with tmp.open('wb') as stream:
        np.savez(stream, z=z, x=x, lr=lr, meta=json.dumps(meta))
    tmp.replace(target)


def evaluate_current(model_json='runs/sky8v2/v85/bpf.json', label='v8.5'):
    cfg = json.loads(Path(model_json).read_text())
    rt = tv.RotorModel(cfg)
    print(f'\n=== REAL-WORLD NOISY ENVIRONMENT STRESS AUDIT ({label}) ===', flush=True)
    print(f"{'Suite':16s} | {'Ref (FP/wk/st)':16s} | {'Hybrid (FP/wk/st)':18s} | {label+' (FP/wk/st)':18s}", flush=True)
    summary = {}
    for suite in SUITES:
        files = sorted(OUT.glob(f'{suite}_*.npz'))
        rows = []
        for p in files:
            with np.load(p, allow_pickle=False) as d:
                rows.append((d['z'], d['x'], d['lr'], json.loads(str(d['meta']))))
        built = tv.build_group_joints(rows)
        b_h, h_h, v_h = [], [], []
        for z, x, lr, m, ok, lin, hy, after, joints in built:
            base = z[..., 3] > 0
            vh = []
            for v in range(3):
                _, pred, _ = tv.replay_live(cfg, rt, z[v], x[v], lr[v])
                vh.append(bool((pred & after[v]).any()))
            b_h.append((base & after).any(1))
            h_h.append((hy & after).any(1))
            v_h.append(vh)
        mr = measure(np.array(b_h, dtype=bool))
        mh = measure(np.array(h_h, dtype=bool))
        mv = measure(np.array(v_h, dtype=bool))
        summary[suite] = dict(ref=mr, hybrid=mh, model=mv)
        print(f"{suite:16s} | {mr['control']:2d} / {mr['weak']:2d} / {mr['equal']:2d}      | "
              f"{mh['control']:2d} / {mh['weak']:2d} / {mh['equal']:2d}        | "
              f"{mv['control']:2d} / {mv['weak']:2d} / {mv['equal']:2d}", flush=True)
    return summary


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    g.prepare()
    nb = NoisyWorldBank()
    print('Speech files per split:', {k: len(v) for k, v in nb.speech.items()}, flush=True)
    print('UrbanSound8K clips per split:', {k: len(v) for k, v in nb.urban.items()}, flush=True)
    jobs = [(s, i) for s in SUITES for i in range(N_PER_SUITE)]
    n_workers = int(os.getenv('SKY_JOBS', '24'))
    t0 = time.monotonic()
    with ProcessPoolExecutor(n_workers, mp_context=mp.get_context('fork'), initializer=_init_worker) as pool:
        futs = [pool.submit(_make_and_score, j) for j in jobs]
        for done, fut in enumerate(as_completed(futs), 1):
            fut.result()
            if done % 50 == 0 or done == len(jobs):
                print(f'  stress_world {done}/{len(jobs)} ({time.monotonic()-t0:.1f}s)', flush=True)
    evaluate_current()


if __name__ == '__main__':
    main()
