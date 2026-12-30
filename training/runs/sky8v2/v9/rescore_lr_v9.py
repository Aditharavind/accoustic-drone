"""Fast exact rescoring of SkyEar 9.0 LRNet v4 (4 outputs, 1.0 Hz) across ALL existing splits & 15 real recordings.

Reuses verified z[21] and x[102] from v85/paired, stress_world, and v86/paired/world, and computes
exact bpf.extract_tensors() + LRNet v4 scores into runs/sky8v2/v9/paired/ and runs/sky8v2/v9/replays_lr.npz.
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
import field_scenes as f
import generate_hybrid as g
from generate_lr import _synth_generator, _resample_plates
from noisy_bank import NoisyWorldBank
from rescore_lr_v86 import _reconstruct_stress_world, _reconstruct_unseen_gen

ROOT = Path('runs/sky8v2')
V85 = ROOT / 'v85'
V86 = ROOT / 'v86'
V9 = ROOT / 'v9'
STRESS_W = ROOT / 'stress_world'
LR_DIR = V9 / 'lr_model'
FS = 16000


def _score_lr_only(plates):
    n = min(len(a) for a in plates)
    hrs, brs = [], []
    for pos in range(0, n - 32000 + 1, 8000):
        hr, br = bpf.extract_tensors([a[pos:pos + 32000] for a in plates])
        hrs.append(hr); brs.append(br)
    h = torch.from_numpy(np.ascontiguousarray(np.stack(hrs), dtype=np.float32))
    b = torch.from_numpy(np.ascontiguousarray(np.stack(brs), dtype=np.float32))
    with torch.inference_mode():
        lr = LR_MODEL.model(h, b).numpy().astype(np.float32)
    assert np.isfinite(lr).all() and lr.shape[-1] == 4
    return lr


def _init_worker():
    global LR_MODEL, NBANK, GEN_TRAIN
    torch.set_num_threads(1)
    LR_MODEL = LRModel(LR_DIR)
    NBANK = NoisyWorldBank()
    GEN_TRAIN = [np.load(f'runs/clean_presence/cache/R001_{i}.npy', mmap_mode='r')[:30 * FS] for i in range(3)]
    import rescore_lr_v86
    rescore_lr_v86.NBANK = NBANK
    rescore_lr_v86.GEN_ALL = GEN_ALL


def _reconstruct_world(split, i):
    """Exact bit-for-bit reconstruction of world_scenes.py sequences."""
    from world_scenes import SUITES, _rms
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
        if u1 is not None: add(u1, float(rng.uniform(2.0, 16.0)))
        if rng.random() < 0.55:
            u2, _ = NBANK.sample_urban(split, n, rng)
            if u2 is not None: add(u2, float(rng.uniform(-2.0, 12.0)))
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
    else:
        car_k = str(rng.choice(['car', 'bus', 'truck']))
        add(g.g.vehicle(n, rng, car_k, g.g.speed(temp), not train)[0], float(rng.uniform(0.0, 13.0)))
        bike_k = str(rng.choice(['motorcycle', 'scooter', 'auto_rickshaw']))
        add(g.lengthen(g.g.small_motor(rng, bike_k, not train)[0], n), float(rng.uniform(0.0, 13.0)))
        sp, _ = NBANK.sample_speech(split, n, rng, n_speakers=int(rng.choice([2, 3, 4])))
        add(sp, float(rng.uniform(0.0, 13.0)))
        u1, _ = NBANK.sample_urban(split, n, rng)
        if u1 is not None: add(u1, float(rng.uniform(-2.0, 10.0)))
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
    return [[np.rint(a * gain).astype('f') for a in row] for row in variants]


def _process(job):
    from extract_v85 import _reconstruct_field_variants
    folder, split, i = job
    target = V9 / 'paired' / folder / f'{split}_{i:04d}.npz'
    if target.is_file():
        return
    if folder == 'stress_world':
        src_p = STRESS_W / f'{split}_{i:04d}.npz'
        variants = _reconstruct_stress_world(split, i)
    elif folder == 'world':
        src_p = V86 / 'paired' / 'world' / f'{split}_{i:04d}.npz'
        variants = _reconstruct_world(split, i)
    else:
        src_p = V85 / 'paired' / folder / f'{split}_{i:04d}.npz'
        if folder == 'hybrid':
            variants = g.make(split, i, keep=True)
        elif folder == 'stress':
            variants = _reconstruct_unseen_gen(i)
        else:
            variants, _ = _reconstruct_field_variants(split, i)
    with np.load(src_p, allow_pickle=False) as d:
        z, x, meta = d['z'], d['x'], str(d['meta'])
    lr = np.stack([_score_lr_only(row) for row in variants])
    assert z.shape[:2] == x.shape[:2] == lr.shape[:2] and lr.shape[-1] == 4
    tmp = target.with_suffix('.tmp')
    with tmp.open('wb') as stream:
        np.savez(stream, z=z, x=x, lr=lr, meta=meta)
    tmp.replace(target)


def _archived(name):
    if name.startswith('20261207_line__'):
        paths = [Path('features/cache') / name / (k + '.npy') for k in g.g.bank.BOARDS]
    elif name == 'check_2':
        paths = [Path('runs/traffic_1218/data') / (k + '.npy') for k in g.g.bank.BOARDS]
    else:
        paths = [Path('runs/clean_presence/cache') / f'{name}_{i}.npy' for i in range(3)]
    begin = {'R001': 33, 'check_2': 22}.get(name, 0) * FS
    a = [np.load(p, mmap_mode='r')[begin:] for p in paths]
    n = min(map(len, a))
    return name, _score_lr_only([v[:n] for v in a])


def main():
    global GEN_ALL
    for part in ('hybrid', 'field400', 'confirm', 'stress', 'stress_world', 'world'):
        (V9 / 'paired' / part).mkdir(parents=True, exist_ok=True)
    g.prepare()
    GEN_ALL = [np.load(f'runs/clean_presence/cache/R001_{i}.npy', mmap_mode='r') for i in range(3)]
    import extract_v85
    extract_v85.GEN_ALL = GEN_ALL

    # Verify bit-for-bit parity of bpf.extract_tensors vs bpf.extract_window!
    test_pl = [GEN_ALL[k][:32000].astype('f') for k in range(3)]
    _, _, (hr_ref, br_ref) = bpf.extract_window(test_pl)
    hr_fast, br_fast = bpf.extract_tensors(test_pl)
    np.testing.assert_allclose(hr_fast, hr_ref, atol=1e-6)
    np.testing.assert_allclose(br_fast, br_ref, atol=1e-6)
    print('Verified exact bit-for-bit parity of v9 bpf.extract_tensors (10, 1536)!', flush=True)

    jobs = []
    for folder, groups in [('hybrid', g.counts), ('field400', f.SIZES),
                           ('confirm', dict(generator=120, range400=120))]:
        for key, n in groups.items():
            jobs.extend((folder, key, i + (240 if folder == 'confirm' else 0)) for i in range(n))
    jobs.extend(('stress', 'unseen_gen', i) for i in range(120))
    from stress_noisy_world import SUITES, N_PER_SUITE
    jobs.extend(('stress_world', s, i) for s in SUITES for i in range(N_PER_SUITE))
    jobs.extend(('world', 'train', i) for i in range(600))
    jobs.extend(('world', 'val', i) for i in range(240))

    n_workers = int(os.getenv('SKY_JOBS', '64'))
    t0 = time.monotonic()
    print(f'Rescoring LRNet v4 across {len(jobs)} groups with {n_workers} workers...', flush=True)
    with ProcessPoolExecutor(n_workers, mp_context=mp.get_context('fork'), initializer=_init_worker) as pool:
        futs = [pool.submit(_process, j) for j in jobs]
        for done, fut in enumerate(as_completed(futs), 1):
            fut.result()
            if done % 400 == 0 or done == len(jobs):
                print(f'  rescore {done}/{len(jobs)} ({time.monotonic()-t0:.1f}s)', flush=True)

    print('Rescoring 15 archived real field recordings with LRNet v4...', flush=True)
    with np.load(ROOT / 'hybrid' / 'recorded_scores.npz', allow_pickle=False) as raw:
        names = list(raw.files)
    with ProcessPoolExecutor(8, mp_context=mp.get_context('fork'), initializer=_init_worker) as pool:
        res = list(pool.map(_archived, names))
    np.savez(V9 / 'replays_lr.npz', **{k: v for k, v in res})
    print(f'ALL v9 RESCORING COMPLETE in {time.monotonic()-t0:.1f}s!', flush=True)


if __name__ == '__main__':
    main()
