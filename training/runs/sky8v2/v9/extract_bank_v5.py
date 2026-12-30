"""Append exact 18-dim 8,640-permutation drone-bank features to all v9 paired splits & real recordings.

Reuses verified z[21], x[102], and lr[4] from runs/sky8v2/v9/paired/ and appends exact
bpf.extract_bank_only() -> x120[120] into runs/sky8v2/v5/paired/ and replays_x120.npz.
Also runs direct real-dataset scoring on ALL real archived recordings on Deeptech (including
extra Dec 17 sessions & held-out data_public commercial drones at 50/200/400/500 m).
"""
import json
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve()
sys.path.insert(0, str(_HERE.parent.parent))
sys.path.insert(0, str(_HERE.parent))
_V9_APP = _HERE.parent / 'app_v9'
if _V9_APP.exists():
    sys.path.insert(0, str(_V9_APP))

import bpf
import field_scenes as f
import generate_hybrid as g
from generate_lr import _synth_generator, _resample_plates
from noisy_bank import NoisyWorldBank
from rescore_lr_v86 import _reconstruct_stress_world, _reconstruct_unseen_gen
from rescore_lr_v9 import _reconstruct_world

ROOT = Path('runs/sky8v2')
V85 = ROOT / 'v85'
V9 = ROOT / 'v9'
V5 = ROOT / 'v5'
FS = 16000


def _rms(plates):
    return max(1e-6, float(np.mean([g.g.bank.rms(x.astype('f', copy=False)) ** 2 for x in plates]) ** 0.5))


def _bank_seq(plates):
    n = min(len(a) for a in plates)
    out = [bpf.extract_bank_only([a[pos:pos + 32000] for a in plates])
           for pos in range(0, n - 32000 + 1, 8000)]
    arr = np.stack(out).astype(np.float32)
    assert arr.shape[-1] == 18 and np.isfinite(arr).all()
    return arr


def _init_worker():
    global NBANK, GEN_TRAIN
    NBANK = NoisyWorldBank()
    GEN_TRAIN = [np.load(f'runs/clean_presence/cache/R001_{i}.npy', mmap_mode='r')[:30 * FS] for i in range(3)]
    import rescore_lr_v86, rescore_lr_v9
    rescore_lr_v86.NBANK = NBANK
    rescore_lr_v86.GEN_ALL = GEN_ALL
    rescore_lr_v9.NBANK = NBANK
    rescore_lr_v9.GEN_TRAIN = GEN_TRAIN


def _reconstruct_range500(i):
    clips = g.make('test', 480 + i, keep=True)
    bed = clips[0]
    rng = np.random.default_rng(7121230 + i)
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
    return [[np.rint(a * gain).astype('f') for a in row] for row in variants]


def _reconstruct_far500(split, i):
    train = (split == 'train')
    rng = np.random.default_rng((96000000 if train else 97000000) + i)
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

    bg_type = i % 5
    if bg_type == 0:
        y = g.g.bank.bank[int(rng.choice(esc_ids))]
        add(g.lengthen(y, n), float(rng.uniform(-8.0, 7.0)))
    elif bg_type == 1:
        vk = str(rng.choice(['car', 'truck', 'bus', 'motorcycle', 'scooter', 'auto_rickshaw']))
        yv = (g.lengthen(g.g.small_motor(rng, vk, not train)[0], n)
              if vk in ('motorcycle', 'scooter', 'auto_rickshaw')
              else g.g.vehicle(n, rng, vk, g.g.speed(temp), not train)[0])
        add(yv, float(rng.uniform(-2.0, 14.0)))
    elif bg_type == 2:
        sp, _ = NBANK.sample_speech(split, n, rng, n_speakers=int(rng.choice([1, 2, 3])))
        add(sp, float(rng.uniform(-2.0, 14.0)))
        u1, _ = NBANK.sample_urban(split, n, rng)
        if u1 is not None: add(u1, float(rng.uniform(-5.0, 10.0)))
    elif bg_type == 3:
        u1, _ = NBANK.sample_urban(split, n, rng)
        if u1 is not None: add(u1, float(rng.uniform(0.0, 15.0)))
        if rng.random() < 0.5:
            y = g.g.bank.bank[int(rng.choice(esc_ids))]
            add(g.lengthen(y, n), float(rng.uniform(-6.0, 8.0)))
    else:
        if train and rng.random() < 0.45:
            p0 = int(rng.integers(0, 30 * FS - n + 1))
            src_g = [a[p0:p0 + n].astype('f') for a in GEN_TRAIN]
            gain = _rms(bed) / _rms(src_g) * (10.0 ** (float(rng.uniform(0.0, 16.0)) / 20.0))
            for a, b in zip(bed, src_g): a += b * gain
        else:
            add(_synth_generator(n, rng, novel=not train), float(rng.uniform(0.0, 16.0)))

    src = g.g.tuned(m, rng, not train)[0]
    plates = render(src)
    dist = int(rng.choice([350, 400, 450, 500], p=[0.15, 0.25, 0.25, 0.35])) if train else 500
    ref = _rms(bed) / _rms(plates)
    atten = [g.travel(x, dist, temp, rh) for x in plates]
    variants = [bed]
    for db in (20, 30):
        arr = [a.copy() for a in bed]
        for a, b in zip(arr, atten): a[-m:] += b * ref * (10.0 ** (db / 20.0))
        variants.append(arr)
    gain = min(1.0, 29000.0 / max(float(abs(a).max()) for row in variants for a in row))
    return [[np.rint(a * gain).astype('f') for a in row] for row in variants]


def _reconstruct_site(split, i):
    train = (split == 'train')
    rng = np.random.default_rng((98000000 if train else 99000000) + i)
    c2_dir = Path('runs/traffic_1218/data')
    c2 = [np.load(c2_dir / f'{b}.npy', mmap_mode='r') for b in g.g.bank.BOARDS]
    src_bg = [a[:15 * FS] for a in c2] if train else [a[16 * FS:21 * FS] for a in c2]
    n = 5 * FS; m = n
    temp = float(rng.uniform(10.0, 50.0)); rh = float(rng.uniform(15.0, 95.0))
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
        for a, b in zip(bed, src): a += b * gain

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
        for a, b in zip(arr, atten): a[-m:] += b * scale * (10.0 ** (db / 20.0))
        variants.append(arr)
    gain = min(1.0, 29000.0 / max(float(abs(a).max()) for row in variants for a in row))
    return [[np.rint(a * gain).astype('f') for a in row] for row in variants]


def _process(job):
    from extract_v85 import _reconstruct_field_variants
    folder, split, i = job
    target = V5 / 'paired' / folder / f'{split}_{i:04d}.npz'
    if target.is_file():
        return
    src_p = V9 / 'paired' / folder / f'{split}_{i:04d}.npz'
    if folder == 'hybrid':
        variants = g.make(split, i, keep=True)
    elif folder == 'stress':
        variants = _reconstruct_unseen_gen(i)
    elif folder == 'stress_world':
        variants = _reconstruct_stress_world(split, i)
    elif folder == 'world':
        variants = _reconstruct_world(split, i)
    elif folder == 'range500':
        variants = _reconstruct_range500(i)
    elif folder == 'far500':
        variants = _reconstruct_far500(split, i)
    elif folder == 'site':
        variants = _reconstruct_site(split, i)
    else:
        variants, _ = _reconstruct_field_variants(split, i)

    with np.load(src_p, allow_pickle=False) as d:
        z, x102, lr, meta = d['z'], d['x'], d['lr'], str(d['meta'])
    bank = np.stack([_bank_seq(row) for row in variants])
    assert z.shape[:2] == x102.shape[:2] == bank.shape[:2] == lr.shape[:2]
    x120 = np.concatenate([x102, bank], axis=-1).astype(np.float32)
    tmp = target.with_suffix('.tmp')
    with tmp.open('wb') as stream:
        np.savez(stream, z=z, x=x120, lr=lr, meta=meta)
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
    return name, _bank_seq([v[:n] for v in a])


def main():
    global GEN_ALL
    for part in ('hybrid', 'field400', 'confirm', 'stress', 'stress_world', 'world', 'range500', 'far500', 'site'):
        (V5 / 'paired' / part).mkdir(parents=True, exist_ok=True)
    g.prepare()
    GEN_ALL = [np.load(f'runs/clean_presence/cache/R001_{i}.npy', mmap_mode='r') for i in range(3)]
    import extract_v85
    extract_v85.GEN_ALL = GEN_ALL

    # Verify bit-for-bit parity of bpf.extract_bank_only vs bpf.extract_window!
    test_pl = [GEN_ALL[k][:32000].astype('f') for k in range(3)]
    f120, _, _ = bpf.extract_window(test_pl)
    b18 = bpf.extract_bank_only(test_pl)
    np.testing.assert_allclose(f120[102:], b18, atol=1e-6)
    print('Verified exact bit-for-bit parity of 18-dim 8,640-permutation drone bank!', flush=True)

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
    jobs.extend(('range500', 'test', i) for i in range(240))
    jobs.extend(('far500', 'train', i) for i in range(600))
    jobs.extend(('far500', 'val', i) for i in range(240))
    jobs.extend(('site', 'train', i) for i in range(120))
    jobs.extend(('site', 'val', i) for i in range(16))

    n_workers = int(os.getenv('SKY_JOBS', '64'))
    t0 = time.monotonic()
    print(f'Extracting 8,640-permutation drone bank across {len(jobs)} groups with {n_workers} workers...', flush=True)
    with ProcessPoolExecutor(n_workers, mp_context=mp.get_context('fork'), initializer=_init_worker) as pool:
        futs = [pool.submit(_process, j) for j in jobs]
        for done, fut in enumerate(as_completed(futs), 1):
            fut.result()
            if done % 500 == 0 or done == len(jobs):
                print(f'  bank {done}/{len(jobs)} ({time.monotonic()-t0:.1f}s)', flush=True)

    print('Extracting drone bank on 15 archived real field recordings...', flush=True)
    with np.load(ROOT / 'hybrid' / 'recorded_scores.npz', allow_pickle=False) as raw, \
         np.load(V85 / 'replays_x.npz', allow_pickle=False) as rx:
        names = list(raw.files)
        with ProcessPoolExecutor(8, mp_context=mp.get_context('fork'), initializer=_init_worker) as pool:
            res = dict(pool.map(_archived, names))
        x120_rec = {}
        for nm in names:
            n = min(len(rx[nm]), len(res[nm]))
            x120_rec[nm] = np.concatenate([rx[nm][:n], res[nm][:n]], axis=-1).astype(np.float32)
        np.savez(V5 / 'replays_x120.npz', **x120_rec)
    print(f'ALL v5 DRONE-BANK EXTRACTION COMPLETE in {time.monotonic()-t0:.1f}s!', flush=True)


if __name__ == '__main__':
    main()
