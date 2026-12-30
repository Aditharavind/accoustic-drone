"""Extract v8.5 multi-resolution BPF (102-dim) + LRNet (2-dim) features aligned with existing z scores.

Covers:
  - All 4,320 matched groups across hybrid (1200/400/480), field400 (1200/320/240/240), confirm (120/120)
  - All 15 archived real field recordings (R001, R004/008/009/010/012, 20261207_line__*, check_2)
  - 120 brand-new unseen-generator-frequency stress groups (50/60/25/30/33.3/45 Hz & pitch-shifted R001b)
    with full Reference + Hybrid + Field + BPF + LRNet scoring for strict out-of-distribution testing!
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
import field_scenes as f
import generate_hybrid as g
from generate_lr import _synth_generator, _resample_plates

ROOT = Path('runs/sky8v2')
OUT = ROOT / 'v85'
LR_DIR = ROOT / 'lr85' / 'model'
FS = 16000


def _score_variant(plates):
    """Run extract_sequence + batched LRNet CPU inference on one variant's 3 plates."""
    feats, hrs, brs = bpf.extract_sequence(plates)
    with torch.inference_mode():
        h = torch.from_numpy(np.ascontiguousarray(hrs, dtype=np.float32))
        b = torch.from_numpy(np.ascontiguousarray(brs, dtype=np.float32))
        lr = LR_MODEL.model(h, b).numpy().astype(np.float32)
    assert np.isfinite(feats).all() and np.isfinite(lr).all()
    return feats, lr


def _init_worker(with_detector=False):
    global LR_MODEL
    torch.set_num_threads(1)
    LR_MODEL = LRModel(LR_DIR)
    if with_detector:
        g.init()


def _reconstruct_field_variants(split, i):
    """Exact deterministic reconstruction of field_scenes.scene((split, i)) audio variants."""
    seed = 38000000 + 10000 * list(f.SIZES).index(split) + i
    rng = np.random.default_rng(seed)
    test = split in ('generator', 'range400')
    bed = g.make('test' if test else split, 4000 + i, keep=True)[0]
    n = len(bed[0])
    start = 0 if n == 5 * FS else 3
    m = n - start * FS
    temp = float(rng.uniform(10, 50))
    rh = float(rng.uniform(15, 95))

    def rms(plates):
        return max(1e-6, np.mean([g.g.bank.rms(x.astype('f', copy=False)) ** 2 for x in plates]) ** 0.5)

    def render(x):
        return [g.render(x, rng, temp) for _ in bed]

    def add(a, b, db):
        gain = rms(a) / rms(b) * 10 ** (db / 20)
        for x, y in zip(a, b):
            x += y * gain

    if split == 'generator' or (split == 'train' and i % 3 == 0):
        pos = int(rng.integers(33 * FS if test else 0, (min(map(len, GEN_ALL)) if test else 30 * FS) - n))
        add(bed, [x[pos:pos + n].astype('f') for x in GEN_ALL], rng.uniform(0, 19))
    elif split != 'range400':
        engine = g.lengthen(g.g.stationary_motor(rng, split != 'train'), n)
        add(bed, render(engine), rng.uniform(0, 20))

    if test:
        wave = g.pub[(i // 10) % 24]
        offset = int(rng.uniform(0.08, 0.92) * (len(wave) - m))
        src = wave[offset:offset + m]
    else:
        src = g.g.tuned(m, rng, split != 'train')[0]
    plates = render(src)
    dist = 400 if split == 'range400' else int(rng.choice([50, 100, 200, 300, 400]))
    ref = rms(bed) / rms(plates)
    atten = [g.travel(x, dist, temp, rh) for x in plates]
    fixed = split == 'range400' or (split == 'train' and i % 4 == 0)
    levels = [20, 30] if fixed else [-10, 0]
    scale = ref if fixed else rms(bed) / rms(atten)
    variants = [bed]
    for db in levels:
        arr = [a.copy() for a in bed]
        for a, b in zip(arr, atten):
            a[-m:] += b * scale * 10 ** (db / 20)
        variants.append(arr)
    gain = min(1.0, 29000.0 / max(float(abs(a).max()) for row in variants for a in row))
    assert np.isfinite(gain) and gain > 0
    scaled = [[np.rint(a * gain).astype('f') for a in row] for row in variants]
    meta = dict(seed=seed, start=start, temperature=temp, rh=rh, path_m=dist, levels=levels, fixed_source=fixed)
    return scaled, meta


def _process_existing(job):
    folder, split, i = job
    target = OUT / 'paired' / folder / f'{split}_{i:04d}.npz'
    if target.is_file():
        return
    src_z = ROOT / ('field400/confirm' if folder == 'confirm' else folder) / f'{split}_{i:04d}.npz'
    with np.load(src_z, allow_pickle=False) as dz:
        z = dz['z']
        meta = json.loads(str(dz['meta']))

    if folder == 'hybrid':
        variants = g.make(split, i, keep=True)
    else:
        variants, check_meta = _reconstruct_field_variants(split, i)
        assert check_meta == meta, (check_meta, meta)

    xs, lrs = [], []
    for row in variants:
        xf, lr = _score_variant(row)
        xs.append(xf); lrs.append(lr)
    x = np.stack(xs)
    lr = np.stack(lrs)
    assert z.shape[:2] == x.shape[:2] == lr.shape[:2], (z.shape, x.shape, lr.shape)
    tmp = target.with_suffix('.tmp')
    with tmp.open('wb') as stream:
        np.savez(stream, z=z, x=x, lr=lr, meta=json.dumps(meta))
    tmp.replace(target)


def _process_unseen_gen(i):
    """Out-of-distribution unseen-generator stress test (120 groups): 50/60/25/30/33.3/45 Hz & pitch-shifted R001b."""
    target = OUT / 'paired' / 'stress' / f'unseen_gen_{i:04d}.npz'
    if target.is_file():
        return
    seed = 51000000 + i
    rng = np.random.default_rng(seed)
    bed = g.make('test', 6000 + i, keep=True)[0]
    n = len(bed[0])
    start = 0 if n == 5 * FS else 3
    m = n - start * FS
    temp = float(rng.uniform(10, 50))
    rh = float(rng.uniform(15, 95))

    def rms(plates):
        return max(1e-6, np.mean([g.g.bank.rms(x.astype('f', copy=False)) ** 2 for x in plates]) ** 0.5)

    def render(x):
        return [g.render(x, rng, temp) for _ in bed]

    def add(a, b, db):
        gain = rms(a) / rms(b) * 10 ** (db / 20)
        for x, y in zip(a, b):
            x += y * gain

    # Half unseen synthetic 50/60/25/30/33.3/45 Hz generators, half strongly pitch-shifted R001b (33..65s)!
    if i % 2 == 0:
        gen_wave = _synth_generator(n, rng, novel=True)
        add(bed, render(gen_wave), float(rng.uniform(0.0, 19.0)))
        gen_kind = 'unseen_synth'
    else:
        r001b = [x[33 * FS:] for x in GEN_ALL]
        rate = float(rng.choice([0.65, 0.78, 1.35, 1.65, 2.05, 2.40]))
        add(bed, _resample_plates(r001b, rate, n, rng), float(rng.uniform(0.0, 19.0)))
        gen_kind = f'r001b_x{rate}'

    wave = g.pub[(i // 5) % 24]
    offset = int(rng.uniform(0.08, 0.92) * (len(wave) - m))
    plates = render(wave[offset:offset + m])
    dist = int(rng.choice([50, 100, 200, 300, 400]))
    atten = [g.travel(x, dist, temp, rh) for x in plates]
    levels = [-10, 0]
    scale = rms(bed) / rms(atten)
    variants = [bed]
    for db in levels:
        arr = [a.copy() for a in bed]
        for a, b in zip(arr, atten):
            a[-m:] += b * scale * 10 ** (db / 20)
        variants.append(arr)
    gain = min(1.0, 29000.0 / max(float(abs(a).max()) for row in variants for a in row))
    scaled = [[np.rint(a * gain).astype('f') for a in row] for row in variants]
    z = np.stack([g.seq(row) for row in scaled])
    xs, lrs = [], []
    for row in scaled:
        xf, lr = _score_variant(row)
        xs.append(xf); lrs.append(lr)
    x = np.stack(xs); lr = np.stack(lrs)
    meta = dict(seed=seed, start=start, temperature=temp, rh=rh, path_m=dist,
                levels=levels, fixed_source=False, gen_kind=gen_kind)
    tmp = target.with_suffix('.tmp')
    with tmp.open('wb') as stream:
        np.savez(stream, z=z, x=x, lr=lr, meta=json.dumps(meta))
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
    xf, lr = _score_variant([v[:n] for v in a])
    return name, xf, lr


def main():
    global GEN_ALL
    for part in ('hybrid', 'field400', 'confirm', 'stress'):
        (OUT / 'paired' / part).mkdir(parents=True, exist_ok=True)
    g.prepare()
    GEN_ALL = [np.load(f'runs/clean_presence/cache/R001_{i}.npy', mmap_mode='r') for i in range(3)]

    jobs = []
    for folder, groups in [('hybrid', g.counts), ('field400', f.SIZES),
                           ('confirm', dict(generator=120, range400=120))]:
        for key, n in groups.items():
            jobs.extend((folder, key, i + (240 if folder == 'confirm' else 0)) for i in range(n))

    n_workers = int(os.getenv('SKY_JOBS', '40'))
    t0 = time.monotonic()
    print(f'Extracting {len(jobs)} existing matched groups with {n_workers} workers...', flush=True)
    with ProcessPoolExecutor(n_workers, mp_context=mp.get_context('fork'),
                             initializer=_init_worker, initargs=(False,)) as pool:
        futs = [pool.submit(_process_existing, j) for j in jobs]
        for done, fut in enumerate(as_completed(futs), 1):
            fut.result()
            if done % 200 == 0 or done == len(jobs):
                print(f'  existing {done}/{len(jobs)} ({time.monotonic()-t0:.1f}s)', flush=True)

    print('Extracting 120 unseen-generator stress groups (with full Reference+Whine+BPF+LRNet)...', flush=True)
    t1 = time.monotonic()
    with ProcessPoolExecutor(min(24, n_workers), mp_context=mp.get_context('fork'),
                             initializer=_init_worker, initargs=(True,)) as pool:
        futs = [pool.submit(_process_unseen_gen, i) for i in range(120)]
        for done, fut in enumerate(as_completed(futs), 1):
            fut.result()
            if done % 30 == 0 or done == 120:
                print(f'  stress {done}/120 ({time.monotonic()-t1:.1f}s)', flush=True)

    print('Extracting 15 archived real field recordings...', flush=True)
    with np.load(ROOT / 'hybrid' / 'recorded_scores.npz', allow_pickle=False) as raw:
        names = list(raw.files)
        raw_lens = {k: len(raw[k]) for k in names}
    with ProcessPoolExecutor(8, mp_context=mp.get_context('fork'),
                             initializer=_init_worker, initargs=(False,)) as pool:
        res = list(pool.map(_archived, names))
    rec_x = {}; rec_lr = {}
    for name, xf, lr in res:
        assert len(xf) == raw_lens[name], (name, len(xf), raw_lens[name])
        rec_x[name] = xf; rec_lr[name] = lr
    np.savez(OUT / 'replays_x.npz', **rec_x)
    np.savez(OUT / 'replays_lr.npz', **rec_lr)
    print(f'ALL EXTRACTION COMPLETE in {time.monotonic()-t0:.1f}s!', flush=True)


if __name__ == '__main__':
    main()
