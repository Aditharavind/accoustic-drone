"""Generate 100% source-disjoint matched triples for training LRNet on 400m and generator scenes.

Every triple shares the identical background bed (including any vehicle, phone, construction,
or generator interference):
  variant 0: background only (y_drone = 0)
  variant 1: background + faint / distant drone (y_drone = 1)
  variant 2: background + moderate / stronger drone (y_drone = 1)

Generator interference is strictly split:
  - train: R001a (0..30s only), pitch-shifted R001a (0.55x..2.60x), synthetic 14-72 Hz
           multi-cylinder generators, and stationary_motor
  - val:   novel synthetic 14-72 Hz generators and novel stationary_motor (zero R001 overlap)
Test recordings (data_public, R001b, R004/R008/R009/R010/R012, 20261207_line__*, check_2 test)
are never touched.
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

FS = 16000
N = 32000  # 2.0 s window
OUT = Path('runs/sky8v2/lr85/data')
SHARDS = {'train': 450, 'val': 50}  # 80 triples/shard -> 36,000 train + 4,000 val triples
PER_SHARD = 80


def _synth_generator(n, rng, novel=False):
    """Realistic multi-cylinder diesel/petrol/AC generator with razor-sharp governor lock."""
    t = np.arange(n, dtype=np.float64) / FS
    # Typical engine/genset firing rates: 15-72 Hz (900-4320 RPM, 50/60 Hz mains, 2/4-stroke)
    if novel:
        choices = [16.67, 22.5, 25.0, 27.8, 30.0, 33.3, 37.5, 45.0, 50.0, 60.0]
        f0 = float(rng.choice(choices)) * float(rng.uniform(0.96, 1.04))
    else:
        f0 = float(rng.uniform(14.5, 72.0))
    # Very tight governor micro-drift (<0.05 Hz over 2 s)
    drift = float(rng.uniform(-0.04, 0.04)) * np.sin(2.0 * np.pi * float(rng.uniform(0.1, 0.7)) * t + float(rng.uniform(0, 6.28)))
    phase = 2.0 * np.pi * np.cumsum((f0 + drift) / FS)
    n_harm = int(rng.integers(14, 34))
    decay = float(rng.uniform(0.7, 1.45))
    odd_boost = float(rng.uniform(0.55, 1.35))
    even_boost = float(rng.uniform(0.75, 1.50))
    sig = np.zeros(n, dtype=np.float64)
    for k in range(1, n_harm + 1):
        fk = k * f0
        if fk >= 4800.0:
            break
        amp = (k ** (-decay)) * (even_boost if k % 2 == 0 else odd_boost) * float(rng.uniform(0.45, 1.35))
        if k == 1:
            amp *= float(rng.uniform(0.3, 1.0))
        sig += amp * np.sin(k * phase + float(rng.uniform(0, 2.0 * np.pi)))
    # Add occasional 50/60 Hz electrical hum + low-pass exhaust rumble
    if rng.random() < 0.45:
        ac = float(rng.choice([50.0, 60.0]))
        for m in (1, 2, 3, 4):
            sig += float(rng.uniform(0.05, 0.25)) / m * np.sin(2.0 * np.pi * m * ac * t + float(rng.uniform(0, 6.28)))
    # Exhaust broadband rumble (low-passed noise)
    noise = rng.standard_normal(n)
    spec = np.fft.rfft(noise)
    freqs = np.fft.rfftfreq(n, 1.0 / FS)
    rumble = np.fft.irfft(spec / (1.0 + (freqs / float(rng.uniform(140.0, 420.0))) ** 2), n=n)
    sig += float(rng.uniform(0.08, 0.45)) * rumble / max(1e-6, float(np.std(rumble)))
    sig = sig / max(1e-6, float(np.std(sig)))
    return sig.astype(np.float32)


def _resample_plates(plates, rate, n, rng):
    """Pitch-shift 3-plate recording by resampling along time axis (preserves ch0/ch1..8 structure)."""
    src_len = min(len(a) for a in plates)
    need = int(np.ceil(n * rate)) + 4
    if need >= src_len:
        rate = min(rate, (src_len - 8) / float(n))
        need = int(np.ceil(n * rate)) + 4
    start = int(rng.integers(0, src_len - need))
    pos = np.arange(n, dtype=np.float64) * rate
    idx = np.floor(pos).astype(np.int64)
    frac = (pos - idx).astype(np.float32)[:, None]
    out = []
    for a in plates:
        seg = a[start:start + need].astype(np.float32)
        out.append((1.0 - frac) * seg[idx] + frac * seg[idx + 1])
    return out


def _lengthen(a, n):
    a = g.unit(a).copy()
    ramp = np.linspace(0.0, 1.0, min(1600, len(a) // 4), dtype=np.float32)
    r = len(ramp)
    a[:r] *= ramp
    a[-r:] *= ramp[::-1]
    out = np.zeros(n + len(a), dtype=np.float32)
    step = max(1, len(a) - r)
    for pos in range(0, n, step):
        out[pos:pos + len(a)] += a
    return out[:n]


def _rms(plates):
    return max(1e-6, float(np.mean([g.bank.rms(x.astype(np.float32, copy=False)) ** 2 for x in plates]) ** 0.5))


def _prepare_globals():
    global GEN_TRAIN, CLEAN_TRAIN_DRONES, CHECK2_TRAIN, CHECK2_VAL
    g.prepare()
    # Strictly train-only R001a slice (0..30s). Never touch 33..65s (R001b test)!
    GEN_TRAIN = [np.load(f'runs/clean_presence/cache/R001_{i}.npy', mmap_mode='r')[:30 * FS] for i in range(3)]
    # Exclude R00* recordings from clean drone pool because they were recorded with R001 generator active!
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
    seed = (72000000 if train else 75000000) + idx
    rng = np.random.default_rng(seed)
    temp = float(rng.uniform(10.0, 50.0))
    rh = float(rng.uniform(15.0, 95.0))
    bg_ids, _, esc_ids = g.splits[split]

    # 1. Pick real multi-plate ambient background (disjoint between train and val)
    use_c2 = (CHECK2_TRAIN is not None) and (rng.random() < (0.14 if train else 0.18))
    if use_c2:
        src_bg = CHECK2_TRAIN if train else CHECK2_VAL
    else:
        src_bg = g.bank.clips[str(rng.choice(bg_ids))]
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

    # 2. Optional ambient ESC-50 / road / phone / construction clutter
    if rng.random() < 0.55:
        y = g.bank.bank[int(rng.choice(esc_ids))]
        add_mono(bed, y[:N] if len(y) >= N else _lengthen(y, N), float(rng.uniform(-12.0, 5.0)))

    kind = g.KINDS[idx % 10]
    road = kind if kind != 'mixed' else str(rng.choice(g.KINDS[:6]))
    if road in g.KINDS[:6] and rng.random() < 0.72:
        if road in ('scooter', 'auto_rickshaw'):
            y = _lengthen(g.small_motor(rng, road, not train)[0], N)
        else:
            y = g.vehicle(N, rng, road, g.speed(temp), not train)[0]
        add_mono(bed, y, float(rng.uniform(-3.0, 15.0)))
    if kind in ('phone', 'mixed') or rng.random() < 0.16:
        add_mono(bed, _lengthen(g.phone(rng, not train)[0], N), float(rng.uniform(-4.0, 14.0)))
    if kind == 'construction' or rng.random() < 0.12:
        add_mono(bed, g.machine(N, rng, str(rng.choice(g.MACHINES)), novel=not train), float(rng.uniform(-3.0, 14.0)))

    # 3. Generator / Stationary Motor curriculum (42% of scenes!)
    has_gen = rng.random() < 0.42
    gen_type = 'none'
    if has_gen:
        u = rng.random()
        if train and u < 0.25:
            # Native R001a (0..30s train slice ONLY)
            gpos = int(rng.integers(0, min(map(len, GEN_TRAIN)) - N + 1))
            add_plates(bed, [x[gpos:gpos + N].astype(np.float32) for x in GEN_TRAIN], float(rng.uniform(-1.0, 19.0)))
            gen_type = 'r001a'
        elif train and u < 0.58:
            # Pitch-shifted R001a (0.55x..2.60x) -> breaks frequency memorization!
            rate = float(rng.uniform(0.55, 2.60))
            add_plates(bed, _resample_plates(GEN_TRAIN, rate, N, rng), float(rng.uniform(-1.0, 19.0)))
            gen_type = 'r001a_shift'
        elif u < 0.85:
            # Diverse synthetic 14-72 Hz diesel/petrol/AC generator
            add_mono(bed, _synth_generator(N, rng, novel=not train), float(rng.uniform(-1.0, 20.0)))
            gen_type = 'synth_gen'
        else:
            add_mono(bed, _lengthen(g.stationary_motor(rng, not train), N), float(rng.uniform(-1.0, 19.0)))
            gen_type = 'stat_motor'

    # 4. Synthesize / sample clean drone source (1-2 drones, broad pitch + hovering + FPV!)
    count = int(rng.choice([1, 2], p=[0.78, 0.22]))
    rotor_raw = [np.zeros((N, 9), dtype=np.float32) for _ in range(3)]
    for j in range(count):
        if train and j == 0 and CLEAN_TRAIN_DRONES and rng.random() < 0.28:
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

    # 5. Propagation curriculum: 45% fixed-source-level 200-500m (heavily targeting 400m!)
    #    55% SNR-calibrated across 20-400m
    fixed_lr = rng.random() < 0.45
    if fixed_lr:
        dist = int(rng.choice([200, 250, 300, 350, 400, 400, 450, 500]))
        ref = _rms(bed) / _rms(rotor_raw)
        atten = [travel(x, dist, temp, rh) for x in rotor_raw]
        if train:
            levels = [float(rng.uniform(18.0, 25.0)), float(rng.uniform(27.0, 36.0))]
        else:
            levels = [20.0, 30.0]
        scale = ref
    else:
        dist = int(rng.choice([20, 60, 120, 200, 300, 400]))
        atten = [travel(x, dist, temp, rh) for x in rotor_raw]
        scale = _rms(bed) / _rms(atten)
        if train:
            levels = [float(rng.uniform(-17.0, -7.0)), float(rng.uniform(-5.0, 6.0))]
        else:
            levels = [-10.0, 0.0]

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
        hi_list.append(hr)
        br_list.append(br)
    meta = dict(seed=seed, has_gen=has_gen, gen_type=gen_type, fixed_lr=fixed_lr,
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
    hi = np.stack(his)  # (80, 3, 8, 768) float16
    br = np.stack(brs)  # (80, 3, 6, 768) float16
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
    n_workers = int(os.getenv('SKY_JOBS', '32'))
    print(f'Generating {len(jobs)} shards ({len(jobs)*PER_SHARD} triples) with {n_workers} workers...', flush=True)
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
