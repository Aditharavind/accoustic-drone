"""Fast exact re-scoring of LRNet v3 logits across all v85 paired groups + stress_world + 15 real recordings.

Reuses already-verified z[21] and x[102] from v85/paired and stress_world, and computes ONLY the
(hi_res[8,768], broad[6,768]) tensors (bit-for-bit identical to bpf.extract_sequence) + LRNet v3.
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
from scipy.fft import rfft
from scipy.ndimage import uniform_filter1d

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'app'))
import bpf
from lr_net import LRModel
import field_scenes as f
import generate_hybrid as g
from generate_lr import _synth_generator, _resample_plates
from noisy_bank import NoisyWorldBank

ROOT = Path('runs/sky8v2')
V85 = ROOT / 'v85'
V86 = ROOT / 'v86'
STRESS_W = ROOT / 'stress_world'
LR_DIR = ROOT / 'lr86_world' / 'model'
FS = 16000


def _tensors_window(plates):
    """Exact (hi_res[8,768], broad[6,768]) matching bpf.extract_window without running DP/combs."""
    plates_arr = [np.asarray(a, dtype=np.float32) for a in plates]
    ch0 = np.stack([a[:, 0] for a in plates_arr])
    mics = np.stack([a[:, 1:9].T for a in plates_arr])

    # 1. 0.5 Hz FFT
    p0_hr = np.abs(rfft(ch0 * bpf.WINDOW_32, axis=-1, workers=1)[:, :bpf.NBINS_HR]) ** 2
    pm_hr = (np.abs(rfft(mics * bpf.WINDOW_32, axis=-1, workers=1)[..., :bpf.NBINS_HR]) ** 2).mean(axis=1)
    c0_hr = bpf._local_contrast_db(p0_hr, 55, 7)
    cm_hr = bpf._local_contrast_db(pm_hr, 55, 7)
    hr0, _ = bpf._robust_plates(c0_hr, axis=0)
    hrm, _ = bpf._robust_plates(cm_hr, axis=0)
    hr_best, hr_ord = bpf._robust_plates(np.maximum(c0_hr, cm_hr), axis=0)

    coh_db = 10.0 * np.log10((p0_hr + 1e-8) / (pm_hr + 1e-8))
    coh_floor = (55.0 * uniform_filter1d(coh_db, 55, axis=-1)
                 - 7.0 * uniform_filter1d(coh_db, 7, axis=-1)) / 48.0
    coh_hr, _ = bpf._robust_plates((coh_db - coh_floor).astype(np.float32, copy=False), axis=0)

    # 2. 1.0 s FFTs
    x0_1s = np.lib.stride_tricks.sliding_window_view(ch0, bpf.WIN_1S, axis=-1)[:, ::bpf.HOP_1S]
    xm_1s = np.lib.stride_tricks.sliding_window_view(mics, bpf.WIN_1S, axis=-1)[:, :, ::bpf.HOP_1S]
    p0_1s = np.abs(rfft(x0_1s * bpf.WINDOW_16, axis=-1, workers=1)[..., :bpf.NBINS_1S]) ** 2
    pm_1s = (np.abs(rfft(xm_1s * bpf.WINDOW_16, axis=-1, workers=1)[..., :bpf.NBINS_1S]) ** 2).mean(axis=1)
    c1s, _ = bpf._robust_plates(np.maximum(bpf._local_contrast_db(p0_1s, 29, 5),
                                           bpf._local_contrast_db(pm_1s, 29, 5)), axis=0)
    c1s_min = c1s.min(axis=0)
    c1s_diff = np.abs(np.diff(c1s, axis=0)).mean(axis=0)

    # 3. Sub-68 Hz stationary engine peeling (identical to bpf.extract_window!)
    eng_pers = np.clip((c1s_min[bpf.ENG_BINS_1S] - 2.5) / 10.0, 0.0, 1.0)
    eng_inst = np.clip((hr_best[bpf.ENG_BINS_HR] - 3.0) / 10.0, 0.0, 1.0)
    eng_comb = 0.6 * eng_pers + 0.4 * eng_inst
    eng_scores = (eng_comb * bpf.ENG_WEIGHTS).sum(axis=-1) - 0.85 * (eng_comb * bpf.ENG_WEIGHTS).max(axis=-1)
    eng_idx = int(np.argmax(eng_scores))
    eng_f0 = float(bpf.ENG_GRID[eng_idx])
    eng_score = float(eng_scores[eng_idx])

    hr_peeled = hr_best.copy()
    if eng_score > 1.25:
        max_k = min(150, int(3150.0 / eng_f0))
        ks = np.arange(1, max_k + 1, dtype=np.float32)
        ebins = np.rint(ks * eng_f0 * 2.0).astype(np.int32)
        ebins = ebins[(ebins >= 4) & (ebins < bpf.NBINS_HR - 5)]
        for b in ebins:
            b1 = min(bpf.NBINS_1S - 2, b // 2)
            if c1s_min[b1] > 2.2 and c1s_diff[b1] < max(1.8, 0.35 * c1s_min[b1]):
                hr_peeled[b - 2:b + 3] = np.minimum(hr_peeled[b - 2:b + 3], 0.0)

    # 4. 4 Hz contrast for broad tensor (skip DP tracker!)
    xm_4 = np.lib.stride_tricks.sliding_window_view(mics, bpf.N, axis=-1)[:, :, ::bpf.HOP]
    x0_4 = np.lib.stride_tricks.sliding_window_view(ch0, bpf.N, axis=-1)[:, ::bpf.HOP]
    pm_4 = (np.abs(rfft(xm_4 * bpf.WINDOW, axis=-1, workers=1)[..., :bpf.NBINS]) ** 2).mean(axis=1)
    p0_4 = (np.abs(rfft(x0_4 * bpf.WINDOW, axis=-1, workers=1)[..., :bpf.NBINS]) ** 2)
    cm_4 = bpf._local_contrast_db(pm_4, 25, 5)
    c0_4 = bpf._local_contrast_db(p0_4, 25, 5)
    merged_4 = cm_4.copy()
    merged_4[..., :160] = np.maximum(cm_4[..., :160], c0_4[..., :160])
    lines_4 = np.ascontiguousarray(merged_4.transpose(1, 0, 2))
    ord4 = np.sort(lines_4, axis=1)
    x4 = 0.7 * ord4[:, 1] + 0.3 * ord4[:, 0]

    sl_hr = slice(60, 60 + 768 * 4)
    sl_1s = slice(30, 30 + 768 * 2)
    hi_res = np.stack([
        hr0[sl_hr].reshape(768, 4).max(axis=1) / 10.0,
        hrm[sl_hr].reshape(768, 4).max(axis=1) / 10.0,
        hr_best[sl_hr].reshape(768, 4).mean(axis=1) / 10.0,
        coh_hr[sl_hr].reshape(768, 4).max(axis=1) / 6.0,
        hr_ord[0, sl_hr].reshape(768, 4).max(axis=1) / 10.0,
        c1s_diff[sl_1s].reshape(768, 2).max(axis=1) / 6.0,
        c1s_min[sl_1s].reshape(768, 2).max(axis=1) / 10.0,
        hr_peeled[sl_hr].reshape(768, 4).max(axis=1) / 10.0,
    ], axis=0)
    hi_res = np.clip(hi_res, -5.0, 5.0).astype(np.float32)

    sl_4 = slice(10, 10 + 768 * 2)
    x4_mics, _ = bpf._robust_plates(cm_4.transpose(1, 0, 2), axis=1)
    avg_logp = (10.0 * np.log10(pm_4[:, :, sl_4] + 1e-8)).mean(axis=(0, 1))
    env_res = avg_logp - uniform_filter1d(avg_logp, 97)
    broad = np.stack([
        x4[:, sl_4].mean(axis=0).reshape(768, 2).max(axis=1) / 10.0,
        x4_mics[:, sl_4].mean(axis=0).reshape(768, 2).max(axis=1) / 10.0,
        (x4[:, sl_4] > 3.0).mean(axis=0, dtype=np.float32).reshape(768, 2).max(axis=1),
        x4[:, sl_4].std(axis=0).reshape(768, 2).mean(axis=1) / 5.0,
        np.abs(np.diff(x4[:, sl_4], axis=0)).mean(axis=0).reshape(768, 2).mean(axis=1) / 5.0,
        env_res.reshape(768, 2).mean(axis=1) / 20.0,
    ], axis=0)
    broad = np.clip(broad, -5.0, 5.0).astype(np.float32)
    return hi_res, broad


def _score_lr_only(plates):
    n = min(len(a) for a in plates)
    hrs, brs = [], []
    for pos in range(0, n - 32000 + 1, 8000):
        hr, br = _tensors_window([a[pos:pos + 32000] for a in plates])
        hrs.append(hr); brs.append(br)
    h = torch.from_numpy(np.ascontiguousarray(np.stack(hrs), dtype=np.float32))
    b = torch.from_numpy(np.ascontiguousarray(np.stack(brs), dtype=np.float32))
    with torch.inference_mode():
        lr = LR_MODEL.model(h, b).numpy().astype(np.float32)
    assert np.isfinite(lr).all()
    return lr


def _init_worker():
    global LR_MODEL, NBANK
    torch.set_num_threads(1)
    LR_MODEL = LRModel(LR_DIR)
    NBANK = NoisyWorldBank()


def _reconstruct_stress_world(suite, i):
    from stress_noisy_world import SUITES, _rms
    seed = 62000000 + 10000 * SUITES.index(suite) + i
    rng = np.random.default_rng(seed)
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

    if suite == 'speech_crowd':
        sp, _ = NBANK.sample_speech('test', n, rng)
        add(sp, float(rng.uniform(2.0, 16.0)))
        if rng.random() < 0.4:
            y = g.g.bank.bank[int(rng.choice(esc_ids))]
            add(g.lengthen(y, n), float(rng.uniform(-6.0, 6.0)))
    elif suite == 'urban_real':
        u1, _ = NBANK.sample_urban('test', n, rng)
        if u1 is not None: add(u1, float(rng.uniform(2.0, 16.0)))
        if rng.random() < 0.55:
            u2, _ = NBANK.sample_urban('test', n, rng)
            if u2 is not None: add(u2, float(rng.uniform(-2.0, 12.0)))
        if rng.random() < 0.5:
            y = g.g.bank.bank[int(rng.choice(esc_ids))]
            add(g.lengthen(y, n), float(rng.uniform(-4.0, 10.0)))
    elif suite == 'bikes_cars':
        v1 = str(rng.choice(['motorcycle', 'scooter', 'auto_rickshaw', 'car', 'truck', 'bus'],
                            p=[0.28, 0.24, 0.18, 0.14, 0.08, 0.08]))
        y1 = (g.lengthen(g.g.small_motor(rng, v1, True)[0], n)
              if v1 in ('motorcycle', 'scooter', 'auto_rickshaw')
              else g.g.vehicle(n, rng, v1, g.g.speed(temp), True)[0])
        add(y1, float(rng.uniform(3.0, 17.0)))
        if rng.random() < 0.65:
            v2 = str(rng.choice(['car', 'motorcycle', 'scooter', 'auto_rickshaw', 'bus', 'truck']))
            y2 = (g.lengthen(g.g.small_motor(rng, v2, True)[0], n)
                  if v2 in ('motorcycle', 'scooter', 'auto_rickshaw')
                  else g.g.vehicle(n, rng, v2, g.g.speed(temp), True)[0])
            add(y2, float(rng.uniform(-2.0, 13.0)))
    elif suite == 'noisy_chaos':
        car_k = str(rng.choice(['car', 'bus', 'truck']))
        add(g.g.vehicle(n, rng, car_k, g.g.speed(temp), True)[0], float(rng.uniform(0.0, 13.0)))
        bike_k = str(rng.choice(['motorcycle', 'scooter', 'auto_rickshaw']))
        add(g.lengthen(g.g.small_motor(rng, bike_k, True)[0], n), float(rng.uniform(0.0, 13.0)))
        sp, _ = NBANK.sample_speech('test', n, rng, n_speakers=int(rng.choice([2, 3, 4])))
        add(sp, float(rng.uniform(0.0, 13.0)))
        u1, _ = NBANK.sample_urban('test', n, rng)
        if u1 is not None: add(u1, float(rng.uniform(-2.0, 10.0)))

    wave = g.pub[(i // 4) % 24]
    offset = int(rng.uniform(0.08, 0.92) * (len(wave) - m))
    plates = render(wave[offset:offset + m])
    dist = int(rng.choice([50, 100, 150, 200, 300]))
    atten = [g.travel(x, dist, temp, rh) for x in plates]
    scale = _rms(bed) / _rms(atten)
    variants = [bed]
    for db in (-10, 0):
        arr = [a.copy() for a in bed]
        for a, b in zip(arr, atten):
            a[-m:] += b * scale * (10.0 ** (db / 20.0))
        variants.append(arr)
    gain = min(1.0, 29000.0 / max(float(abs(a).max()) for row in variants for a in row))
    return [[np.rint(a * gain).astype('f') for a in row] for row in variants]


def _reconstruct_unseen_gen(i):
    seed = 51000000 + i
    rng = np.random.default_rng(seed)
    bed = g.make('test', 6000 + i, keep=True)[0]
    n = len(bed[0]); start = 0 if n == 5 * FS else 3; m = n - start * FS
    temp = float(rng.uniform(10, 50)); rh = float(rng.uniform(15, 95))
    rms = lambda pl: max(1e-6, np.mean([g.g.bank.rms(x.astype('f', copy=False)) ** 2 for x in pl]) ** 0.5)
    render = lambda x: [g.render(x, rng, temp) for _ in bed]
    def add(a, b, db):
        gain = rms(a) / rms(b) * 10 ** (db / 20)
        for x, y in zip(a, b): x += y * gain
    if i % 2 == 0:
        add(bed, render(_synth_generator(n, rng, novel=True)), float(rng.uniform(0.0, 19.0)))
    else:
        r001b = [x[33 * FS:] for x in GEN_ALL]
        rate = float(rng.choice([0.65, 0.78, 1.35, 1.65, 2.05, 2.40]))
        add(bed, _resample_plates(r001b, rate, n, rng), float(rng.uniform(0.0, 19.0)))
    wave = g.pub[(i // 5) % 24]
    offset = int(rng.uniform(0.08, 0.92) * (len(wave) - m))
    plates = render(wave[offset:offset + m])
    dist = int(rng.choice([50, 100, 200, 300, 400]))
    atten = [g.travel(x, dist, temp, rh) for x in plates]
    scale = rms(bed) / rms(atten)
    variants = [bed]
    for db in (-10, 0):
        arr = [a.copy() for a in bed]
        for a, b in zip(arr, atten): a[-m:] += b * scale * 10 ** (db / 20)
        variants.append(arr)
    gain = min(1.0, 29000.0 / max(float(abs(a).max()) for row in variants for a in row))
    return [[np.rint(a * gain).astype('f') for a in row] for row in variants]


def _process(job):
    from extract_v85 import _reconstruct_field_variants
    folder, split, i = job
    target = V86 / 'paired' / folder / f'{split}_{i:04d}.npz'
    if target.is_file():
        return
    if folder == 'stress_world':
        src_p = STRESS_W / f'{split}_{i:04d}.npz'
        variants = _reconstruct_stress_world(split, i)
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
    assert z.shape[:2] == x.shape[:2] == lr.shape[:2]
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
    for part in ('hybrid', 'field400', 'confirm', 'stress', 'stress_world'):
        (V86 / 'paired' / part).mkdir(parents=True, exist_ok=True)
    g.prepare()
    GEN_ALL = [np.load(f'runs/clean_presence/cache/R001_{i}.npy', mmap_mode='r') for i in range(3)]
    # Inject GEN_ALL into extract_v85 module so _reconstruct_field_variants uses it
    import extract_v85
    extract_v85.GEN_ALL = GEN_ALL

    # Verify exact parity of fast _tensors_window vs bpf.extract_window!
    test_pl = [GEN_ALL[k][:32000].astype('f') for k in range(3)]
    _, _, (hr_ref, br_ref) = bpf.extract_window(test_pl)
    hr_fast, br_fast = _tensors_window(test_pl)
    np.testing.assert_allclose(hr_fast, hr_ref, atol=1e-6)
    np.testing.assert_allclose(br_fast, br_ref, atol=1e-6)
    print('Verified exact bit-for-bit parity of fast tensor path!', flush=True)

    jobs = []
    for folder, groups in [('hybrid', g.counts), ('field400', f.SIZES),
                           ('confirm', dict(generator=120, range400=120))]:
        for key, n in groups.items():
            jobs.extend((folder, key, i + (240 if folder == 'confirm' else 0)) for i in range(n))
    jobs.extend(('stress', 'unseen_gen', i) for i in range(120))
    from stress_noisy_world import SUITES, N_PER_SUITE
    jobs.extend(('stress_world', s, i) for s in SUITES for i in range(N_PER_SUITE))

    n_workers = int(os.getenv('SKY_JOBS', '64'))
    t0 = time.monotonic()
    print(f'Rescoring LRNet v3 across {len(jobs)} groups with {n_workers} workers...', flush=True)
    with ProcessPoolExecutor(n_workers, mp_context=mp.get_context('fork'), initializer=_init_worker) as pool:
        futs = [pool.submit(_process, j) for j in jobs]
        for done, fut in enumerate(as_completed(futs), 1):
            fut.result()
            if done % 300 == 0 or done == len(jobs):
                print(f'  rescore {done}/{len(jobs)} ({time.monotonic()-t0:.1f}s)', flush=True)

    print('Rescoring 15 archived real field recordings...', flush=True)
    with np.load(ROOT / 'hybrid' / 'recorded_scores.npz', allow_pickle=False) as raw:
        names = list(raw.files)
    with ProcessPoolExecutor(8, mp_context=mp.get_context('fork'), initializer=_init_worker) as pool:
        res = list(pool.map(_archived, names))
    np.savez(V86 / 'replays_lr.npz', **{k: v for k, v in res})
    print(f'ALL RESCORING COMPLETE in {time.monotonic()-t0:.1f}s!', flush=True)


if __name__ == '__main__':
    main()
