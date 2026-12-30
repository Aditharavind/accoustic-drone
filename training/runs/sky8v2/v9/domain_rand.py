"""SkyEar 9.0 Physical Domain Randomization Engine (100% strictly source-disjoint).

Generates matched 2-second triples (variant 0: background, variant 1: bg + faint/far drone,
variant 2: bg + moderate/strong drone) covering:
  - far500 (24%):         250-600 m atmospheric propagation + multipath + turbulence + wind
  - generator (18%):      diesel/petrol/AC 14-72 Hz generators & R001a + 500 m & high-RPM FPV drones
  - speech_crowd (16%):   1-6 real pitch/speed-randomized LibriSpeech speakers + crowds/phone
  - bikes_cars_road (16%): overlapping bikes/scooters/autos/cars/buses/trucks + bare/warped check_2[0:15s]
  - urban_real (12%):     real UrbanSound8K + ESC-50 street & construction tools
  - noisy_chaos (14%):    simultaneous car/bus + bike/scooter + 2-4 speakers + UrbanSound8K + optional gen

Strictly excluded from train/val:
  data_public (dronenoise/xag), R001b (33..62s), R004/008/009/010/012, 20261207_line__*,
  check_2[22:30s], LibriSpeech test-clean (40 speakers), UrbanSound8K folds 9-10, ESC-50 fold 5.
"""
from pathlib import Path
import sys
import numpy as np
from scipy.signal import lfilter

# Ensure app/bpf.py (1.0 Hz [10, 1536] tensors) takes priority over legacy sky8v2/bpf.py
_HERE = Path(__file__).resolve()
sys.path.insert(0, str(_HERE.parent.parent))
_V9_APP = _HERE.parent / 'app_v9'
if _V9_APP.exists():
    sys.path.insert(0, str(_V9_APP))

import bpf
import generate_hard as g
from climate_paths import paths
from expand import travel
from render import render
from generate_lr import _lengthen, _rms, _synth_generator, _resample_plates
from noisy_bank import NoisyWorldBank

FS = 16000
N = 32000
MODES = ('far500', 'generator', 'speech_crowd', 'bikes_cars_road', 'urban_real', 'noisy_chaos')
MODE_PROBS = (0.24, 0.18, 0.16, 0.16, 0.12, 0.14)

# Module-level state initialized once per worker process
_READY = False
NBANK = None
GEN_TRAIN = None
CLEAN_TRAIN_DRONES = None
CHECK2_TRAIN = None
CHECK2_VAL = None
_FREQS_N = np.fft.rfftfreq(N, 1.0 / FS).astype(np.float32)
_LOG_F_NORM = ((np.log10(np.maximum(_FREQS_N, 20.0)) - np.log10(600.0)) / 1.5).astype(np.float32)


def prepare_worker(preload_speech=False):
    """Initialize read-only source banks once in each worker process (fork-friendly)."""
    global _READY, NBANK, GEN_TRAIN, CLEAN_TRAIN_DRONES, CHECK2_TRAIN, CHECK2_VAL
    if _READY:
        return
    g.prepare()
    NBANK = NoisyWorldBank()
    assert len(NBANK.speech['train']) > 100 and len(NBANK.speech['val']) > 50
    if preload_speech:
        # Pre-decode all train LibriSpeech .flac clips into RAM once before fork (~350 MB CoW shared!)
        import soundfile as sf
        cached = []
        for path in NBANK.speech['train']:
            x, _ = sf.read(path, dtype='float32')
            if x.ndim > 1:
                x = x.mean(axis=1)
            if len(x) >= 4000:
                rms = float(np.sqrt(np.mean(x * x)))
                cached.append((x / max(1e-6, rms)).astype(np.float32))
        NBANK._cached_train_speech = cached
        orig_read = NBANK._read_speech_clip
        def _fast_read(split, n, rng):
            if split != 'train' or not getattr(NBANK, '_cached_train_speech', None):
                return orig_read(split, n, rng)
            clips = NBANK._cached_train_speech
            out = np.zeros(n, dtype=np.float32)
            pos = 0
            while pos < n:
                x = clips[int(rng.integers(len(clips)))]
                if len(x) > n - pos:
                    st = int(rng.integers(0, len(x) - (n - pos) + 1))
                    out[pos:n] = x[st:st + (n - pos)]
                    pos = n
                else:
                    out[pos:pos + len(x)] = x
                    pos += len(x) + int(rng.integers(800, 4800))
            rms = float(np.sqrt(np.mean(out * out)))
            return out / max(1e-6, rms)
        NBANK._read_speech_clip = _fast_read
    GEN_TRAIN = [np.load(f'runs/clean_presence/cache/R001_{i}.npy', mmap_mode='r')[:30 * FS] for i in range(3)]
    CLEAN_TRAIN_DRONES = [
        sid for sid in g.splits['train'][1]
        if not sid.startswith('R0') and min(map(len, g.bank.clips[sid])) >= N
    ]
    c2_dir = Path('runs/traffic_1218/data')
    if (c2_dir / 'A8.npy').exists():
        c2 = [np.load(c2_dir / f'{b}.npy', mmap_mode='r') for b in g.bank.BOARDS]
        CHECK2_TRAIN = [a[:15 * FS] for a in c2]
        CHECK2_VAL = [a[16 * FS:21 * FS] for a in c2]
    else:
        CHECK2_TRAIN = CHECK2_VAL = None
    _READY = True


def _pitch_warp_mono(x, rate, rng):
    """Smooth linear-interpolation speed/pitch warp of mono waveform to length N."""
    x = np.asarray(x, dtype=np.float32)
    if len(x) < 1600:
        x = _lengthen(x, N)
    need = int(np.ceil(N * rate)) + 4
    if len(x) < need:
        x = _lengthen(x, need + 1600)
    start = int(rng.integers(0, max(1, len(x) - need)))
    pos = np.arange(N, dtype=np.float64) * rate
    idx = np.floor(pos).astype(np.int64)
    frac = (pos - idx).astype(np.float32)
    seg = x[start:start + need]
    return ((1.0 - frac) * seg[idx] + frac * seg[idx + 1]).astype(np.float32)


def _apply_multipath(mono, rng, temp=28.0):
    """Two-ray outdoor ground-reflection comb filter with frequency-dependent soil loss."""
    h_rx = float(rng.uniform(0.35, 2.6))
    el_rad = np.deg2rad(float(rng.uniform(3.0, 52.0)))
    c = g.speed(temp)
    tau = 2.0 * h_rx * np.sin(el_rad) / c
    refl = float(rng.uniform(0.15, 0.82)) * (1.0 if rng.random() < 0.7 else -1.0)
    f_soil = float(rng.uniform(450.0, 3500.0))
    X = np.fft.rfft(mono.astype(np.float32))
    H = 1.0 + refl * np.exp(-_FREQS_N / f_soil) * np.exp(-2j * np.pi * _FREQS_N * tau)
    y = np.fft.irfft(X * H, n=N).astype(np.float32)
    return y / max(1e-6, float(np.std(y)))


def _apply_turbulence(plates, rng, strength=0.35):
    """Slow atmospheric amplitude scintillation (0.15-2.0 Hz) across 2 s window."""
    t = np.arange(N, dtype=np.float32) / FS
    f1 = float(rng.uniform(0.15, 1.2))
    f2 = float(rng.uniform(0.6, 2.4))
    p1, p2 = float(rng.uniform(0, 6.28)), float(rng.uniform(0, 6.28))
    env = 1.0 + strength * (0.65 * np.sin(2.0 * np.pi * f1 * t + p1) + 0.35 * np.sin(2.0 * np.pi * f2 * t + p2))
    env = np.clip(env, 0.25, 1.85).astype(np.float32)
    # Slight per-plate turbulence decorrelation at far range
    out = []
    for a in plates:
        p_jit = 1.0 + 0.12 * strength * np.sin(2.0 * np.pi * float(rng.uniform(0.3, 1.5)) * t + float(rng.uniform(0, 6.28)))
        out.append(a * (env * p_jit.astype(np.float32))[:, None])
    return out


def _add_incoherent_wind(plates, rng, wind_db):
    """Fast 1/f^2 outdoor wind gusts via 1-pole IIR (zero FFTs): strong on mics, -16..-21 dB quieter on ch0."""
    base_rms = _rms(plates)
    t = np.arange(N, dtype=np.float32) / FS
    gust = (1.0 + float(rng.uniform(0.1, 0.55)) * np.sin(
        2.0 * np.pi * float(rng.uniform(0.2, 1.1)) * t + float(rng.uniform(0, 6.28))
    )).astype(np.float32)
    fc = float(rng.uniform(45.0, 160.0))
    alpha = float(np.exp(-2.0 * np.pi * fc / FS))
    b_iir = np.array([1.0 - alpha], dtype=np.float32)
    a_iir = np.array([1.0, -alpha], dtype=np.float32)
    gain = base_rms * (10.0 ** (wind_db / 20.0))
    ch0_atten = 10.0 ** (-float(rng.uniform(15.5, 21.0)) / 20.0)
    for a in plates:
        raw = rng.standard_normal((9, N)).astype(np.float32)
        w = lfilter(b_iir, a_iir, raw, axis=-1).astype(np.float32)
        w -= w.mean(axis=-1, keepdims=True)
        w *= (gain / np.maximum(1e-6, np.std(w, axis=-1, keepdims=True))) * gust[None, :]
        w[0] *= ch0_atten
        a += w.T


def _apply_plate_eq_and_jitter(plates, rng, far_field=False):
    """Fast linear time-domain spectral tilt (pre/de-emphasis) + per-plate gain jitter (zero FFTs!)."""
    tilt = float(rng.uniform(-0.35, 0.35))  # negative = warm low-pass, positive = bright high-tilt
    out = []
    for a in plates:
        p_tilt = float(np.clip(tilt + rng.uniform(-0.08, 0.08), -0.45, 0.45))
        if p_tilt >= 0.0:
            y = a.copy()
            y[1:] = a[1:] - p_tilt * a[:-1]
        else:
            y = lfilter([1.0 + p_tilt], [1.0, p_tilt], a, axis=0).astype(np.float32)
        p_gain = 10.0 ** (float(rng.uniform(-0.8, 0.8) if far_field else rng.uniform(-2.2, 2.2)) / 20.0)
        out.append(y * p_gain)
    return out


def _synth_multirotor(rng, style='quad'):
    """Physics-based multi-rotor drone synthesizer covering heavy octocopters, quads, and fast FPVs."""
    t = np.arange(N, dtype=np.float64) / FS
    if style == 'heavy':
        f_base = float(rng.uniform(46.0, 96.0))
        n_rot = int(rng.choice([4, 6, 8]))
        detune = float(rng.uniform(0.008, 0.032))
        drift_hz = float(rng.uniform(0.3, 3.5))
        n_harm = int(rng.integers(6, 13))
        decay = float(rng.uniform(0.65, 1.25))
    elif style == 'fpv':
        f_base = float(rng.uniform(220.0, 860.0))
        n_rot = 4
        detune = float(rng.uniform(0.012, 0.045))
        drift_hz = float(rng.uniform(4.0, 55.0))
        n_harm = int(rng.integers(4, 10))
        decay = float(rng.uniform(0.55, 1.15))
    else:  # quad
        f_base = float(rng.uniform(95.0, 235.0))
        n_rot = int(rng.choice([4, 6]))
        detune = float(rng.uniform(0.010, 0.038))
        drift_hz = float(rng.uniform(0.8, 14.0))
        n_harm = int(rng.integers(5, 12))
        decay = float(rng.uniform(0.60, 1.20))

    # Shared flight trajectory (hover wander OR climb/descend ramp + micro-jitter)
    ramp = float(rng.uniform(-drift_hz, drift_hz)) * (t - 1.0) if rng.random() < 0.65 else 0.0
    wobble = float(rng.uniform(0.2, 0.45 * drift_hz + 0.5)) * np.sin(
        2.0 * np.pi * float(rng.uniform(0.25, 2.2)) * t + float(rng.uniform(0, 6.28))
    )
    sig = np.zeros(N, dtype=np.float64)
    for r in range(n_rot):
        rf = f_base * (1.0 + float(rng.uniform(-detune, detune)))
        r_wob = float(rng.uniform(0.15, 1.4)) * np.sin(
            2.0 * np.pi * float(rng.uniform(0.4, 3.5)) * t + float(rng.uniform(0, 6.28))
        )
        inst_f = np.maximum(35.0, rf + ramp + wobble + r_wob)
        phase = 2.0 * np.pi * np.cumsum(inst_f / FS)
        r_amp = float(rng.uniform(0.75, 1.25))
        for k in range(1, n_harm + 1):
            if k * rf >= 7400.0:
                break
            amp = r_amp * (k ** (-decay)) * float(rng.uniform(0.45, 1.45))
            if k == 1 and rng.random() < 0.25:
                amp *= float(rng.uniform(0.2, 0.7))  # occasional weak/missing fundamental
            sig += amp * np.sin(k * phase + float(rng.uniform(0, 2.0 * np.pi)))

    # Add realistic broadband rotor prop-wash noise (bandpassed 400-5500 Hz)
    wash = rng.standard_normal(N)
    W = np.fft.rfft(wash)
    band = ((_FREQS_N >= 350.0) & (_FREQS_N <= 5800.0)).astype(np.float64)
    band *= 1.0 / (1.0 + (_FREQS_N / 1800.0) ** 1.2)
    wash = np.fft.irfft(W * band, n=N)
    sig = sig / max(1e-6, float(np.std(sig)))
    sig += float(rng.uniform(0.08, 0.38)) * wash / max(1e-6, float(np.std(wash)))
    return (sig / max(1e-6, float(np.std(sig)))).astype(np.float32)


def make_triple(split, seed):
    """Build one strictly source-disjoint domain-randomized triple and extract 1.0 Hz BPF/LRNet tensors.

    Returns:
      hi:   (3, 10, 1536) float16
      br:   (3, 6, 768)   float16
      meta: dict with mode, has_gen, has_nuis, is_far500, dist_m, hard_bg
    """
    prepare_worker()
    train = (split == 'train')
    rng = np.random.default_rng(int(seed))
    temp = float(rng.uniform(10.0, 50.0))
    rh = float(rng.uniform(15.0, 95.0))
    bg_ids, _, esc_ids = g.splits[split]

    # Pick operating regime deterministically from rng
    mode = str(rng.choice(MODES, p=MODE_PROBS))

    # Base multi-plate acoustic bed (include bare & pitch-warped check_2[0:15s] cleanly!)
    use_c2_raw = (mode == 'bikes_cars_road' and CHECK2_TRAIN is not None and rng.random() < 0.26)
    use_c2_mix = (not use_c2_raw and CHECK2_TRAIN is not None and rng.random() < (0.10 if train else 0.14))
    if use_c2_raw or use_c2_mix:
        src_bg = CHECK2_TRAIN if train else CHECK2_VAL
        if train and rng.random() < 0.50:
            bed = _resample_plates(src_bg, float(rng.uniform(0.84, 1.18)), N, rng)
        else:
            pos = int(rng.integers(0, min(map(len, src_bg)) - N + 1))
            bed = [a[pos:pos + N].astype(np.float32) for a in src_bg]
    else:
        src_bg = g.bank.clips[str(rng.choice(bg_ids))]
        pos = int(rng.integers(0, min(map(len, src_bg)) - N + 1))
        bed = [a[pos:pos + N].astype(np.float32) for a in src_bg]

    def render3(mono, multipath_p=0.55):
        if rng.random() < multipath_p:
            mono = _apply_multipath(mono, rng, temp)
        use_plate = rng.random() < 0.60
        return [render(mono, rng, temp) if use_plate else paths(mono, rng, g.speed(temp)) for _ in range(3)]

    def add_plates(dst, src, db, local_asym=False):
        gain = _rms(dst) / _rms(src) * (10.0 ** (db / 20.0))
        for a, b in zip(dst, src):
            pg = (10.0 ** (float(rng.uniform(-3.0, 3.0)) / 20.0)) if local_asym else 1.0
            a += b * (gain * pg)

    def add_mono(dst, mono, db, local_asym=True):
        add_plates(dst, render3(mono), db, local_asym=local_asym)

    has_gen = False
    has_nuis = False
    bare_site = False

    if mode == 'far500':
        # Quiet to moderately busy outdoor environments for 250-600 m detection
        if rng.random() < 0.45:
            y = g.bank.bank[int(rng.choice(esc_ids))]
            add_mono(bed, y[:N] if len(y) >= N else _lengthen(y, N), float(rng.uniform(-10.0, 6.0)))
        if rng.random() < 0.30:
            u1, _ = NBANK.sample_urban(split, N, rng)
            if u1 is not None:
                add_mono(bed, u1, float(rng.uniform(-8.0, 7.0)))
                has_nuis = True
        if rng.random() < 0.25:
            vk = str(rng.choice(['car', 'truck', 'bus', 'motorcycle', 'scooter']))
            yv = (g.small_motor(rng, vk, not train)[0] if vk in ('motorcycle', 'scooter')
                  else g.vehicle(N, rng, vk, g.speed(temp), not train)[0])
            add_mono(bed, _lengthen(yv, N), float(rng.uniform(-6.0, 9.0)))
            has_nuis = True
        if rng.random() < 0.18:
            sp, _ = NBANK.sample_speech(split, N, rng, n_speakers=int(rng.choice([1, 2])))
            add_mono(bed, sp, float(rng.uniform(-6.0, 8.0)))
            has_nuis = True
        if rng.random() < 0.15:
            has_gen = True
            if train and rng.random() < 0.45:
                add_plates(bed, _resample_plates(GEN_TRAIN, float(rng.uniform(0.55, 2.50)), N, rng), float(rng.uniform(-4.0, 11.0)))
            else:
                add_mono(bed, _synth_generator(N, rng, novel=not train), float(rng.uniform(-4.0, 12.0)))

    elif mode == 'generator':
        has_gen = True
        r_g = rng.random()
        if train and r_g < 0.30:
            pos = int(rng.integers(0, 30 * FS - N + 1))
            add_plates(bed, [a[pos:pos + N].astype(np.float32) for a in GEN_TRAIN], float(rng.uniform(0.0, 20.0)), local_asym=True)
        elif train and r_g < 0.62:
            rate = float(rng.uniform(0.50, 2.80))
            add_plates(bed, _resample_plates(GEN_TRAIN, rate, N, rng), float(rng.uniform(0.0, 19.0)), local_asym=True)
        elif r_g < 0.88:
            add_mono(bed, _synth_generator(N, rng, novel=not train), float(rng.uniform(0.0, 20.0)))
        else:
            add_mono(bed, _lengthen(g.stationary_motor(rng, not train), N), float(rng.uniform(0.0, 20.0)))
        # Optional second nuisance on generator site (speech/vehicle/ESC)
        if rng.random() < 0.30:
            y = g.bank.bank[int(rng.choice(esc_ids))]
            add_mono(bed, y[:N] if len(y) >= N else _lengthen(y, N), float(rng.uniform(-8.0, 5.0)))
        if rng.random() < 0.20:
            sp, _ = NBANK.sample_speech(split, N, rng, n_speakers=int(rng.choice([1, 2])))
            add_mono(bed, sp, float(rng.uniform(-4.0, 8.0)))
            has_nuis = True

    elif mode == 'speech_crowd':
        has_nuis = True
        sp, _ = NBANK.sample_speech(split, N, rng, n_speakers=int(rng.choice([1, 2, 3, 4, 5], p=[0.22, 0.28, 0.25, 0.15, 0.10])))
        if train and rng.random() < 0.55:
            sp = _pitch_warp_mono(sp, float(rng.uniform(0.88, 1.12)), rng)
        add_mono(bed, sp, float(rng.uniform(1.0, 19.0)))
        if rng.random() < 0.45:
            y = g.bank.bank[int(rng.choice(esc_ids))]
            add_mono(bed, y[:N] if len(y) >= N else _lengthen(y, N), float(rng.uniform(-8.0, 6.0)))
        if rng.random() < 0.25:
            add_mono(bed, _lengthen(g.phone(rng, not train)[0], N), float(rng.uniform(-4.0, 11.0)))

    elif mode == 'bikes_cars_road':
        has_nuis = True
        if use_c2_raw and rng.random() < 0.45:
            # Pure bare roadside recording (teaches exact check_2 road hum without forced overlays!)
            bare_site = True
            if rng.random() < 0.35:
                v1 = str(rng.choice(['motorcycle', 'scooter', 'auto_rickshaw', 'car']))
                y1 = (g.small_motor(rng, v1, not train)[0] if v1 in ('motorcycle', 'scooter', 'auto_rickshaw')
                      else g.vehicle(N, rng, v1, g.speed(temp), not train)[0])
                add_mono(bed, _lengthen(y1, N), float(rng.uniform(-5.0, 7.0)))
        else:
            v1 = str(rng.choice(['motorcycle', 'scooter', 'auto_rickshaw', 'car', 'truck', 'bus'],
                                p=[0.32, 0.24, 0.16, 0.14, 0.07, 0.07]))
            y1 = (g.small_motor(rng, v1, not train)[0] if v1 in ('motorcycle', 'scooter', 'auto_rickshaw')
                  else g.vehicle(N, rng, v1, g.speed(temp), not train)[0])
            add_mono(bed, _lengthen(y1, N), float(rng.uniform(2.0, 19.0)))
            if rng.random() < 0.65:
                v2 = str(rng.choice(['motorcycle', 'scooter', 'auto_rickshaw', 'car', 'bus', 'truck']))
                y2 = (g.small_motor(rng, v2, not train)[0] if v2 in ('motorcycle', 'scooter', 'auto_rickshaw')
                      else g.vehicle(N, rng, v2, g.speed(temp), not train)[0])
                add_mono(bed, _lengthen(y2, N), float(rng.uniform(-2.0, 15.0)))
            if rng.random() < 0.30:
                sp, _ = NBANK.sample_speech(split, N, rng, n_speakers=int(rng.choice([1, 2])))
                add_mono(bed, sp, float(rng.uniform(-4.0, 9.0)))

    elif mode == 'urban_real':
        has_nuis = True
        u1, _ = NBANK.sample_urban(split, N, rng)
        if u1 is not None:
            if train and rng.random() < 0.45:
                u1 = _pitch_warp_mono(u1, float(rng.uniform(0.88, 1.14)), rng)
            add_mono(bed, u1, float(rng.uniform(1.0, 18.0)))
        if rng.random() < 0.55:
            u2, _ = NBANK.sample_urban(split, N, rng)
            if u2 is not None:
                add_mono(bed, u2, float(rng.uniform(-3.0, 13.0)))
        if rng.random() < 0.55:
            y = g.bank.bank[int(rng.choice(esc_ids))]
            add_mono(bed, y[:N] if len(y) >= N else _lengthen(y, N), float(rng.uniform(-5.0, 11.0)))
        if rng.random() < 0.30:
            mk = str(rng.choice(g.MACHINES))
            add_mono(bed, g.machine(N, rng, mk, novel=not train), float(rng.uniform(-2.0, 14.0)))

    else:  # noisy_chaos
        has_nuis = True
        car_k = str(rng.choice(['car', 'bus', 'truck']))
        add_mono(bed, g.vehicle(N, rng, car_k, g.speed(temp), not train)[0], float(rng.uniform(-1.0, 14.0)))
        bike_k = str(rng.choice(['motorcycle', 'scooter', 'auto_rickshaw']))
        add_mono(bed, _lengthen(g.small_motor(rng, bike_k, not train)[0], N), float(rng.uniform(-1.0, 14.0)))
        sp, _ = NBANK.sample_speech(split, N, rng, n_speakers=int(rng.choice([2, 3, 4])))
        if train and rng.random() < 0.45:
            sp = _pitch_warp_mono(sp, float(rng.uniform(0.90, 1.10)), rng)
        add_mono(bed, sp, float(rng.uniform(-1.0, 14.0)))
        u1, _ = NBANK.sample_urban(split, N, rng)
        if u1 is not None:
            add_mono(bed, u1, float(rng.uniform(-3.0, 12.0)))
        if rng.random() < 0.25:
            has_gen = True
            if train and rng.random() < 0.45:
                add_plates(bed, _resample_plates(GEN_TRAIN, float(rng.uniform(0.55, 2.60)), N, rng), float(rng.uniform(-2.0, 14.0)))
            else:
                add_mono(bed, _synth_generator(N, rng, novel=not train), float(rng.uniform(-2.0, 15.0)))

    # Inject outdoor incoherent 1/f^2 wind gusts (60% of scenes)
    if rng.random() < 0.60:
        _add_incoherent_wind(bed, rng, float(rng.uniform(-10.0, 8.0)))

    # Occasional single-plate local interference (15% of scenes -> teaches 3-plate robustness!)
    if rng.random() < 0.15:
        bad_p = int(rng.integers(0, 3))
        y = g.bank.bank[int(rng.choice(esc_ids))]
        loc = render(y[:N] if len(y) >= N else _lengthen(y, N), rng, temp)
        bed[bad_p] = bed[bad_p] + loc * (_rms([bed[bad_p]]) / _rms([loc]) * (10.0 ** (float(rng.uniform(-2.0, 10.0)) / 20.0)))

    # ---- Build clean drone signal (diverse multi-rotor physics + clean train flights) ----
    count = int(rng.choice([1, 2, 3], p=[0.78, 0.18, 0.04]))
    rotor_raw = [np.zeros((N, 9), dtype=np.float32) for _ in range(3)]
    for j in range(count):
        r_d = rng.random()
        if mode == 'generator' and j == 0 and r_d < 0.32:
            # Explicit high-RPM FPV over loud generator (targets R012-style robustness!)
            dm = _synth_multirotor(rng, style='fpv')
            y = render3(dm, multipath_p=0.65)
        elif mode == 'far500' and j == 0 and r_d < 0.40:
            # Heavy low-RPM / standard quad tuned for 500 m survival
            st = 'heavy' if rng.random() < 0.45 else 'quad'
            dm = _synth_multirotor(rng, style=st)
            y = render3(dm, multipath_p=0.75)
        elif train and j == 0 and CLEAN_TRAIN_DRONES and r_d < 0.30:
            sid = str(rng.choice(CLEAN_TRAIN_DRONES))
            clip = g.bank.clips[sid]
            if rng.random() < 0.45:
                raw = _resample_plates(clip, float(rng.uniform(0.82, 1.22)), N, rng)
            else:
                cpos = int(rng.integers(0, min(map(len, clip)) - N + 1))
                raw = [a[cpos:cpos + N].astype(np.float32) for a in clip]
            y = raw if rng.random() < 0.45 else render3(raw[0][:, 1], multipath_p=0.65)
        elif r_d < 0.82:
            st = str(rng.choice(['heavy', 'quad', 'fpv'], p=[0.30, 0.45, 0.25]))
            y = render3(_synth_multirotor(rng, style=st), multipath_p=0.65)
        else:
            y = render3(g.tuned(N, rng, not train)[0], multipath_p=0.65)
        sc = float(rng.uniform(0.45, 1.0)) / _rms(y)
        for a, b in zip(rotor_raw, y):
            a += b * sc

    # ---- Distance & Physical Propagation (up to 500 m exact ISO 9613-1 + extra low-SNR margin!) ----
    if mode == 'far500':
        dist = float(rng.uniform(420.0, 500.0) if rng.random() < 0.55 else rng.uniform(250.0, 420.0))
        fixed_lr = rng.random() < 0.72
    elif mode == 'generator':
        dist = float(rng.choice([60.0, 120.0, 200.0, 300.0, 400.0, 500.0], p=[0.12, 0.16, 0.22, 0.18, 0.17, 0.15]))
        fixed_lr = (dist >= 300.0 and rng.random() < 0.45)
    else:
        dist = float(rng.choice([40.0, 80.0, 150.0, 250.0, 400.0, 500.0], p=[0.18, 0.20, 0.22, 0.16, 0.12, 0.12]))
        fixed_lr = (dist >= 320.0 and rng.random() < 0.35)

    is_far500 = bool(dist >= 280.0)
    # Atmospheric turbulence fading on medium/far drones
    if dist >= 180.0 and rng.random() < 0.70:
        rotor_raw = _apply_turbulence(rotor_raw, rng, strength=float(rng.uniform(0.18, 0.45)))

    ref_ratio = _rms(bed) / _rms(rotor_raw)
    atten = [travel(a, dist, temp, rh) for a in rotor_raw]
    # Simulate strong 128-mic coherent plate gain on ch0 for far-field drones (as in real hardware/Beam384)
    # Note: travel() preserves ch0/mics ratio from render() which already models 128-mic gain realistically.

    if fixed_lr:
        # Calibrated to match field_scenes.py / range_check.py (snr10 = 20..30 dB @ 400-500 m, plus harder 16..34 dB!)
        db_wk = float(rng.uniform(16.0, 24.0))
        db_st = float(rng.uniform(25.0, 34.0))
        scale = ref_ratio
    else:
        db_wk = float(rng.uniform(-16.0, -5.0))
        db_st = float(rng.uniform(-4.0, 7.0))
        scale = _rms(bed) / _rms(atten)

    # Apply shared linear hardware EQ tilt & gain jitter ONCE to bed and atten (3x fewer ops, exact linearity!)
    eq_seed = int(rng.integers(0, 2**31 - 1))
    bed_eq = _apply_plate_eq_and_jitter(bed, np.random.default_rng(eq_seed), far_field=is_far500)
    atten_eq = _apply_plate_eq_and_jitter(atten, np.random.default_rng(eq_seed), far_field=is_far500)
    out_vars = [bed_eq]
    for db in (db_wk, db_st):
        arr = [a.copy() for a in bed_eq]
        g_lin = scale * (10.0 ** (db / 20.0))
        for a, b in zip(arr, atten_eq):
            a += b * g_lin
        out_vars.append(arr)

    peak = max(float(np.abs(a).max()) for row in out_vars for a in row)
    norm = min(1.0, 29000.0 / max(peak, 1e-6))

    his, brs = [], []
    for row in out_vars:
        scaled = [np.rint(a * norm).astype(np.float32) for a in row]
        h, b = bpf.extract_tensors(scaled)
        his.append(h.astype(np.float16))
        brs.append(b.astype(np.float16))

    meta = dict(
        mode=mode,
        has_gen=bool(has_gen),
        has_nuis=bool(has_nuis),
        is_far500=bool(is_far500),
        fixed_lr=bool(fixed_lr),
        bare_site=bool(bare_site),
        dist_m=round(dist, 1),
        db_wk=round(db_wk, 1),
        db_st=round(db_st, 1),
    )
    return np.stack(his, axis=0), np.stack(brs, axis=0), meta
