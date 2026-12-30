"""Multi-resolution harmonic track, long-range comb, and generator-peeling engine.

Independent of the spatial direction estimator and frozen reference ensemble.
Uses all eight raw microphones plus the 128-microphone coherent plate mean (ch0)
without assuming phase synchronization between plates. No state across windows.
"""
import numpy as np
from scipy.fft import rfft
from scipy.ndimage import uniform_filter1d
from drone_bank import N_BANK, score_spectrum as _score_bank

FS = 16000
N = 4000
HOP = 2000
WIN_FULL = 32000
WIN_1S = 16000
HOP_1S = 8000

WINDOW = np.hanning(N).astype('f')
WINDOW_32 = np.hanning(WIN_FULL).astype('f')
WINDOW_16 = np.hanning(WIN_1S).astype('f')

# 4 Hz short-time STFT up to 7840 Hz (supports up to 920 Hz x 8th harmonic = 7360 Hz).
NBINS = 1960
# 0.5 Hz full-window FFT up to 3200 Hz (bin 6400).
NBINS_HR = 6400
# 1.0 Hz sub-window FFT up to 3200 Hz (bin 3200).
NBINS_1S = 3200

# 4 Hz STFT moving-pitch grid: 68-920 Hz at 1 Hz spacing (catches slow hexas and fast FPVs).
GRID = np.arange(68, 921, dtype=np.float32)
ORDERS = np.arange(1, 9, dtype=np.float32)
BINS = np.rint(GRID[:, None] * ORDERS / 4.0).astype(np.int32)
WEIGHTS = (ORDERS ** (-0.32)).astype(np.float32)
STEP = np.arange(-12, 13, dtype=np.int32)
FROM = np.clip(np.arange(len(GRID), dtype=np.int32)[:, None] + STEP, 0, len(GRID) - 1)
COST = (0.24 * np.abs(STEP) / (1.0 + GRID[:, None] * 0.006)
        + 0.032 * (STEP ** 2) / (1.0 + GRID[:, None] * 0.006)).astype('f')
INDEX = np.arange(len(GRID))
T = np.arange(15)
NUM = 20

# High-resolution 0.5 Hz long-range comb grid: 55-600 Hz @ 0.5 Hz, 601-950 Hz @ 1 Hz.
HR_GRID = np.concatenate([
    np.arange(55.0, 600.0, 0.5, dtype=np.float32),
    np.arange(600.0, 951.0, 1.0, dtype=np.float32),
])
HR_ORDERS = np.arange(1, 9, dtype=np.float32)
HR_BINS = np.rint(HR_GRID[:, None] * HR_ORDERS * 2.0).astype(np.int32)  # 0.5 Hz -> *2
HR_VALID_ORDER = HR_BINS < (NBINS_HR - 10)
HR_BINS_CLIP = np.clip(HR_BINS, 2, NBINS_HR - 10)
HR_WEIGHTS = (HR_ORDERS ** (-0.30)).astype(np.float32)
# Low-band 400 m survival weights (strongly favors 55-1200 Hz harmonics that survive 400 m air absorption).
HR_FREQ_MATRIX = HR_GRID[:, None] * HR_ORDERS[None, :]
HR_LOW_MASK = (HR_FREQ_MATRIX <= 1300.0) & HR_VALID_ORDER
HR_LOW_WEIGHTS = (HR_WEIGHTS[None, :] * np.where(HR_LOW_MASK, 1.0, 0.15) * HR_VALID_ORDER).astype(np.float32)
HR_FULL_WEIGHTS = (HR_WEIGHTS[None, :] * HR_VALID_ORDER).astype(np.float32)

# Stationary sub-68 Hz engine / generator comb grid (15-67.875 Hz @ 0.125 Hz).
# Fine 0.125 Hz spacing stays phase-locked through high harmonics (e.g. 20.83/25/30/50/60 Hz).
ENG_GRID = np.arange(15.0, 68.0, 0.125, dtype=np.float32)
ENG_ORDERS = np.arange(1, 13, dtype=np.float32)
ENG_BINS_HR = np.rint(ENG_GRID[:, None] * ENG_ORDERS * 2.0).astype(np.int32)  # max 68*12*2=1632
ENG_BINS_1S = np.rint(ENG_GRID[:, None] * ENG_ORDERS).astype(np.int32)        # max 816
ENG_WEIGHTS = np.array([0.45, 1.0, 1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55], dtype=np.float32)

# Total feature count: 57 fast-track + 45 high-res/coherence/peeled + 18 drone-permutation bank = 120.
N_FAST_FEATURES = 2 * NUM + 17
N_HR_FEATURES = 45
N_FEATURES = N_FAST_FEATURES + N_HR_FEATURES + N_BANK


def _local_contrast_db(power, outer, inner):
    db = 10.0 * np.log10(power + 1e-8)
    floor = (outer * uniform_filter1d(db, outer, axis=-1)
             - inner * uniform_filter1d(db, inner, axis=-1)) / float(outer - inner)
    return (db - floor).astype(np.float32, copy=False)


def _robust_plates(arr, axis=0):
    """0.7 * median + 0.3 * min across three plates: immune to single noisy plate."""
    ordered = np.sort(arr, axis=axis)
    if axis == 0:
        return (0.7 * ordered[1] + 0.3 * ordered[0]).astype(np.float32, copy=False), ordered
    return (0.7 * ordered[:, 1] + 0.3 * ordered[:, 0]).astype(np.float32, copy=False), ordered


def contrast(plates):
    """Per-plate 4 Hz dB above adjacent sidebands. Uses all 8 mics + ch0 low-freq boost.

    Accepts list/sequence of 3 arrays of shape (L, 9) with L >= 4000.
    Returns float32 array of shape (T_frames, 3, NBINS).
    """
    plates_arr = [np.asarray(a, dtype=np.float32) for a in plates]
    if (len(plates_arr) < 1
            or any(a.ndim != 2 or a.shape[1] < 9 or a.shape[0] < N or not np.isfinite(a).all()
                   for a in plates_arr)):
        raise ValueError('Expected finite microphone samples')
    # All 8 raw microphones (cols 1..8) and 128-mic coherent plate mean (col 0).
    mics = np.stack([a[:, 1:9].T for a in plates_arr])       # (P, 8, L)
    ch0 = np.stack([a[:, 0] for a in plates_arr])            # (P, L)
    xm = np.lib.stride_tricks.sliding_window_view(mics, N, axis=-1)[:, :, ::HOP]
    x0 = np.lib.stride_tricks.sliding_window_view(ch0, N, axis=-1)[:, ::HOP]
    pm = (np.abs(rfft(xm * WINDOW, axis=-1, workers=1)[..., :NBINS]) ** 2).mean(axis=1)
    p0 = (np.abs(rfft(x0 * WINDOW, axis=-1, workers=1)[..., :NBINS]) ** 2)
    cm = _local_contrast_db(pm, 25, 5)
    c0 = _local_contrast_db(p0, 25, 5)
    # Use max(8-mic, 128-mic ch0) below 640 Hz (bin 160) so low-freq far-field harmonics
    # benefit from the 128-mic array gain without high-freq off-axis broadside nulls.
    merged = cm.copy()
    merged[..., :160] = np.maximum(cm[..., :160], c0[..., :160])
    return np.ascontiguousarray(merged.transpose(1, 0, 2))


def trace(line):
    """Best contiguous pitch path, with bounded speed and a smoothness penalty."""
    wide = np.maximum(line[:, 1:-1], np.maximum(line[:, 2:], line[:, :-2]) - 0.95)
    comb = np.clip((wide[:, BINS - 1] - 3.0) / 10.0, 0.0, 1.0)
    v = comb * WEIGHTS
    score = v.sum(-1) - 0.85 * v.max(-1) + 0.24 * comb[:, :, 0]
    score += 0.18 * np.minimum(comb[:, :, ::2].sum(-1), comb[:, :, 1::2].sum(-1))
    back = np.empty_like(score, dtype=np.int32)
    best = score[0]
    for i in range(1, len(score)):
        prior = best[FROM] - COST
        j = prior.argmax(axis=1)
        back[i] = FROM[INDEX, j]
        best = score[i] + prior[INDEX, j]
    path = np.empty(len(score), dtype=np.int32)
    path[-1] = np.argmax(best)
    for i in range(len(path) - 1, 0, -1):
        path[i - 1] = back[i, path[i]]
    return path, comb[T, path], score[T, path]


def summarize(path, comb, score):
    hz = GRID[path]
    valid = comb >= 0.29
    count = valid.sum(-1)
    covered = (count >= 3) & valid[:, ::2].any(1) & valid[:, 1::2].any(1)
    mag = np.sqrt((comb ** 2).sum(-1))
    unit = comb / np.maximum(0.001, mag[:, None])
    similar = (unit[:-1] * unit[1:]).sum(-1)
    diff = np.diff(hz)
    mean = comb.mean(0)
    support = int(covered.sum())
    visible = bool(support >= 8 and covered[-3:].sum() >= 2 and score.mean() >= 0.86)
    extent = float(np.ptp(hz[covered])) if support else 0.0
    track = dict(
        hz=float(np.median(hz[-3:])),
        span_hz=extent,
        orders=int((valid.sum(0) >= 6).sum()),
        frames=support,
        signature=np.round(mean.astype(float), 3).tolist(),
        path_hz=[int(h) if good else None for h, good in zip(hz, covered)],
    )
    feats = [
        score.mean(), score.std(), score[-4:].mean(), support / 15.0, count.mean(),
        count.std(), similar.mean(), mean.max(), mean[0], mean[1], mean[2:4].mean(),
        mean[4:].mean(), np.std(hz), np.mean(np.abs(diff)), np.mean(np.abs(np.diff(diff))),
        np.mean(diff == 0), hz.mean(), np.mean(mag), np.std(mag), extent,
    ]
    return feats, track if visible else None


def _analyze_fast(lines, eng_f0=0.0, eng_score=0.0):
    """Two-pass DP pitch tracker on 4 Hz contrast, optionally peeling a sub-68 Hz stationary engine."""
    if lines.shape != (15, 3, NBINS) or not np.isfinite(lines).all():
        raise ValueError('BPF analysis requires 15 healthy frames on three plates')
    ordered = np.sort(lines, axis=1)
    x = ordered[:, 1, :] * 0.7 + ordered[:, 0, :] * 0.3
    path, comb, score = trace(x)
    first, p = summarize(path, comb, score)

    residue = x.copy()
    mask = np.clip(BINS[path][..., None] + np.arange(-2, 3), 0, NBINS - 1)
    ii, jj = np.nonzero(comb > 0.17)
    residue[ii[:, None], mask[ii, jj]] = 0.0

    stationary = np.partition(x, 3, axis=0)[3]
    std_t = x.std(axis=0)
    # If a stationary low-frequency engine (e.g. 20.83/25/30/50/60 Hz generator) is active,
    # peel only its stationary harmonic multiples before Pass 2 so a drone comb emerges cleanly.
    if eng_score > 1.35 and eng_f0 >= 15.0:
        max_k = min(65, int(2800.0 / eng_f0))
        ks = np.arange(1, max_k + 1, dtype=np.float32)
        ebins = np.rint(ks * eng_f0 / 4.0).astype(np.int32)
        ebins = ebins[(ebins >= 2) & (ebins < NBINS - 3)]
        for b in ebins:
            sl = slice(b - 1, b + 2)
            # Only peel bins that are genuinely stationary (low std relative to steady contrast).
            if stationary[b] > 2.5 and std_t[b] < 2.6:
                residue[:, sl] = np.minimum(residue[:, sl], 0.0)

    residue -= 0.55 * np.maximum(0.0, stationary)[None, :]
    other, comb2, score2 = trace(residue)
    second, q = summarize(other, comb2, score2)

    salience = np.clip(x[:, 18:1500] - 5.0, 0.0, 18.0)
    strength = salience.mean(0)
    summary = [
        strength.mean(), strength.max(), strength.std(), (strength > 3.0).mean(),
        np.abs(np.diff(salience, axis=0)).mean(), np.std(salience, axis=0).mean(),
        (stationary[18:1500] > 5.0).mean(), np.mean(np.abs(ordered[:, 2] - ordered[:, 0])),
    ]
    for band in (salience[:, :100], salience[:, 100:340], salience[:, 340:]):
        summary.extend([band.mean(), band.mean(0).max(), np.abs(np.diff(band, axis=0)).mean()])
    features = np.array(first + second + summary, dtype='f')
    assert len(features) == N_FAST_FEATURES
    if p and q:
        common = [(a, b) for a, b in zip(p['path_hz'], q['path_hz']) if a and b]
        if common and sum(min(abs(a - b), abs(2 * a - b), abs(a - 2 * b)) <= max(12.0, 0.035 * max(a, b))
                          for a, b in common) >= 0.60 * len(common):
            q = None
    return features, [t for t in (p, q) if t is not None], x


def analyze(lines):
    """Backwards-compatible fast-track analysis on precomputed 4 Hz contrast."""
    feats, tracks, _ = _analyze_fast(lines)
    return feats, tracks


def sequence(spectrum):
    return np.stack([analyze(spectrum[i:i + 15])[0] for i in range(0, len(spectrum) - 14, 4)])


def _hr_comb_score(spec, weights, floor_db=2.8, span_db=10.0):
    """Evaluate 0.5 Hz harmonic comb across HR_GRID. Returns (scores, comb_vals)."""
    # Pool ±1 bin (±0.5 Hz) with mild penalty to tolerate slight inharmonicity / drift.
    wide = np.empty_like(spec)
    wide[0] = spec[0]
    wide[-1] = spec[-1]
    wide[1:-1] = np.maximum(spec[1:-1], np.maximum(spec[2:], spec[:-2]) - 0.75)
    comb = np.clip((wide[HR_BINS_CLIP] - floor_db) / span_db, 0.0, 1.0) * HR_VALID_ORDER
    v = comb * weights
    # Discount single strongest line so an isolated beep/hum cannot fake a comb.
    s = v.sum(axis=-1) - 0.85 * v.max(axis=-1) + 0.22 * comb[:, 0] * weights[:, 0]
    # Reward having both odd and even harmonics (rejects simple octave noise).
    s += 0.18 * np.minimum(comb[:, ::2].sum(axis=-1), comb[:, 1::2].sum(axis=-1))
    return s.astype(np.float32), comb.astype(np.float32)


def _second_distinct(scores, best_idx):
    """Best comb score excluding ±4.5% neighborhood and 2x/0.5x octave aliases of best_idx."""
    f0 = HR_GRID[best_idx]
    alias = ((np.abs(HR_GRID - f0) <= np.maximum(6.0, 0.045 * f0))
             | (np.abs(HR_GRID - 2.0 * f0) <= np.maximum(10.0, 0.05 * 2.0 * f0))
             | (np.abs(2.0 * HR_GRID - f0) <= np.maximum(8.0, 0.05 * f0)))
    masked = np.where(alias, -1e9, scores)
    idx2 = int(np.argmax(masked))
    return idx2, float(max(0.0, masked[idx2]))


def _hr_dynamics(f0, comb_row, hr_best, coh_hr, c1s, hr_ord):
    """Extract micro-wander, multi-rotor sideband shoulder, AM, coherence & plate agreement."""
    valid_orders = np.flatnonzero(comb_row >= 0.22)
    if len(valid_orders) == 0:
        valid_orders = np.array([int(np.argmax(comb_row))])
    ks = HR_ORDERS[valid_orders]
    bins_hr = np.clip(np.rint(f0 * ks * 2.0).astype(np.int32), 8, NBINS_HR - 10)
    bins_1s = np.clip(np.rint(f0 * ks).astype(np.int32), 4, NBINS_1S - 5)

    # 1. Peak-to-shoulder ratio at 0.5 Hz resolution:
    #    Multi-rotor drones have slightly mismatched rotors producing ±1.5..±3.5 Hz sidebands;
    #    single-shaft generators produce razor-sharp delta-like peaks.
    peaks = []
    shoulders = []
    cohs = []
    plate_agrees = []
    for b in bins_hr:
        pk = float(hr_best[b - 1:b + 2].max())
        sh_l = hr_best[b - 7:b - 2].mean()
        sh_r = hr_best[b + 3:b + 8].mean()
        sh = 0.5 * float(sh_l + sh_r)
        peaks.append(pk)
        shoulders.append(sh)
        cohs.append(float(coh_hr[b - 1:b + 2].max()))
        # Plate agreement: min / max across 3 plates at this harmonic bin
        pmin = float(hr_ord[0, b - 1:b + 2].max())
        pmax = float(hr_ord[2, b - 1:b + 2].max())
        plate_agrees.append(max(0.0, pmin) / max(1.0, pmax))

    peak_mean = float(np.mean(peaks))
    shoulder_mean = float(np.mean(shoulders))
    shoulder_ratio = float(np.clip(shoulder_mean / max(1.5, peak_mean), -1.0, 1.5))
    coh_mean = float(np.mean(cohs))
    coh_max = float(np.max(cohs))
    plate_agree = float(np.mean(plate_agrees))

    # 2. Sub-Hz micro-wander & harmonic AM across the three overlapping 1.0 s frames:
    shifts_hz = []
    shifts_pct = []
    am_vals = []
    for k, b1 in zip(ks, bins_1s):
        sub = c1s[:, b1 - 3:b1 + 4]  # (3, 7) covering ±3 Hz around k*f0
        pos = np.argmax(sub, axis=1)
        amps = sub[np.arange(3), pos]
        # Parabolic sub-bin interpolation when not on boundary
        fine = pos.astype(np.float32)
        for fi in range(3):
            pi = int(pos[fi])
            if 1 <= pi <= 5:
                y0, y1, y2 = float(sub[fi, pi - 1]), float(sub[fi, pi]), float(sub[fi, pi + 1])
                denom = (y0 - 2.0 * y1 + y2)
                if abs(denom) > 1e-5:
                    fine[fi] += float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5))
        df = np.abs(np.diff(fine)).mean()
        shifts_hz.append(float(df / k))
        shifts_pct.append(float(100.0 * df / max(30.0, float(k * f0))))
        am_vals.append(float(amps.std() / max(1.5, float(amps.mean()))))

    return (
        shoulder_ratio,
        float(np.median(shifts_hz)),
        float(np.median(shifts_pct)),
        float(np.mean(am_vals)),
        coh_mean,
        coh_max,
        plate_agree,
    )


def extract_window_with_match(plates):
    """Full multi-resolution BPF + 8,640-permutation drone bank analysis for a 2-second window.

    Returns:
      features:   float32 array of shape (N_FEATURES,) = (120,)
      tracks:     list of 0..2 UI track dicts
      tensors:    (hi_res[10, 1536], broad[6, 768]) float32 arrays for LRNet v4
      bank_match: dict describing best matched drone class, pitch, blade count & range profile
    """
    plates_arr = [np.asarray(a, dtype=np.float32) for a in plates]
    if (len(plates_arr) != 3
            or any(a.shape != (WIN_FULL, 9) or not np.isfinite(a).all() for a in plates_arr)):
        raise ValueError('BPF extraction requires three finite (32000, 9) plate arrays')

    # Stack channels: ch0 = (3, 32000), mics = (3, 8, 32000)
    ch0 = np.stack([a[:, 0] for a in plates_arr])
    mics = np.stack([a[:, 1:9].T for a in plates_arr])

    # ---- 1. Full 2.0 s High-Resolution FFT (0.5 Hz bins, 0..3200 Hz) ----
    p0_hr = np.abs(rfft(ch0 * WINDOW_32, axis=-1, workers=1)[:, :NBINS_HR]) ** 2
    pm_hr = (np.abs(rfft(mics * WINDOW_32, axis=-1, workers=1)[..., :NBINS_HR]) ** 2).mean(axis=1)
    c0_hr = _local_contrast_db(p0_hr, 55, 7)
    cm_hr = _local_contrast_db(pm_hr, 55, 7)
    hr0, hr0_ord = _robust_plates(c0_hr, axis=0)
    hrm, hrm_ord = _robust_plates(cm_hr, axis=0)
    hr_best_plates = np.maximum(c0_hr, cm_hr)
    hr_best, hr_ord = _robust_plates(hr_best_plates, axis=0)

    # Spatial coherence excess: 128-mic ch0 / 8-mic mean minus local ±15 Hz floor.
    coh_db = 10.0 * np.log10((p0_hr + 1e-8) / (pm_hr + 1e-8))
    coh_floor = (55.0 * uniform_filter1d(coh_db, 55, axis=-1)
                 - 7.0 * uniform_filter1d(coh_db, 7, axis=-1)) / 48.0
    coh_rel = (coh_db - coh_floor).astype(np.float32, copy=False)
    coh_hr, _ = _robust_plates(coh_rel, axis=0)

    # ---- 2. Three Overlapping 1.0 s FFTs (1.0 Hz bins, [0..1s], [0.5..1.5s], [1..2s]) ----
    x0_1s = np.lib.stride_tricks.sliding_window_view(ch0, WIN_1S, axis=-1)[:, ::HOP_1S]     # (3, 3, 16000)
    xm_1s = np.lib.stride_tricks.sliding_window_view(mics, WIN_1S, axis=-1)[:, :, ::HOP_1S] # (3, 8, 3, 16000)
    p0_1s = np.abs(rfft(x0_1s * WINDOW_16, axis=-1, workers=1)[..., :NBINS_1S]) ** 2        # (3, 3, 3200)
    pm_1s = (np.abs(rfft(xm_1s * WINDOW_16, axis=-1, workers=1)[..., :NBINS_1S]) ** 2).mean(axis=1)
    c0_1s = _local_contrast_db(p0_1s, 29, 5)
    cm_1s = _local_contrast_db(pm_1s, 29, 5)
    c1s_plates = np.maximum(c0_1s, cm_1s)  # (3 plates, 3 frames, 3200)
    c1s, _ = _robust_plates(c1s_plates, axis=0)  # (3 frames, 3200)
    c1s_min = c1s.min(axis=0)
    c1s_max = c1s.max(axis=0)
    c1s_diff = np.abs(np.diff(c1s, axis=0)).mean(axis=0)

    # ---- 3. Sub-68 Hz Stationary Engine / Generator Detector ----
    # Evaluates persistent 1s contrast + 0.5 Hz contrast on 15-67.5 Hz fundamentals.
    eng_pers = np.clip((c1s_min[ENG_BINS_1S] - 2.5) / 10.0, 0.0, 1.0)
    eng_inst = np.clip((hr_best[ENG_BINS_HR] - 3.0) / 10.0, 0.0, 1.0)
    eng_comb = 0.6 * eng_pers + 0.4 * eng_inst
    eng_scores = (eng_comb * ENG_WEIGHTS).sum(axis=-1) - 0.85 * (eng_comb * ENG_WEIGHTS).max(axis=-1)
    eng_idx = int(np.argmax(eng_scores))
    eng_f0 = float(ENG_GRID[eng_idx])
    eng_score = float(eng_scores[eng_idx])

    # Measure engine sharpness, temporal lock, and fraction of 60-1200 Hz tonal energy explained.
    eb_hr = ENG_BINS_HR[eng_idx]
    eb_1s = ENG_BINS_1S[eng_idx]
    eng_pks = hr_best[eb_hr]
    eng_sh = 0.5 * (hr_best[eb_hr - 4] + hr_best[eb_hr + 4])
    eng_sharpness = float(np.mean(eng_pks - eng_sh))
    eng_diff = float(np.mean(c1s_diff[eb_1s]))
    eng_stability = float(eng_score / (0.5 + eng_diff))

    # Build stationary-engine mask on 0.5 Hz spectrum for peeling.
    hr_peeled = hr_best.copy()
    tot_tonal = float(np.clip(hr_best[120:2400] - 3.0, 0.0, 20.0).sum()) + 1e-5
    explained = 0.0
    if eng_score > 1.25:
        max_k = min(150, int(3150.0 / eng_f0))
        ks = np.arange(1, max_k + 1, dtype=np.float32)
        ebins = np.rint(ks * eng_f0 * 2.0).astype(np.int32)
        ebins = ebins[(ebins >= 4) & (ebins < NBINS_HR - 5)]
        for b in ebins:
            b1 = min(NBINS_1S - 2, b // 2)
            # Only peel lines that are truly stationary in 1s frames.
            if c1s_min[b1] > 2.2 and c1s_diff[b1] < max(1.8, 0.35 * c1s_min[b1]):
                if 120 <= b < 2400:
                    explained += float(np.clip(hr_best[b - 2:b + 3] - 3.0, 0.0, 20.0).sum())
                hr_peeled[b - 2:b + 3] = np.minimum(hr_peeled[b - 2:b + 3], 0.0)
    eng_explained_frac = float(np.clip(explained / tot_tonal, 0.0, 1.0))

    # Also compute pure moving / dynamic high-res contrast (maps 1s max - 0.70 * 1s min to 0.5 Hz grid).
    dyn_1s = np.maximum(0.0, c1s_max - 0.70 * c1s_min)
    hr_dyn = np.repeat(dyn_1s, 2)[:NBINS_HR]

    # ---- 4. High-Resolution Long-Range Harmonic Comb Evaluation ----
    # Spatially-coherent low-frequency spectrum: rewards far-field coherent plane waves over diffuse noise.
    hr_coh_boost = hr0 + 1.2 * np.clip(coh_hr, 0.0, 8.0)
    sc_all, cb_all = _hr_comb_score(hr_best, HR_FULL_WEIGHTS)
    sc_ch0, cb_ch0 = _hr_comb_score(hr0, HR_LOW_WEIGHTS, floor_db=2.2, span_db=9.0)
    sc_coh, _ = _hr_comb_score(hr_coh_boost, HR_LOW_WEIGHTS, floor_db=3.0, span_db=11.0)
    sc_peel, cb_peel = _hr_comb_score(hr_peeled, HR_FULL_WEIGHTS)
    sc_dyn, cb_dyn = _hr_comb_score(hr_dyn, HR_FULL_WEIGHTS, floor_db=1.8, span_db=8.0)

    def _stats(scores):
        idx = int(np.argmax(scores))
        val = float(scores[idx])
        med = float(np.median(scores))
        iqr = max(0.08, float(np.quantile(scores, 0.85) - med))
        z = float(np.clip((val - med) / iqr, 0.0, 25.0))
        _, val2 = _second_distinct(scores, idx)
        return idx, val, z, val2

    i_all, v_all, z_all, v2_all = _stats(sc_all)
    i_ch0, v_ch0, z_ch0, v2_ch0 = _stats(sc_ch0)
    _, v_coh, z_coh, _ = _stats(sc_coh)
    i_peel, v_peel, z_peel, v2_peel = _stats(sc_peel)
    i_dyn, v_dyn, z_dyn, _ = _stats(sc_dyn)

    f_all = float(HR_GRID[i_all])
    f_ch0 = float(HR_GRID[i_ch0])
    f_peel = float(HR_GRID[i_peel])
    f_dyn = float(HR_GRID[i_dyn])

    # Extract rich physical dynamics on BOTH the best overall high-res comb AND the peeled comb!
    dyn_all = _hr_dynamics(f_all, cb_all[i_all], hr_best, coh_hr, c1s, hr_ord)
    dyn_peel = _hr_dynamics(f_peel, cb_peel[i_peel], hr_peeled, coh_hr, c1s, hr_ord)

    # Order support & spectral band distribution for the best ch0 (400m) and peeled combs
    cb_c = cb_ch0[i_ch0]
    cb_p = cb_peel[i_peel]
    n_ord_ch0 = float((cb_c >= 0.25).sum())
    n_ord_peel = float((cb_p >= 0.25).sum())
    odd_even_peel = float(min(cb_p[::2].sum(), cb_p[1::2].sum()))
    low_ratio_ch0 = float(cb_c[:3].mean() / max(0.05, cb_c.mean()))

    # Band-wise narrowband peak SNR in 0.5 Hz spectrum (50-200, 200-500, 500-1200, 1200-3200 Hz)
    b_50_200 = float(np.quantile(hr0[100:400], 0.985))
    b_200_500 = float(np.quantile(hr_best[400:1000], 0.99))
    b_500_1200 = float(np.quantile(hr_best[1000:2400], 0.992))
    b_1200_3200 = float(np.quantile(hrm[2400:6400], 0.995))
    # Peeled band peaks (drone presence over generator!)
    bp_200_1200 = float(np.quantile(hr_peeled[400:2400], 0.992))
    bp_1200_3200 = float(np.quantile(hr_peeled[2400:6400], 0.995))
    # Overall coherence excess in top 400 m band (60-1000 Hz)
    coh_top_low = float(np.quantile(coh_hr[120:2000], 0.98))

    hr_features = np.array([
        # Engine / generator descriptors (6)
        eng_f0, eng_score, eng_sharpness, eng_diff, eng_stability, eng_explained_frac,
        # High-res all comb (4)
        v_all, z_all, v2_all, f_all,
        # High-res ch0 128-mic long-range 400m comb + coherent comb (8)
        v_ch0, z_ch0, v2_ch0, f_ch0, n_ord_ch0, low_ratio_ch0, v_coh, z_coh,
        # High-res generator-peeled comb (6)
        v_peel, z_peel, v2_peel, f_peel, n_ord_peel, odd_even_peel,
        # Dynamic moving high-res comb (3)
        v_dyn, z_dyn, f_dyn,
        # Micro-dynamics on best overall comb (7)
        *dyn_all,
        # Micro-dynamics on generator-peeled comb (4 key stats: shoulder, wander_pct, am, coh)
        dyn_peel[0], dyn_peel[2], dyn_peel[3], dyn_peel[4],
        # Band-wise high-res peak SNR & coherence (7)
        b_50_200, b_200_500, b_500_1200, b_1200_3200, bp_200_1200, bp_1200_3200, coh_top_low,
    ], dtype=np.float32)
    assert len(hr_features) == N_HR_FEATURES

    # ---- 5. Short-Time 4 Hz Moving-Pitch Tracker (with generator-aware Pass 2!) ----
    xm_4 = np.lib.stride_tricks.sliding_window_view(mics, N, axis=-1)[:, :, ::HOP]
    x0_4 = np.lib.stride_tricks.sliding_window_view(ch0, N, axis=-1)[:, ::HOP]
    pm_4 = (np.abs(rfft(xm_4 * WINDOW, axis=-1, workers=1)[..., :NBINS]) ** 2).mean(axis=1)
    p0_4 = (np.abs(rfft(x0_4 * WINDOW, axis=-1, workers=1)[..., :NBINS]) ** 2)
    cm_4 = _local_contrast_db(pm_4, 25, 5)
    c0_4 = _local_contrast_db(p0_4, 25, 5)
    merged_4 = cm_4.copy()
    merged_4[..., :160] = np.maximum(cm_4[..., :160], c0_4[..., :160])
    lines_4 = np.ascontiguousarray(merged_4.transpose(1, 0, 2))
    fast_features, tracks, x4 = _analyze_fast(lines_4, eng_f0=eng_f0, eng_score=eng_score)

    # ---- 5b. Parametric 8,640-Permutation Multi-Drone Matched-Filter Bank (<3 ms CPU) ----
    bank_features, bank_match = _score_bank(hr0, hrm, hr_best, hr_peeled, coh_hr, eng_score=eng_score)

    features = np.concatenate([fast_features, hr_features, bank_features]).astype(np.float32, copy=False)
    assert len(features) == N_FEATURES and np.isfinite(features).all()

    # ---- 6. Build Multi-Resolution CNN Tensors (zero extra FFTs!) ----
    # Tensor A: Ultra-high-res 1.0 Hz [10, 1536] covering 30..1566 Hz (bins 60..3132 at 0.5 Hz).
    # Preserves 1 Hz narrowband combs for 500 m range + adds line sharpness and inter-plate spread.
    sl_hr = slice(60, 60 + 1536 * 2)      # 3072 bins @ 0.5 Hz -> (1536, 2)
    sl_1s = slice(30, 30 + 1536)          # 1536 bins @ 1.0 Hz -> (1536,)
    # Local ±2 Hz narrowband line sharpness (distinguishes razor-sharp combs from broadband humps)
    hr_sh_l = hr_best[56:56 + 1536 * 2]
    hr_sh_r = hr_best[64:64 + 1536 * 2]
    hr_sharp = hr_best[sl_hr] - 0.5 * (hr_sh_l + hr_sh_r)
    # Inter-plate spread (distant 500 m plane wave hits all 3 plates uniformly; nearby noise varies)
    hr_spread = hr_ord[2, sl_hr] - hr_ord[0, sl_hr]
    hi_res = np.stack([
        hr0[sl_hr].reshape(1536, 2).max(axis=1) / 10.0,
        hrm[sl_hr].reshape(1536, 2).max(axis=1) / 10.0,
        hr_best[sl_hr].reshape(1536, 2).mean(axis=1) / 10.0,
        coh_hr[sl_hr].reshape(1536, 2).max(axis=1) / 6.0,
        hr_ord[0, sl_hr].reshape(1536, 2).max(axis=1) / 10.0,
        c1s_diff[sl_1s] / 6.0,
        c1s_min[sl_1s] / 10.0,
        hr_peeled[sl_hr].reshape(1536, 2).max(axis=1) / 10.0,
        hr_sharp.reshape(1536, 2).max(axis=1) / 8.0,
        hr_spread.reshape(1536, 2).mean(axis=1) / 10.0,
    ], axis=0)
    hi_res = np.clip(hi_res, -5.0, 5.0).astype(np.float32)

    # Tensor B: Broadband 8 Hz [6, 768] covering 40..6184 Hz (bins 10..1546 at 4 Hz)
    sl_4 = slice(10, 10 + 768 * 2)
    x4_mics, _ = _robust_plates(cm_4.transpose(1, 0, 2), axis=1)
    # Overall spectral shape residual from 8-mic log power (removes flat mic EQ)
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

    return features, tracks, (hi_res, broad), bank_match


def extract_window(plates):
    """Backwards-compatible 3-tuple wrapper returning (features[120], tracks, (hi_res, broad))."""
    features, tracks, tensors, _ = extract_window_with_match(plates)
    return features, tracks, tensors


def extract_bank_only(plates):
    """Fast exact 18-dim drone-permutation bank features matching extract_window bit-for-bit."""
    plates_arr = [np.asarray(a, dtype=np.float32) for a in plates]
    ch0 = np.stack([a[:, 0] for a in plates_arr])
    mics = np.stack([a[:, 1:9].T for a in plates_arr])

    p0_hr = np.abs(rfft(ch0 * WINDOW_32, axis=-1, workers=1)[:, :NBINS_HR]) ** 2
    pm_hr = (np.abs(rfft(mics * WINDOW_32, axis=-1, workers=1)[..., :NBINS_HR]) ** 2).mean(axis=1)
    c0_hr = _local_contrast_db(p0_hr, 55, 7)
    cm_hr = _local_contrast_db(pm_hr, 55, 7)
    hr0, _ = _robust_plates(c0_hr, axis=0)
    hrm, _ = _robust_plates(cm_hr, axis=0)
    hr_best, _ = _robust_plates(np.maximum(c0_hr, cm_hr), axis=0)

    coh_db = 10.0 * np.log10((p0_hr + 1e-8) / (pm_hr + 1e-8))
    coh_floor = (55.0 * uniform_filter1d(coh_db, 55, axis=-1)
                 - 7.0 * uniform_filter1d(coh_db, 7, axis=-1)) / 48.0
    coh_hr, _ = _robust_plates((coh_db - coh_floor).astype(np.float32, copy=False), axis=0)

    x0_1s = np.lib.stride_tricks.sliding_window_view(ch0, WIN_1S, axis=-1)[:, ::HOP_1S]
    xm_1s = np.lib.stride_tricks.sliding_window_view(mics, WIN_1S, axis=-1)[:, :, ::HOP_1S]
    p0_1s = np.abs(rfft(x0_1s * WINDOW_16, axis=-1, workers=1)[..., :NBINS_1S]) ** 2
    pm_1s = (np.abs(rfft(xm_1s * WINDOW_16, axis=-1, workers=1)[..., :NBINS_1S]) ** 2).mean(axis=1)
    c1s, _ = _robust_plates(np.maximum(_local_contrast_db(p0_1s, 29, 5),
                                       _local_contrast_db(pm_1s, 29, 5)), axis=0)
    c1s_min = c1s.min(axis=0)
    c1s_diff = np.abs(np.diff(c1s, axis=0)).mean(axis=0)

    eng_pers = np.clip((c1s_min[ENG_BINS_1S] - 2.5) / 10.0, 0.0, 1.0)
    eng_inst = np.clip((hr_best[ENG_BINS_HR] - 3.0) / 10.0, 0.0, 1.0)
    eng_comb = 0.6 * eng_pers + 0.4 * eng_inst
    eng_scores = (eng_comb * ENG_WEIGHTS).sum(axis=-1) - 0.85 * (eng_comb * ENG_WEIGHTS).max(axis=-1)
    eng_idx = int(np.argmax(eng_scores))
    eng_f0 = float(ENG_GRID[eng_idx])
    eng_score = float(eng_scores[eng_idx])

    hr_peeled = hr_best.copy()
    if eng_score > 1.25:
        max_k = min(150, int(3150.0 / eng_f0))
        ks = np.arange(1, max_k + 1, dtype=np.float32)
        ebins = np.rint(ks * eng_f0 * 2.0).astype(np.int32)
        ebins = ebins[(ebins >= 4) & (ebins < NBINS_HR - 5)]
        for b in ebins:
            b1 = min(NBINS_1S - 2, b // 2)
            if c1s_min[b1] > 2.2 and c1s_diff[b1] < max(1.8, 0.35 * c1s_min[b1]):
                hr_peeled[b - 2:b + 3] = np.minimum(hr_peeled[b - 2:b + 3], 0.0)
    feats, _ = _score_bank(hr0, hrm, hr_best, hr_peeled, coh_hr, eng_score=eng_score)
    return feats


def extract_tensors(plates):
    """Fast exact (hi_res[10, 1536], broad[6, 768]) matching extract_window bit-for-bit without DP tracking."""
    plates_arr = [np.asarray(a, dtype=np.float32) for a in plates]
    if (len(plates_arr) != 3
            or any(a.shape != (WIN_FULL, 9) or not np.isfinite(a).all() for a in plates_arr)):
        raise ValueError('BPF extraction requires three finite (32000, 9) plate arrays')
    ch0 = np.stack([a[:, 0] for a in plates_arr])
    mics = np.stack([a[:, 1:9].T for a in plates_arr])

    p0_hr = np.abs(rfft(ch0 * WINDOW_32, axis=-1, workers=1)[:, :NBINS_HR]) ** 2
    pm_hr = (np.abs(rfft(mics * WINDOW_32, axis=-1, workers=1)[..., :NBINS_HR]) ** 2).mean(axis=1)
    c0_hr = _local_contrast_db(p0_hr, 55, 7)
    cm_hr = _local_contrast_db(pm_hr, 55, 7)
    hr0, _ = _robust_plates(c0_hr, axis=0)
    hrm, _ = _robust_plates(cm_hr, axis=0)
    hr_best, hr_ord = _robust_plates(np.maximum(c0_hr, cm_hr), axis=0)

    coh_db = 10.0 * np.log10((p0_hr + 1e-8) / (pm_hr + 1e-8))
    coh_floor = (55.0 * uniform_filter1d(coh_db, 55, axis=-1)
                 - 7.0 * uniform_filter1d(coh_db, 7, axis=-1)) / 48.0
    coh_hr, _ = _robust_plates((coh_db - coh_floor).astype(np.float32, copy=False), axis=0)

    x0_1s = np.lib.stride_tricks.sliding_window_view(ch0, WIN_1S, axis=-1)[:, ::HOP_1S]
    xm_1s = np.lib.stride_tricks.sliding_window_view(mics, WIN_1S, axis=-1)[:, :, ::HOP_1S]
    p0_1s = np.abs(rfft(x0_1s * WINDOW_16, axis=-1, workers=1)[..., :NBINS_1S]) ** 2
    pm_1s = (np.abs(rfft(xm_1s * WINDOW_16, axis=-1, workers=1)[..., :NBINS_1S]) ** 2).mean(axis=1)
    c1s, _ = _robust_plates(np.maximum(_local_contrast_db(p0_1s, 29, 5),
                                       _local_contrast_db(pm_1s, 29, 5)), axis=0)
    c1s_min = c1s.min(axis=0)
    c1s_diff = np.abs(np.diff(c1s, axis=0)).mean(axis=0)

    eng_pers = np.clip((c1s_min[ENG_BINS_1S] - 2.5) / 10.0, 0.0, 1.0)
    eng_inst = np.clip((hr_best[ENG_BINS_HR] - 3.0) / 10.0, 0.0, 1.0)
    eng_comb = 0.6 * eng_pers + 0.4 * eng_inst
    eng_scores = (eng_comb * ENG_WEIGHTS).sum(axis=-1) - 0.85 * (eng_comb * ENG_WEIGHTS).max(axis=-1)
    eng_idx = int(np.argmax(eng_scores))
    eng_f0 = float(ENG_GRID[eng_idx])
    eng_score = float(eng_scores[eng_idx])

    hr_peeled = hr_best.copy()
    if eng_score > 1.25:
        max_k = min(150, int(3150.0 / eng_f0))
        ks = np.arange(1, max_k + 1, dtype=np.float32)
        ebins = np.rint(ks * eng_f0 * 2.0).astype(np.int32)
        ebins = ebins[(ebins >= 4) & (ebins < NBINS_HR - 5)]
        for b in ebins:
            b1 = min(NBINS_1S - 2, b // 2)
            if c1s_min[b1] > 2.2 and c1s_diff[b1] < max(1.8, 0.35 * c1s_min[b1]):
                hr_peeled[b - 2:b + 3] = np.minimum(hr_peeled[b - 2:b + 3], 0.0)

    xm_4 = np.lib.stride_tricks.sliding_window_view(mics, N, axis=-1)[:, :, ::HOP]
    x0_4 = np.lib.stride_tricks.sliding_window_view(ch0, N, axis=-1)[:, ::HOP]
    pm_4 = (np.abs(rfft(xm_4 * WINDOW, axis=-1, workers=1)[..., :NBINS]) ** 2).mean(axis=1)
    p0_4 = (np.abs(rfft(x0_4 * WINDOW, axis=-1, workers=1)[..., :NBINS]) ** 2)
    cm_4 = _local_contrast_db(pm_4, 25, 5)
    c0_4 = _local_contrast_db(p0_4, 25, 5)
    merged_4 = cm_4.copy()
    merged_4[..., :160] = np.maximum(cm_4[..., :160], c0_4[..., :160])
    lines_4 = np.ascontiguousarray(merged_4.transpose(1, 0, 2))
    ord4 = np.sort(lines_4, axis=1)
    x4 = ord4[:, 1, :] * 0.7 + ord4[:, 0, :] * 0.3

    sl_hr = slice(60, 60 + 1536 * 2)
    sl_1s = slice(30, 30 + 1536)
    hr_sharp = hr_best[sl_hr] - 0.5 * (hr_best[56:56 + 1536 * 2] + hr_best[64:64 + 1536 * 2])
    hr_spread = hr_ord[2, sl_hr] - hr_ord[0, sl_hr]
    hi_res = np.stack([
        hr0[sl_hr].reshape(1536, 2).max(axis=1) / 10.0,
        hrm[sl_hr].reshape(1536, 2).max(axis=1) / 10.0,
        hr_best[sl_hr].reshape(1536, 2).mean(axis=1) / 10.0,
        coh_hr[sl_hr].reshape(1536, 2).max(axis=1) / 6.0,
        hr_ord[0, sl_hr].reshape(1536, 2).max(axis=1) / 10.0,
        c1s_diff[sl_1s] / 6.0,
        c1s_min[sl_1s] / 10.0,
        hr_peeled[sl_hr].reshape(1536, 2).max(axis=1) / 10.0,
        hr_sharp.reshape(1536, 2).max(axis=1) / 8.0,
        hr_spread.reshape(1536, 2).mean(axis=1) / 10.0,
    ], axis=0)
    hi_res = np.clip(hi_res, -5.0, 5.0).astype(np.float32)

    sl_4 = slice(10, 10 + 768 * 2)
    x4_mics, _ = _robust_plates(cm_4.transpose(1, 0, 2), axis=1)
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


def extract_sequence(plates):
    """Run extract_window over every 0.5 s hop (8000 samples) of a full recording."""
    n = min(len(a) for a in plates)
    feats, hrs, brds = [], [], []
    for i in range(0, n - WIN_FULL + 1, 8000):
        f, _, (h, b) = extract_window([a[i:i + WIN_FULL] for a in plates])
        feats.append(f); hrs.append(h); brds.append(b)
    return np.stack(feats), np.stack(hrs), np.stack(brds)
