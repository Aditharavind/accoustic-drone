"""CPU features for binary acoustic presence. Each row is one causal 2 s decision."""
from collections import deque
import numpy as np
from scipy.fft import rfft
from scipy.ndimage import maximum_filter1d, uniform_filter1d

FS = 16000
WIN, HOP = 32000, 8000
NFFT, STEP = 4096, 1000
FRAMES = 1 + (WIN - NFFT) // STEP
TAPER = np.hanning(NFFT).astype(np.float32)
NF = int(7000 * NFFT / FS) + 1
GRID = np.geomspace(25, 1500, 641)
LINES = np.rint(GRID[:, None] * np.arange(1, 13) * NFFT / FS).astype(int)
VALID = LINES < NF - 1
INDEX = np.minimum(LINES, NF - 1)
# Emphasize lower orders without requiring an audible fundamental.
WEIGHTS = VALID * np.arange(1, 13, dtype=float) ** -0.5
WEIGHTS /= np.sqrt((WEIGHTS**2).sum(1, keepdims=True))
WEIGHTS = WEIGHTS.astype(np.float32)
BANDS = ((80, 7000), (80, 1200), (1200, 3500), (3500, 7000))


def window_view(x, width, step):
    return np.lib.stride_tricks.sliding_window_view(x, width, axis=0)[::step]


def health(samples):
    """[time, 9] -> usable mask and gap fraction per decision. Float16 cache rounds full scale to 32768."""
    mics = samples[:, 1:]
    silent = (mics == 0).all(axis=1)
    lost = window_view(silent, WIN, HOP).mean(1)
    clipped = window_view((np.abs(mics) >= 32767).mean(1), WIN, HOP).mean(1)
    valid = window_view(np.isfinite(mics).all(1), WIN, HOP).all(1)
    alive = np.any(window_view(mics, WIN, HOP).std(axis=2, dtype=np.float32) >= 1, axis=1)
    return valid & alive & (lost <= 0.10) & (clipped <= 0.01), lost


def spectra(samples):
    # Compute each overlapping spectrum once. Keep the plate average and mic power separate.
    x = window_view(samples, NFFT, STEP)
    power = []
    for start in range(0, len(x), 96):
        p = np.abs(rfft(x[start:start + 96] * TAPER, axis=-1)[..., :NF]) ** 2
        power.append(np.stack([p[:, 0], p[:, 1:].mean(1)], 1))
    logp = 10 * np.log10(np.concatenate(power) + 1e-7)
    # Local contrast removes smooth changes in microphone gain and broadband level.
    return np.clip(logp - uniform_filter1d(logp, 25, axis=-1, mode='reflect'), -20, 25)


def summarize(contrast):
    """Features contain neither raw level nor the frequency/location of the winning comb."""
    result = []
    for x in contrast.transpose(1, 0, 2):
        avg = window_view(x, FRAMES, HOP // STEP).mean(-1)
        peak = maximum_filter1d(avg, 3, axis=1)
        lines = np.maximum(0, peak[:, INDEX]) * VALID
        # Penalize candidates due to just one loud spectral line.
        strength = (np.minimum(lines, 12) * WEIGHTS).sum(-1)
        best = strength.argmax(1)
        winner = lines[np.arange(len(lines)), best]
        result.extend([strength.max(1), strength.max(1) - np.median(strength, axis=1),
                       np.sort(winner, axis=1)[:, -3], (winner > 4).sum(1),
                       np.partition(strength, -12, axis=1)[:, -12]])
        # Instantaneous comb evidence also survives changes of RPM within a decision.
        frame_peaks = maximum_filter1d(x, 3, axis=1)
        values = []
        for start in range(0, len(x), 96):
            peaks = np.clip(frame_peaks[start:start + 96, INDEX], 0, 12)
            values.append((peaks * WEIGHTS).sum(-1).max(1))
        dynamic = window_view(np.concatenate(values), FRAMES, HOP // STEP)
        result.extend([dynamic.mean(1), dynamic.std(1), dynamic.min(1)])
        for lo, hi in BANDS:
            band = slice(round(lo * NFFT / FS), round(hi * NFFT / FS))
            a = avg[:, band]
            maxima = (a == peak[:, band])
            top = np.partition(a, -8, axis=1)[:, -8:]
            p = window_view(x[:, band].max(axis=1), FRAMES, HOP // STEP)
            result.extend([top.mean(1), top.max(1), (maxima & (a > 5)).sum(1),
                           np.square(a.clip(0, 15)).mean(1), p.mean(1), p.std(1)])
    return np.stack(result, axis=1).astype(np.float32)


def extract(samples):
    if samples.ndim != 2 or samples.shape[1] != 9 or len(samples) < WIN:
        raise ValueError('Expected at least two seconds of [time, 9] audio')
    samples = np.asarray(samples, dtype=np.float32)
    good, lost = health(samples)
    features = summarize(spectra(np.nan_to_num(samples, nan=0., posinf=0., neginf=0.)))[:len(good)]
    return features, good, lost


class Alarm:
    def __init__(self, threshold, m=3, n=5):
        if not np.isfinite(threshold) or not 1 <= m <= n:
            raise ValueError('Invalid threshold or alarm voting parameters')
        self.threshold, self.m = threshold, m
        self.history = deque(maxlen=n)

    def update(self, score):
        if not np.isfinite(score):
            self.history.clear()
            return False
        self.history.append(score > self.threshold)
        return bool(sum(self.history) >= self.m)


def array_scores(classifier, features, valid):
    """Fuse only usable array measurements. A blind update stays unavailable."""
    p = np.full(valid.shape, np.nan)
    if valid.any():
        p[valid] = classifier.predict_proba(features[valid])[:, 1]
    n = valid.sum(axis=1)
    return np.divide(np.nansum(p, 1), n, out=np.full(len(n), np.nan), where=n > 0)


def decisions(scores, threshold):
    vote = Alarm(threshold)
    return np.array([vote.update(v) for v in scores], dtype=bool)
