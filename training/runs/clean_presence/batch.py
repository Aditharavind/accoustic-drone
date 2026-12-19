"""Site-specific acoustic interference rejection for the frozen presence hybrid."""
from collections import deque

import numpy as np
from scipy.fft import rfft
from scipy.ndimage import maximum_filter1d, uniform_filter1d

from .hybrid import Hybrid, smooth
from .presence import FS, WIN, HOP, window_view

# The site's generator produces a series of tones about 20.8 Hz apart.
# Use several orders together so one loud tone cannot trigger the penalty.
ORDERS = np.rint(np.arange(3, 13) * 20.8 * HOP / FS).astype(int)
TAPER = np.hanning(HOP).astype('f')


def evidence(samples):
    """Per two-second window, return machinery, broadband coherence and peak contrast (dB)."""
    n = len(samples) // HOP
    if n < WIN // HOP:
        return np.empty((0, 3))
    frames = samples[:n * HOP].reshape(n, HOP, 9)
    stats = []
    for i in range(0, n, 32):
        x = np.asarray(frames[i:i+32], dtype='f')
        x = np.nan_to_num(x, nan=0., posinf=0., neginf=0.)
        power = np.abs(rfft(x * TAPER[None, :, None], axis=1))**2
        mix = np.stack([power[:, :, 0], power[:, :, 1:].mean(2)], -1)
        db = 10 * np.log10(mix + 1e-8)
        contrast = db - uniform_filter1d(db, 31, axis=1)
        lines = maximum_filter1d(contrast[:, :200], 3, axis=1)[:, ORDERS]
        machinery = lines.clip(0, 20).mean((1, 2))
        # Plate mean relative to individual mics. Median across five 1 kHz
        # bands between 2 and 7 kHz rejects narrow interference.
        bands = mix[:, 1000:3500].reshape(len(x), 5, 500, 2).mean(2)
        ratio = 10 * np.log10((bands[:, :, 0]+1e-8)/(bands[:, :, 1]+1e-8))
        coherence = np.median(ratio, axis=1)
        # Off-axis sources can still provide strong upper-band tonal peaks.
        peaks = np.partition(contrast[:, 300:3000], -10, axis=1)[:, -10:].mean((1, 2))
        stats.append(np.stack([machinery, coherence, peaks], axis=1))
    return window_view(np.concatenate(stats), WIN // HOP, 1).mean(2)


def correction(arrays, valid):
    """Bounded penalty, never a veto. Use only healthy boards in this window."""
    support = np.full((*valid.shape, 3), -np.inf)
    for j, samples in enumerate(arrays):
        if samples is None or not valid[:, j].any():
            continue
        values = evidence(samples)
        support[:len(values), j] = values
    support[~valid] = -np.inf
    count = valid.sum(1)
    machinery = np.where(valid, support[:, :, 0], 0).sum(1) / count.clip(min=1)
    coherence, peaks = support[:, :, 1:].max(1).T
    # Incoherent noise on 128 microphones loses ~21 dB in the mean.
    # Gradually remove the penalty for broadband or tonal support.
    machine = np.clip((machinery - 8) / 2, 0, 1)
    diffuse = np.clip((-16 - coherence) / 5, 0, 1)
    weak = np.clip((15 - peaks) / 3, 0, 1)
    # Only penalize sustained interference. An off-axis flyby can move
    # between plates. A median over three seconds resists isolated spikes.
    recent = deque(maxlen=7)
    penalty = 1.6 * machine * diffuse * weak
    for i, value in enumerate(penalty):
        if not count[i]:
            recent.clear()
        else:
            recent.append(value)
            penalty[i] = np.median(recent)
    return penalty


def updates(raw, valid, lost, penalty, config):
    if not len(raw):
        yield dict(state='BLIND', alarm=False, alarm_onset=False, reason='No complete window')
        return
    scores = smooth(np.where(valid.any(1), raw - penalty, np.nan), config['alpha'])
    threshold = config['threshold']
    history = deque(maxlen=7)
    active = False
    for i, score in enumerate(scores):
        count = int(valid[i].sum())
        blind = not count or not np.isfinite(score)
        if blind:
            history.clear()
            alarm = False
        else:
            history.append(score - threshold)
            recent = list(history)[-5:]
            # Small hysteresis on release. Require two extra votes for
            # borderline starts. Strong signals still trigger at three seconds.
            normal = sum(x > (-.3 if active else 0.) for x in recent) >= 3
            confirmed = sum(x > .5 for x in recent) >= 3 or sum(x > 0 for x in history) >= 5
            alarm = normal and (active or confirmed)
        state = 'BLIND' if blind else ('DEGRADED' if count < 3 or lost[i].max() > .01 else 'OK')
        yield dict(t_s=(WIN+i*HOP)/FS, state=state, arrays_used=count,
                   max_gap_fraction=float(lost[i].max()), score=None if blind else float(score),
                   interference_penalty=None if blind else float(penalty[i]),
                   alarm=alarm, alarm_onset=alarm and not active)
        active = alarm


class CleanPresence(Hybrid):
    def replay(self, arrays):
        raw, valid, lost = self.score(arrays)
        yield from updates(raw, valid, lost, correction(arrays, valid), self.config)
