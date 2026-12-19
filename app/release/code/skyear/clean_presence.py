"""Site-specific acoustic interference rejection for the frozen presence hybrid."""
from collections import deque

import numpy as np
from scipy.fft import rfft
from scipy.ndimage import maximum_filter1d, uniform_filter1d

from .hybrid import Hybrid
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
    return 1.6 * machine * diffuse * weak


class DecisionState:
    """One per stream. All temporal state is discarded on loss of usable audio."""
    def __init__(self, config):
        self.threshold = config['threshold']
        self.alpha = config['alpha']
        if not np.isfinite(self.threshold) or not 0 < self.alpha <= 1:
            raise ValueError('Invalid threshold or smoothing factor')
        self.penalties = deque(maxlen=7)
        self.history = deque(maxlen=7)
        self.reset()

    def reset(self):
        self.penalties.clear()
        self.history.clear()
        self.previous = None
        self.active = False

    def step(self, t, raw, valid, lost, penalty):
        count = int(valid.sum())
        if not count or not np.isfinite(raw) or not np.isfinite(penalty):
            self.reset()
            state, score, applied, onset = 'BLIND', None, None, False
        else:
            # Reject isolated changes in generator contrast over the last three seconds.
            self.penalties.append(penalty)
            applied = float(np.median(self.penalties))
            score = float(raw) - applied
            if self.previous is not None:
                score = self.alpha * score + (1-self.alpha) * self.previous
            self.previous = score
            self.history.append(score - self.threshold)
            recent = list(self.history)[-5:]
            # Use a lower release threshold and two extra votes for borderline starts.
            normal = sum(x > (-.3 if self.active else 0.) for x in recent) >= 3
            confirmed = sum(x > .5 for x in recent) >= 3 or sum(x > 0 for x in self.history) >= 5
            alarm = normal and (self.active or confirmed)
            onset = alarm and not self.active
            self.active = alarm
            state = 'DEGRADED' if count < 3 or lost.max() > .01 else 'OK'
        return dict(t_s=t, state=state, arrays_used=count, max_gap_fraction=float(lost.max()),
                    score=score, interference_penalty=applied, alarm=self.active, alarm_onset=onset)


def updates(raw, valid, lost, penalty, config):
    if not len(raw):
        yield dict(state='BLIND', alarm=False, alarm_onset=False, reason='No complete window')
        return
    state = DecisionState(config)
    for i, value in enumerate(raw):
        yield state.step((WIN+i*HOP)/FS, value, valid[i], lost[i], penalty[i])


class CleanPresence(Hybrid):
    def replay(self, arrays):
        raw, valid, lost = self.score(arrays)
        yield from updates(raw, valid, lost, correction(arrays, valid), self.config)

    def step(self, state, t, arrays):
        """Score one fresh window of 32,000 samples per available board."""
        if len(arrays) != 3 or any(x is not None and x.shape != (WIN, 9) for x in arrays):
            raise ValueError('Expected three [32000,9] arrays or None for missing boards')
        raw, valid, lost = self.score(arrays)
        if not len(raw):
            return state.step(t, np.nan, np.zeros(3, bool), np.ones(3), 0.)
        return state.step(t, raw[0], valid[0], lost[0], correction(arrays, valid)[0])
