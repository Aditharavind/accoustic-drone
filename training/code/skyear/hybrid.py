"""Causal binary presence detector combining the V3 CNN with the CPU spectral classifier."""
import hashlib
from pathlib import Path
import pickle

import numpy as np
from scipy.special import logit
import torch
from .model import DroneNet
from .presence import Alarm, WIN, HOP, FS, array_scores, extract


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def combine(cnn, forest, valid):
    # Forest probabilities can be exactly 0 or 1. Bound their influence before fusion.
    count = valid.sum(1)
    mean = np.divide(np.where(valid, cnn, 0.).sum(1), count, out=np.full(len(count), np.nan), where=count > 0)
    return (mean + logit(np.clip(forest, .01, .99))) / 2


def smooth(raw, alpha=.25):
    output = np.empty(len(raw))
    previous = np.nan
    for i, value in enumerate(raw):
        previous = value if not np.isfinite(previous) else alpha*value + (1-alpha)*previous
        output[i] = previous
    return output


class Hybrid:
    """Expects a trusted, locally built package. All state resets at session boundaries."""
    def __init__(self, config, device='cpu'):
        self.config = config
        self.device = device
        for key in ('forest', 'cnn'):
            if digest(config[key]) != config[key+'_sha256']:
                raise ValueError(f'{key} checkpoint changed. Rebuild and recalibrate the detector.')
        if config['forest'].endswith('.npz'):
            from .portable import BinaryForest
            self.forest = BinaryForest(config['forest'])
        else:
            with open(config['forest'], 'rb') as f:
                self.forest = pickle.load(f)['classifier']
        ck = torch.load(config['cnn'], map_location='cpu', weights_only=True)
        self.cnn = DroneNet(feat_kw=ck['feat_kw'], width=ck.get('width', 32))
        self.cnn.load_state_dict(ck['model'])
        self.cnn.to(device, memory_format=torch.channels_last).eval()

    @torch.inference_mode()
    def score(self, arrays):
        """Three [time,9] float arrays, or None for missing arrays. Retain later usable audio."""
        n = max([0] + [1+(len(x)-WIN)//HOP for x in arrays if x is not None])
        if n == 0:
            return np.array([]), np.empty((0, 3), bool), np.empty((0, 3))
        valid = np.zeros((n, 3), bool)
        lost = np.ones((n, 3))
        logits = np.zeros((n, 3))
        features = np.zeros((n, 3, self.forest.n_features_in_), dtype=np.float32)
        for j, x in enumerate(arrays):
            if x is None or len(x) < WIN:
                continue
            x = np.ascontiguousarray(x, dtype=np.float32)
            a, ok, drop = extract(x)
            features[:len(a), j] = a
            valid[:len(ok), j] = ok
            lost[:len(drop), j] = drop
            windows = torch.from_numpy(x).unfold(0, WIN, HOP)
            good = np.flatnonzero(ok)
            for i in range(0, len(good), 16):
                ix = good[i:i+16]
                logits[ix, j] = self.cnn(windows[ix].to(self.device)).cpu().numpy()
        forest = array_scores(self.forest, features, valid)
        return combine(logits, forest, valid), valid, lost

    def replay(self, arrays):
        raw, valid, lost = self.score(arrays)
        if not len(raw):
            yield dict(state='BLIND', alarm=False, alarm_onset=False, reason='No complete window')
            return
        vote = Alarm(self.config['threshold'])
        active = False
        for i, score in enumerate(smooth(raw, self.config['alpha'])):
            alarm = vote.update(score)
            count = int(valid[i].sum())
            state = 'BLIND' if count == 0 else ('DEGRADED' if count < 3 or lost[i].max() > .01 else 'OK')
            yield dict(t_s=(WIN+i*HOP)/FS, score=float(score) if np.isfinite(score) else None,
                       alarm=alarm, alarm_onset=alarm and not active, state=state, arrays_used=count,
                       max_gap_fraction=float(lost[i].max()))
            active = alarm
