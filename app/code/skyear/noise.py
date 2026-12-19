"""External real-world noise bank (ESC-50: 2000 x 5 s clips, 50 everyday sound classes, CC BY-NC 3.0).

Our own backgrounds come from one site on a few dates. This bank adds other places and the classic acoustic
drone-detector false-alarm sources (chainsaw, engine, insects, vacuum cleaner, hand saw, rain, wind, ...).
It is added to drone AND non-drone training examples alike, so it carries no label information: the model has
to learn that these sounds are not drone evidence.

- ESC-50 folds 1-4 -> training bank; fold 5 -> held-out false-alarm test (eval_confusers.py).
- All 50 classes are used, incl. helicopter / airplane / engine / chainsaw as hard distractors (CONTEXT.md 11 B).
  Injection is symmetric (both classes), so they never become a label cue.
- Rendering (CONTEXT.md 11 B2): directional point sources (engines, aircraft, saws, birds, speech, ...) through
  render_array (realistic 128-mic sum beam + 8 mics, coherent); diffuse classes (wind, rain, sea waves,
  thunderstorm) incoherently: independent crops per mic, ch0 at the 128-mic sum-beam level (power / 128).
License note: ESC-50 is CC BY-NC 3.0, fine for R&D and the demo; for a commercial product replace it with
CC0 / CC BY noise (e.g. FSD50K CC0/CC BY subset) or own field recordings.
"""
from __future__ import annotations

import csv
import math
import os

import numpy as np
import torch

from .synth import FS, REALISM, render_array

SOURCE = dict(REALISM, alt_m=(1.0, 40.0))  # ground / low sources (saws, engines, dogs); aircraft up to 40 m

EXCLUDE_TRAIN: set = set()
DIFFUSE = {"wind", "rain", "sea_waves", "thunderstorm"}


def build(esc_dir: str, out: str):
    from math import gcd

    from scipy.io import wavfile
    from scipy.signal import butter, resample_poly, sosfiltfilt
    sos = butter(4, 20.0, "highpass", fs=FS, output="sos")
    clips, cats, folds = [], [], []
    for row in csv.DictReader(open(os.path.join(esc_dir, "meta", "esc50.csv"))):
        sr, x = wavfile.read(os.path.join(esc_dir, "audio", row["filename"]))
        x = x.astype(np.float64)
        x = x[:, 0] if x.ndim > 1 else x
        g = gcd(int(sr), FS)
        y = sosfiltfilt(sos, resample_poly(x, FS // g, int(sr) // g))
        y = y / max(np.sqrt(np.mean(y ** 2)), 1e-9)
        clips.append(y[: 5 * FS].astype(np.float16) if len(y) >= 5 * FS else
                     np.pad(y, (0, 5 * FS - len(y))).astype(np.float16))
        cats.append(row["category"])
        folds.append(int(row["fold"]))
    np.savez(out, clips=np.stack(clips), cats=np.array(cats), folds=np.array(folds))
    print("saved", out, len(clips), "clips")


class NoiseBank:
    def __init__(self, path: str, device="cpu", train: bool = True, test_fold: int = 5):
        d = np.load(path)
        keep = (d["folds"] != test_fold) & ~np.isin(d["cats"], list(EXCLUDE_TRAIN)) if train else \
            (d["folds"] == test_fold)
        self.clips = torch.from_numpy(d["clips"][keep])  # fp16, host RAM
        self.cats = d["cats"][keep]
        self.dev = device

    def _crops(self, idx, length):
        L = self.clips.shape[1]
        out = []
        for i in idx:
            c = self.clips[i]
            # avoid near-silent crops (ESC-50 clips are zero-padded to 5 s): try a few offsets, keep the loudest
            best, be = None, -1.0
            for _ in range(3):
                s = np.random.randint(0, L - length + 1)
                seg = c[s:s + length]
                e = float(seg.float().pow(2).mean())
                if e > be:
                    best, be = seg, e
            out.append(best)
        return torch.stack(out).to(self.dev).float()

    @torch.no_grad()
    def draw(self, n: int, length: int, n_mics: int = 8) -> torch.Tensor:
        return self.draw_idx(np.random.randint(0, len(self.clips), n), length, n_mics)

    @torch.no_grad()
    def draw_idx(self, idx, length: int, n_mics: int = 8) -> torch.Tensor:
        """Render the given clips like training does (directional vs diffuse); sources 1-40 m high."""
        idx = np.asarray(idx)
        x = render_array(self._crops(idx, length), n_mics=n_mics, max_dist_m=300.0, realism=SOURCE)
        dif = np.nonzero(np.isin(self.cats[idx], list(DIFFUSE)))[0]
        for j in dif:  # incoherent: independent crops of the same clip per mic; ch0 = 128 independent mics
            m = self._crops([idx[j]] * n_mics, length)
            m = m / m.pow(2).mean().sqrt().clamp(min=1e-9)
            x[j] = torch.cat([m.mean(0, keepdim=True) * math.sqrt(n_mics / 128.0), m])
        return x


if __name__ == "__main__":
    import sys
    build(sys.argv[1], sys.argv[2])
