"""DroneNet: small two-branch CNN on physics-informed features."""
from __future__ import annotations

import torch
import torch.nn as nn

from .features import FeatureExtractor


def block(ci, co, k, pool):
    return nn.Sequential(nn.Conv2d(ci, co, k, padding=(k[0] // 2, k[1] // 2)), nn.BatchNorm2d(co), nn.GELU(),
                         nn.MaxPool2d(pool) if pool else nn.Identity())


class DroneNet(nn.Module):
    """Input raw audio [B, 9, T] -> drone logit [B].

    Branch 1 sees the whitened spectrogram + spatial coherence (texture, tones, wind cues).
    Branch 2 sees harmonic-sum evidence over a fundamental-frequency grid (rotor combs),
    which is what lets it carry over to drones it was not trained on.
    """

    def __init__(self, feat_kw: dict | None = None, width: int = 32, dropout: float = 0.3):
        super().__init__()
        self.fe = FeatureExtractor(**(feat_kw or {}))
        w = width
        self.spec = nn.Sequential(block(4, w, (7, 3), (3, 1)), block(w, 2 * w, (5, 3), (3, 2)),
                                  block(2 * w, 3 * w, (3, 3), (3, 2)), block(3 * w, 4 * w, (3, 3), None))
        self.harm = nn.Sequential(block(1, w, (5, 3), (2, 1)), block(w, 2 * w, (5, 3), None))
        self.head = nn.Sequential(nn.Linear(8 * w + 4 * w, 128), nn.GELU(), nn.Dropout(dropout), nn.Linear(128, 1))

    def forward(self, x, return_feats=False):
        feats, harm = self.fe(x)
        s = self.spec(feats)                      # [B, 4w, F', N']
        s = s.mean(-1)                            # over time
        s = torch.cat([s.mean(-1), s.amax(-1)], 1)
        h = self.harm(harm.unsqueeze(1)).mean(-1)  # [B, 2w, F0']
        h = torch.cat([h.mean(-1), h.amax(-1)], 1)
        logit = self.head(torch.cat([s, h], 1)).squeeze(1)
        return (logit, harm) if return_feats else logit
