"""Physics-informed spectral features (torch, runs on GPU or CPU).

Input  x: [B, 9, T] float  (ch0 = 128-mic sum beam, ch1..8 = single mics)
Output feats: [B, 4, F, N]
         0  sum-beam spectrum, whitened (dB above local spectral floor) / 10
         1  mean single-mic spectrum, whitened / 10
         2  spatial coherence |mean_i X_i|^2 / mean_i |X_i|^2, rescaled to 0..1
            (acoustic sources ~ coherent, wind/self-noise ~ incoherent)
         3  sum-beam level relative to the window median / 20
       harm:  [B, F0, N] harmonic-sum evidence: mean over k=1..K of the whitened
              spectrum at k*f0, for f0 on a grid (rotor blade-pass combs)
Whitening against a running median across frequency removes gain, broadband
wind rumble and spectral tilt, and keeps narrow tonal peaks (rotor harmonics).
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

FS = 16000


class FeatureExtractor(torch.nn.Module):
    def __init__(self, n_fft=4096, hop=1024, fmin=50.0, fmax=4000.0, floor_hz=60.0,
                 f0_min=60.0, f0_max=600.0, f0_step=2.0, n_harm=8, use_level=True, f0_log=False,
                 harm_norm="mean"):
        super().__init__()
        self.kw = dict(n_fft=n_fft, hop=hop, fmin=fmin, fmax=fmax, floor_hz=floor_hz, f0_min=f0_min, f0_max=f0_max,
                       f0_step=f0_step, n_harm=n_harm, use_level=use_level, f0_log=f0_log, harm_norm=harm_norm)
        self.harm_norm = harm_norm
        self.use_level = use_level  # False: zero the broadband level channel (site-ambient shortcut)
        self.n_fft, self.hop = n_fft, hop
        self.bin_hz = FS / n_fft
        self.b0 = int(math.ceil(fmin / self.bin_hz))
        self.b1 = int(fmax / self.bin_hz) + 1
        k = int(round(floor_hz / self.bin_hz))
        self.k = k + 1 if k % 2 == 0 else k
        self.register_buffer("win", torch.hann_window(n_fft), persistent=False)
        if f0_log:  # relative step f0_step % (e.g. 1 %): covers 35 Hz heavy-lift to 1.5 kHz FPV evenly
            n = int(math.log(f0_max / f0_min) / math.log(1 + f0_step / 100)) + 1
            f0 = f0_min * (1 + f0_step / 100) ** torch.arange(n, dtype=torch.float32)
        else:
            f0 = torch.arange(f0_min, f0_max + 1e-6, f0_step)
        idx = torch.round(f0[:, None] * torch.arange(1, n_harm + 1)[None, :] / self.bin_hz).long() - self.b0
        nf = self.b1 - self.b0
        valid = (idx >= 0) & (idx < nf)
        self.register_buffer("h_idx", idx.clamp(0, nf - 1), persistent=False)
        self.register_buffer("h_valid", valid.float(), persistent=False)
        self.register_buffer("f0_grid", f0, persistent=False)
        self.n_bins = nf

    def _median_freq(self, L):  # L [B, F, N] -> running median along F
        p = self.k // 2
        Lp = F.pad(L.transpose(1, 2), (p, p), mode="replicate")  # [B, N, F+2p]
        med = Lp.unfold(2, self.k, 1).median(dim=-1).values  # [B, N, F]
        return med.transpose(1, 2)

    def forward(self, x):
        B, C, T = x.shape
        X = torch.stft(x.reshape(B * C, T).float(), self.n_fft, self.hop, window=self.win,
                       center=False, return_complex=True)[:, self.b0:self.b1]
        nF, N = X.shape[1], X.shape[2]
        X = X.reshape(B, C, nF, N)
        eps = 1e-6
        P0 = X[:, 0].abs().square()
        Xm = X[:, 1:]
        M = Xm.shape[1]
        Pm = Xm.abs().square().mean(1)
        coh = Xm.mean(1).abs().square() / (Pm + eps)
        coh = ((coh * M - 1) / (M - 1)).clamp(0, 1)
        L0 = 10 * torch.log10(P0 + eps)
        Lm = 10 * torch.log10(Pm + eps)
        W0 = L0 - self._median_freq(L0)
        Wm = Lm - self._median_freq(Lm)
        lvl = L0 - L0.flatten(1).median(dim=1).values[:, None, None]
        if not self.use_level:
            lvl = torch.zeros_like(lvl)
        feats = torch.stack([W0 / 10, Wm / 10, coh, lvl / 20], 1)
        harm = self.harmonic(W0)
        return feats, harm

    def harmonic(self, W):  # W [B, F, N] whitened dB
        Wp = F.max_pool1d(W.clamp(min=0).transpose(1, 2).reshape(-1, 1, W.shape[1]), 3, 1, 1)
        Wp = Wp.reshape(W.shape[0], W.shape[2], W.shape[1]).transpose(1, 2)  # [B, F, N]
        g = Wp[:, self.h_idx, :]  # [B, F0, K, N]
        v = self.h_valid[None, :, :, None]
        g = g * v
        kv = self.h_valid.sum(1)[None, :, None].clamp(min=1)
        mean = g.sum(2) / kv  # [B, F0, N]
        if self.harm_norm != "robust":
            return mean
        # v4 (CONTEXT.md 11 A2): a true rotor comb has most harmonics present incl. k=1..3. Sub-harmonic
        # candidates (f0/2, f0/3: every 2nd/3rd harmonic empty) and high-f0 candidates with few harmonics under
        # fmax (noise spikes) are penalised.
        pres = ((g > 3.0).float() * v).sum(2) / kv
        k3 = v[:, :, :3]
        low = ((g[:, :, :3] > 3.0).float() * k3).sum(2) / k3.sum(2).clamp(min=1)
        few = (kv / 6.0).clamp(max=1.0).sqrt()  # WIDE: every f0 has >= 4 harmonics below fmax
        return mean * pres.sqrt() * (0.5 + 0.5 * low) * few


# Market-wide preset: agricultural octo (BPF ~25 Hz) .. FPV racing (BPF ~1.5 kHz), band to 7 kHz
WIDE_V3 = dict(fmin=20.0, fmax=7000.0, f0_min=22.0, f0_max=1500.0, f0_step=1.0, f0_log=True, n_harm=10,
               use_level=False)
# v4: same grid + robust comb score (old checkpoints keep their own saved feat_kw -> unchanged behaviour)
WIDE = dict(WIDE_V3, harm_norm="robust")
BASE = dict(use_level=False)


def physics_score(harm: torch.Tensor) -> torch.Tensor:
    """Model-free harmonic detector score: best f0's time-averaged comb evidence (dB)."""
    return harm.mean(-1).max(-1).values
