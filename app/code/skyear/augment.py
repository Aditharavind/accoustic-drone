"""GPU augmentations that model real-world conditions.

All operate on raw audio [B, 9, T] (ch0 = 128-mic sum beam, ch1..8 = single mics).
  rpm_shift      resample a drone clip (0.8..1.25x): other RPMs / prop sizes / drone types
  range_atten    extra distance: spherical spreading + ISO 9613-1 air absorption (20 C, 70 % RH)
  wind           gusty low-frequency turbulence, incoherent across mics; on the 128-mic
                 sum beam it is reduced by sqrt(128) as physics dictates
  mic_dropout    dead mics; packet_loss zero-filled gaps (what the parser does on drops)
  sensor_noise   small Gaussian floor; gain   random overall gain
"""
from __future__ import annotations

import math

import numpy as np
import torch

FS = 16000
N_MIC_FULL = 128
# ISO 9613-1 / 9613-2 table, air absorption dB/km at 20 C, 70 % RH
_ABS_F = np.array([63, 125, 250, 500, 1000, 2000, 4000, 8000], float)
_ABS_DB_KM = np.array([0.1, 0.3, 1.1, 2.8, 5.0, 9.0, 22.9, 76.6])


def absorption_db_per_m(f_hz: np.ndarray) -> np.ndarray:
    f = np.clip(f_hz, _ABS_F[0], _ABS_F[-1])
    return np.exp(np.interp(np.log(f), np.log(_ABS_F), np.log(_ABS_DB_KM))) / 1000.0


def rpm_shift(x: torch.Tensor, factor: torch.Tensor, out_len: int) -> torch.Tensor:
    """Per-sample resampling by `factor` (>1 raises pitch). Linear interpolation."""
    B, C, T = x.shape
    t = torch.arange(out_len, device=x.device, dtype=torch.float32)[None, :] * factor[:, None]
    t = t.clamp(max=T - 1.001)
    i0 = t.floor().long()
    w = (t - i0).unsqueeze(1)
    i0 = i0.unsqueeze(1).expand(B, C, out_len)
    a = torch.gather(x, 2, i0)
    b = torch.gather(x, 2, (i0 + 1).clamp(max=T - 1))
    return a * (1 - w) + b * w


def range_atten(x: torch.Tensor, extra_db: torch.Tensor, ref_m: float = 10.0) -> torch.Tensor:
    """Move the source further away: extra spreading loss `extra_db` (dB) from a reference
    distance `ref_m`, plus the air absorption over the added path."""
    B, C, T = x.shape
    r = ref_m * torch.pow(10.0, extra_db / 20.0)            # new distance
    dr = (r - ref_m).clamp(min=0)
    f = np.fft.rfftfreq(T, 1 / FS)
    a = torch.tensor(absorption_db_per_m(f), device=x.device, dtype=torch.float32)  # [Fr]
    gain_db = -(extra_db[:, None] + a[None, :] * dr[:, None])  # [B, Fr]
    Xf = torch.fft.rfft(x.float(), dim=-1) * torch.pow(10.0, gain_db / 20.0)[:, None, :]
    return torch.fft.irfft(Xf, n=T, dim=-1)


def wind(B: int, C: int, T: int, device, gen=None) -> torch.Tensor:
    """Unit-RMS (on single mics) synthetic wind. Incoherent across mics."""
    n = torch.randn(B, C, T, device=device, generator=gen)
    Nf = torch.fft.rfft(n, dim=-1)
    f = torch.fft.rfftfreq(T, 1 / FS, device=device)[None, None, :]
    fc = torch.empty(B, 1, 1, device=device).uniform_(20, 250, generator=gen)
    p = torch.empty(B, 1, 1, device=device).uniform_(1.5, 3.0, generator=gen)
    shape = 1.0 / torch.pow(1 + (f / fc).square(), p / 2)
    shape[..., 0] = 0
    w = torch.fft.irfft(Nf * shape, n=T, dim=-1)
    # gusts: slow log-normal envelope, 0.1..2 Hz
    k = max(T // 4000, 2)
    env = torch.randn(B, 1, k + 2, device=device, generator=gen)
    env = torch.nn.functional.interpolate(env, size=T, mode="linear", align_corners=False)
    depth = torch.empty(B, 1, 1, device=device).uniform_(0.2, 1.0, generator=gen)
    w = w * torch.exp(depth * env)
    w = w / w[:, 1:].pow(2).mean(dim=(1, 2), keepdim=True).sqrt().clamp(min=1e-8)
    w[:, 0] = w[:, 0] / math.sqrt(N_MIC_FULL)  # 128 incoherent mics averaged in the sum beam
    return w


def rms(x: torch.Tensor) -> torch.Tensor:  # rms over single mics, [B]
    return x[:, 1:].float().pow(2).mean(dim=(1, 2)).sqrt().clamp(min=1e-6)


def mic_dropout(x: torch.Tensor, p: float = 0.1) -> torch.Tensor:
    m = (torch.rand(x.shape[0], x.shape[1], 1, device=x.device) > p).float()
    m[:, 0] = 1.0
    return x * m


def packet_loss(x: torch.Tensor, p: float = 0.2, max_len: int = 400) -> torch.Tensor:
    B, C, T = x.shape
    for b in torch.nonzero(torch.rand(B) < p).flatten().tolist():
        for _ in range(np.random.randint(1, 4)):
            L = np.random.randint(4, max_len)
            s = np.random.randint(0, T - L)
            x[b, :, s:s + L] = 0
    return x
