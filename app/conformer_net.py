"""SkyEar v10 Log-Frequency + Channel Normalization + Hybrid CNN-Conformer.

Takes the exact same (hi [B, 10, 1536] @ 1 Hz, br [B, 6, 768] @ 8 Hz) inputs as LRNet v4,
warps both onto shift-invariant log-frequency grids, applies per-channel normalization
(InstanceNorm1d + local contrast), extracts local harmonic ridges with a residual CNN stem,
and models cross-harmonic global structure with a 3-layer Conformer encoder.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

HI_CH = 10
HI_WIDTH = 1536
BR_CH = 6
BR_WIDTH = 768
N_OUT = 4


def _log_freq_matrix(n_in: int, df: float, f_min: float, f_max: float, n_out: int) -> torch.Tensor:
    """Linear-to-log-frequency triangular/linear interpolation matrix [n_in, n_out]."""
    log_f = np.geomspace(f_min, f_max, n_out)
    pos = np.clip(log_f / df, 0.0, n_in - 1.0001)
    lo = np.floor(pos).astype(np.int64)
    hi = np.minimum(lo + 1, n_in - 1)
    frac = (pos - lo).astype(np.float32)
    mat = np.zeros((n_in, n_out), dtype=np.float32)
    cols = np.arange(n_out)
    mat[lo, cols] += 1.0 - frac
    mat[hi, cols] += frac
    return torch.from_numpy(mat)


class ChannelNormBlock(nn.Module):
    """Per-channel normalization along the log-frequency axis + local spectral contrast."""

    def __init__(self, channels: int):
        super().__init__()
        self.norm = nn.InstanceNorm1d(channels, affine=True, eps=1e-5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Remove broad site/city EQ on the first channel and normalize all channels
        smooth = F.avg_pool1d(x[:, :1], kernel_size=15, stride=1, padding=7, count_include_pad=False)
        x_eq = torch.cat([x[:, :1] - smooth, x[:, 1:]], dim=1)
        return self.norm(x_eq)


class ResConvBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, kernel: int = 5, stride: int = 1, dilation: int = 1):
        super().__init__()
        pad = (kernel // 2) * dilation
        self.conv1 = nn.Conv1d(c_in, c_out, kernel, stride=stride, padding=pad, dilation=dilation, bias=False)
        self.bn1 = nn.BatchNorm1d(c_out)
        self.conv2 = nn.Conv1d(c_out, c_out, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(c_out)
        self.skip = (nn.Sequential(nn.Conv1d(c_in, c_out, 1, stride=stride, bias=False), nn.BatchNorm1d(c_out))
                     if (c_in != c_out or stride != 1) else nn.Identity())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        return F.silu(h + self.skip(x))


class ConformerBlock(nn.Module):
    """Compact Macaron-style Conformer block (FFN -> MHSA -> Depthwise Conv -> FFN)."""

    def __init__(self, d_model: int = 128, n_heads: int = 4, conv_kernel: int = 7, ffn_mult: int = 2, dropout: float = 0.1):
        super().__init__()
        d_ff = d_model * ffn_mult
        self.ff1_norm = nn.LayerNorm(d_model)
        self.ff1 = nn.Sequential(nn.Linear(d_model, d_ff), nn.SiLU(), nn.Dropout(dropout), nn.Linear(d_ff, d_model), nn.Dropout(dropout))

        self.attn_norm = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.attn_drop = nn.Dropout(dropout)

        self.conv_norm = nn.LayerNorm(d_model)
        self.pw1 = nn.Conv1d(d_model, 2 * d_model, 1)
        self.dw = nn.Conv1d(d_model, d_model, conv_kernel, padding=conv_kernel // 2, groups=d_model, bias=False)
        self.conv_bn = nn.BatchNorm1d(d_model)
        self.pw2 = nn.Conv1d(d_model, d_model, 1)
        self.conv_drop = nn.Dropout(dropout)

        self.ff2_norm = nn.LayerNorm(d_model)
        self.ff2 = nn.Sequential(nn.Linear(d_model, d_ff), nn.SiLU(), nn.Dropout(dropout), nn.Linear(d_ff, d_model), nn.Dropout(dropout))
        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D]
        x = x + 0.5 * self.ff1(self.ff1_norm(x))
        h = self.attn_norm(x)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + self.attn_drop(attn_out)
        c = self.conv_norm(x).transpose(1, 2)               # [B, D, T]
        c = F.glu(self.pw1(c), dim=1)
        c = F.silu(self.conv_bn(self.dw(c)))
        c = self.conv_drop(self.pw2(c)).transpose(1, 2)
        x = x + c
        x = x + 0.5 * self.ff2(self.ff2_norm(x))
        return self.final_norm(x)


class LogFreqConformer(nn.Module):
    def __init__(self, d_model: int = 128, n_layers: int = 3, n_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.register_buffer("hi_warp", _log_freq_matrix(HI_WIDTH, 1.0, 40.0, 1535.0, 192), persistent=False)
        self.register_buffer("br_warp", _log_freq_matrix(BR_WIDTH, 8.0, 120.0, 6136.0, 128), persistent=False)

        self.hi_cn = ChannelNormBlock(HI_CH)
        self.br_cn = ChannelNormBlock(BR_CH)

        self.hi_stem = nn.Sequential(
            ResConvBlock(HI_CH, 64, kernel=7, stride=1, dilation=1),
            ResConvBlock(64, d_model, kernel=5, stride=2, dilation=2),   # 192 -> 96 tokens
        )
        self.br_stem = nn.Sequential(
            ResConvBlock(BR_CH, 64, kernel=5, stride=1, dilation=1),
            ResConvBlock(64, d_model, kernel=5, stride=2, dilation=2),   # 128 -> 64 tokens
        )

        # Learned positional + branch embedding for 96 + 64 = 160 log-frequency tokens
        self.pos_emb = nn.Parameter(torch.randn(1, 160, d_model) * 0.02)
        self.blocks = nn.ModuleList([ConformerBlock(d_model, n_heads, conv_kernel=7, ffn_mult=2, dropout=dropout)
                                     for _ in range(n_layers)])
        self.pool_attn = nn.Linear(d_model, 1)
        self.head = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, N_OUT),
        )

    def forward(self, hi: torch.Tensor, br: torch.Tensor) -> torch.Tensor:
        # Warp to log-frequency grids
        hi_log = torch.matmul(hi, self.hi_warp)             # [B, 10, 192]
        br_log = torch.matmul(br, self.br_warp)             # [B, 6, 128]
        # Per-channel normalization
        hi_log = self.hi_cn(hi_log)
        br_log = self.br_cn(br_log)
        # Hybrid CNN stems
        h_tok = self.hi_stem(hi_log).transpose(1, 2)        # [B, 96, D]
        b_tok = self.br_stem(br_log).transpose(1, 2)        # [B, 64, D]
        x = torch.cat([h_tok, b_tok], dim=1) + self.pos_emb # [B, 160, D]
        for blk in self.blocks:
            x = blk(x)
        # Attentive + Mean + Max pooling
        w = torch.softmax(self.pool_attn(x), dim=1)
        p_attn = (x * w).sum(dim=1)
        p_mean = x.mean(dim=1)
        p_max = x.amax(dim=1)
        return self.head(torch.cat([p_attn, p_mean, p_max], dim=1))


class ConformerModel:
    """CPU/GPU inference wrapper matching LRModel.score(hi, br) -> 4 logits."""

    def __init__(self, folder=None, filename="conformer_v10.pt"):
        root = Path(folder or Path(__file__).resolve().parent)
        path = root / filename
        self.model = LogFreqConformer().eval()
        self.model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))

    @torch.inference_mode()
    def score(self, hi: np.ndarray, br: np.ndarray) -> np.ndarray:
        h = torch.from_numpy(np.asarray(hi, dtype=np.float32)).unsqueeze(0)
        b = torch.from_numpy(np.asarray(br, dtype=np.float32)).unsqueeze(0)
        return self.model(h, b).squeeze(0).numpy()
