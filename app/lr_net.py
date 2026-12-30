"""SkyEar 9.0 LRNet v4: 1.0 Hz multi-resolution Residual SE spectral-harmonic CNN.

Takes the dual-resolution tensors produced directly by bpf.extract_window():
  - hi_res: [B, 10, 1536] covering 30-1566 Hz at 1.0 Hz (128-mic ch0/steered beam, 8-mic,
            peak width, spatial coherence excess, 3-plate min, 1 s drift/persistence,
            generator-peeled, narrowband line sharpness, inter-plate spread)
  - broad:  [B, 6, 768]   covering 40-6184 Hz at 8.0 Hz (all 8 mics + ch0, dynamics, envelope)

Outputs four logits: [drone_logit, generator_logit, nuisance_logit, far500_logit].
All are internal model scores, not calibrated probabilities.
"""
from pathlib import Path
import hashlib
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

HI_CH = 10
HI_WIDTH = 1536
BR_CH = 6
BR_WIDTH = 768
N_OUT = 4


def _conv(inp, out, k, stride=1, dilation=1):
    pad = (k // 2) * dilation
    return nn.Sequential(
        nn.Conv1d(inp, out, k, stride=stride, padding=pad, dilation=dilation, bias=False),
        nn.BatchNorm1d(out),
        nn.SiLU(inplace=True),
    )


class _ResSEBlock(nn.Module):
    """Lightweight 1D Residual Squeeze-and-Excitation block (~0.4 ms CPU)."""
    def __init__(self, inp, out, k=5, stride=1, dilation=1, se_div=4):
        super().__init__()
        pad = (k // 2) * dilation
        self.c1 = nn.Conv1d(inp, out, k, stride=stride, padding=pad, dilation=dilation, bias=False)
        self.b1 = nn.BatchNorm1d(out)
        self.c2 = nn.Conv1d(out, out, 3, stride=1, padding=1, bias=False)
        self.b2 = nn.BatchNorm1d(out)
        mid = max(8, out // se_div)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Conv1d(out, mid, 1),
            nn.SiLU(inplace=True),
            nn.Conv1d(mid, out, 1),
            nn.Sigmoid(),
        )
        if stride != 1 or inp != out:
            self.skip = nn.Sequential(
                nn.Conv1d(inp, out, 1, stride=stride, bias=False),
                nn.BatchNorm1d(out),
            )
        else:
            self.skip = nn.Identity()

    def forward(self, x):
        h = F.silu(self.b1(self.c1(x)), inplace=True)
        h = self.b2(self.c2(h))
        h = h * self.se(h)
        return F.silu(h + self.skip(x), inplace=True)


class LRNet(nn.Module):
    def __init__(self):
        super().__init__()
        # 1. Ultra-fine 1.0 Hz harmonic comb: fundamentals 44-259 Hz (216 pitches) x 6 orders.
        #    bin(f) = f - 30. Max harmonic: 6 * 259 - 30 = 1524 < 1536.
        hr_f0 = torch.arange(44, 260, 1)  # 216 pitches @ 1 Hz
        hr_harm = torch.arange(1, 7)[:, None] * hr_f0[None, :] - 30
        self.register_buffer('hr_idx', hr_harm.clamp(0, HI_WIDTH - 1).flatten(), persistent=False)

        # 2. Broadband 8.0 Hz FPV + mid/high harmonic comb: fundamentals 72-928 Hz (108 pitches) x 6 orders.
        #    bin(f) = (f - 40) / 8. Max harmonic: 6 * 928 = 5568 -> bin 691 < 768.
        br_f0 = torch.arange(72, 936, 8)  # 108 pitches @ 8 Hz (covers quadcopters to fast FPVs)
        br_harm = (torch.arange(1, 7)[:, None] * br_f0[None, :] - 40) // 8
        self.register_buffer('br_idx', br_harm.clamp(0, BR_WIDTH - 1).flatten(), persistent=False)

        # Branch A: 1.0 Hz narrowband spectral trunk (captures 500 m lines, coherence, plate uniformity).
        self.hr_spec = nn.Sequential(
            _conv(HI_CH, 28, 7, stride=2),         # 1536 -> 768
            _ResSEBlock(28, 40, 5, stride=2),      # 768 -> 384
            _ResSEBlock(40, 56, 5, stride=2),      # 384 -> 192
            _ResSEBlock(56, 64, 5, stride=2),      # 192 -> 96
            _ResSEBlock(64, 64, 5, stride=2),      # 96 -> 48
        )
        # Branch B: 1.0 Hz comb over 6 channels (ch0, 8-mic, coh, 1s_diff, peeled, sharpness) x 6 orders = 36 ch.
        self.hr_comb = nn.Sequential(
            _conv(36, 40, 3),
            _ResSEBlock(40, 48, 5, stride=2),      # 216 -> 108
            _ResSEBlock(48, 48, 3, stride=2),      # 108 -> 54
        )
        # Branch C: 8.0 Hz broadband spectral trunk (speech formants, traffic, sirens, FPV harmonics).
        self.br_spec = nn.Sequential(
            _conv(BR_CH, 24, 7, stride=2),         # 768 -> 384
            _ResSEBlock(24, 32, 5, stride=2),      # 384 -> 192
            _ResSEBlock(32, 44, 5, stride=2),      # 192 -> 96
            _ResSEBlock(44, 48, 5, stride=2),      # 96 -> 48
        )
        # Branch D: 8.0 Hz comb over 3 channels (peak, 8-mic, drift) x 6 orders = 18 ch.
        self.br_comb = nn.Sequential(
            _conv(18, 28, 3),
            _ResSEBlock(28, 32, 5, stride=2),      # 108 -> 54
            _ResSEBlock(32, 32, 3),
        )

        # Pooled feature dims:
        #   hr_spec: 64 * 4 * 2 = 512
        #   hr_comb: 48 * 3 * 2 = 288
        #   br_spec: 48 * 4 * 2 = 384
        #   br_comb: 32 * 2 * 2 = 128
        #   total = 1312
        self.head = nn.Sequential(
            nn.Linear(1312, 128),
            nn.SiLU(inplace=True),
            nn.Dropout(0.20),
            nn.Linear(128, N_OUT),  # [drone, generator, nuisance, far500]
        )

    def forward(self, hi_res, broad):
        z_hr = self.hr_spec(hi_res)
        # Mild local max-pool (±1 Hz) tolerates slight inharmonicity and multi-rotor beating.
        hr_sel = F.max_pool1d(hi_res[:, [0, 1, 3, 5, 7, 8]], 3, stride=1, padding=1)
        c_hr = hr_sel.index_select(2, self.hr_idx).reshape(hi_res.size(0), 36, -1)
        c_hr = self.hr_comb(c_hr)

        z_br = self.br_spec(broad)
        br_sel = F.max_pool1d(broad[:, [0, 1, 4]], 3, stride=1, padding=1)
        c_br = br_sel.index_select(2, self.br_idx).reshape(broad.size(0), 18, -1)
        c_br = self.br_comb(c_br)

        pooled = []
        for u, groups in ((z_hr, 4), (c_hr, 3), (z_br, 4), (c_br, 2)):
            pooled.append(F.adaptive_avg_pool1d(u, groups).flatten(1))
            pooled.append(F.adaptive_max_pool1d(u, groups).flatten(1))
        return self.head(torch.cat(pooled, dim=1))


class LRModel:
    """Verified CPU/CUDA inference wrapper for LRNet v4 (+ optional 15% LogFreqConformer v10 ensemble)."""
    def __init__(self, root, expected_sha256=None):
        import os
        path = Path(root) / 'lr_net.pt'
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if expected_sha256 is not None and digest != expected_sha256:
            raise ValueError('LRNet checksum failed')
        self.sha256 = digest
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = LRNet().to(self.device).eval()
        self.model.load_state_dict(torch.load(path, map_location=self.device, weights_only=True))
        self.conformer = None
        self.conformer_weight = 0.0
        conf_path = Path(root) / 'conformer_v10.pt'
        if conf_path.is_file() and os.environ.get('SKYEAR_NO_CONFORMER', '').strip().lower() not in ('1', 'true', 'yes'):
            try:
                from conformer_net import LogFreqConformer
                cm = LogFreqConformer().to(self.device).eval()
                cm.load_state_dict(torch.load(conf_path, map_location=self.device, weights_only=True))
                self.conformer = cm
                self.conformer_weight = float(os.environ.get('SKYEAR_CONFORMER_WEIGHT', '0.15'))
            except Exception:
                self.conformer = None

    @torch.inference_mode()
    def score(self, hi_res, broad):
        h = torch.from_numpy(np.ascontiguousarray(hi_res, dtype=np.float32)).unsqueeze(0).to(self.device, non_blocking=True)
        b = torch.from_numpy(np.ascontiguousarray(broad, dtype=np.float32)).unsqueeze(0).to(self.device, non_blocking=True)
        logits = self.model(h, b)[0]
        if self.conformer is not None and self.conformer_weight > 0.0:
            w = self.conformer_weight
            logits = (1.0 - w) * logits + w * self.conformer(h, b)[0]
        out = logits.detach().cpu().tolist()
        if len(out) != N_OUT or not all(np.isfinite(out)):
            raise ValueError('Non-finite LRNet score')
        return tuple(float(v) for v in out)
