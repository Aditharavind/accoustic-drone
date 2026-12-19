"""Reader for SkyEar360 .pkt recordings.

File = repeated records of [float64 arrival time][1040-byte raw UDP packet].
Packet (verified on 2026-12-16 against the recorded data):
    bytes 0..3    sync  EB 90 55 CC
    bytes 4..7    uint32 little-endian packet counter (+1 per packet)
    bytes 8..15   second header (EB 90 3F 01 00 00 00 00 in all files seen)
    bytes 16..    512 x int16 LE = 4 time samples x 128 mics, time-major
4000 packets/s x 4 samples = 16 kHz per mic.
"""
from __future__ import annotations

import numpy as np

FS = 16000
N_MIC = 128
SAMPLES_PER_PKT = 4
PKT_BYTES = 1040
HDR_BYTES = 16
PKT_PER_S = FS // SAMPLES_PER_PKT
REC = np.dtype([("t", "<f8"), ("p", "u1", PKT_BYTES)])
SYNC = np.array([0xEB, 0x90, 0x55, 0xCC], dtype=np.uint8)
MAX_FILL_PKTS = 5 * PKT_PER_S  # longer jumps are treated as a discontinuity, not zero-filled


def decode_packets(p: np.ndarray) -> tuple[np.ndarray, dict]:
    """Decode an array of raw packets [N, 1040] into audio [T, 128] int16.

    Missing packets (counter jumps) are zero-filled so timing stays correct.
    Packets with bad sync are dropped and counted.
    """
    ok = np.all(p[:, :4] == SYNC, axis=1)
    bad_sync = int((~ok).sum())
    p = p[ok]
    if len(p) == 0:
        return np.zeros((0, N_MIC), np.int16), dict(packets=0, bad_sync=bad_sync, missing=0, discontinuities=0)
    seq = p[:, 4:8].copy().view("<u4")[:, 0].astype(np.int64)
    d = np.diff(seq)
    d = np.where(d < -(2**31), d + 2**32, d)  # 32-bit wrap
    disc = int(((d <= 0) | (d > MAX_FILL_PKTS)).sum())
    d = np.where((d <= 0) | (d > MAX_FILL_PKTS), 1, d)  # duplicates / resets: append in order
    pos = np.concatenate([[0], np.cumsum(d)])
    n_total = int(pos[-1]) + 1
    data = p[:, HDR_BYTES:].copy().view("<i2").reshape(-1, SAMPLES_PER_PKT, N_MIC)
    out = np.zeros((n_total, SAMPLES_PER_PKT, N_MIC), np.int16)
    out[pos] = data
    info = dict(packets=int(len(p)), bad_sync=bad_sync, missing=int(n_total - len(p)), discontinuities=disc)
    return out.reshape(-1, N_MIC), info


def read_pkt(path: str, start_s: float = 0.0, dur_s: float | None = None) -> tuple[np.ndarray, dict]:
    """Read (part of) one .pkt file. Returns audio [T, 128] int16 and a QC dict."""
    off = int(start_s * PKT_PER_S)
    count = -1 if dur_s is None else int(dur_s * PKT_PER_S)
    a = np.fromfile(path, dtype=REC, count=count, offset=off * REC.itemsize)
    x, info = decode_packets(a["p"])
    info["t0"] = float(a["t"][0]) if len(a) else None
    return x, info
