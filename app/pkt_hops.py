"""Read a recorded session folder (A8.pkt, B2.pkt, C9.pkt) as 0.5 s blocks per plate, for offline tools.

Recording format: repeated [float64 arrival time][1040-byte UDP packet], see code/skyear/pkt.py.
"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "code"))
from skyear.pkt import REC, decode_packets  # noqa: E402

BOARDS = ("A8", "B2", "C9")
PER_HOP = 2000          # packets per 0.5 s (4000 packets/s)


def open_session(folder):
    maps = {}
    for b in BOARDS:
        p = Path(folder) / f"{b}.pkt"
        maps[b] = np.memmap(p, REC, "r") if p.exists() and p.stat().st_size >= REC.itemsize else None
    if all(m is None for m in maps.values()):
        raise FileNotFoundError(f"No A8/B2/C9 .pkt files in {folder}")
    return maps


def duration_s(folder):
    maps = open_session(folder)
    return min(len(m) for m in maps.values() if m is not None) / (2 * PER_HOP)


def hops(folder, start_s=0.0, end_s=None):
    """Yield (end time in s, {plate: int16 [8000, 128] or None}) for each 0.5 s step."""
    maps = open_session(folder)
    n = min(len(m) for m in maps.values() if m is not None) // PER_HOP
    first = max(0, int(round(start_s * 2)))
    last = n if end_s is None else min(n, int(round(end_s * 2)))
    for h in range(first, last):
        blocks = {}
        for b, m in maps.items():
            if m is None:
                blocks[b] = None
                continue
            audio, info = decode_packets(np.asarray(m["p"][h * PER_HOP:(h + 1) * PER_HOP]))
            blocks[b] = audio if len(audio) >= 7200 else None
        yield (h + 1) * 0.5, blocks


def plate_audio(folder, plate, start_s=0.0, end_s=None):
    """Concatenated int16 [T, 128] audio of one plate between start_s and end_s."""
    parts = [b[plate] for _, b in hops(folder, start_s, end_s) if b[plate] is not None]
    return np.concatenate(parts) if parts else np.zeros((0, 128), np.int16)
