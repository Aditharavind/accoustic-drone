"""Unit tests: packet decoding (incl. drops), harmonic comb extraction/grouping, features.
Run: python code/tests/test_core.py   (or: python -m pytest -q code/tests)
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from skyear.harmonic import extract_combs, group_combs  # noqa: E402
from skyear.pkt import N_MIC, PKT_BYTES, decode_packets  # noqa: E402


def make_packets(seqs, rng):
    p = np.zeros((len(seqs), PKT_BYTES), np.uint8)
    p[:, :4] = [0xEB, 0x90, 0x55, 0xCC]
    p[:, 4:8] = np.array(seqs, "<u4").view(np.uint8).reshape(-1, 4)
    p[:, 8:16] = [0xEB, 0x90, 0x3F, 0x01, 0, 0, 0, 0]
    audio = rng.integers(-1000, 1000, (len(seqs), 4, N_MIC)).astype("<i2")
    p[:, 16:] = audio.view(np.uint8).reshape(len(seqs), -1)
    return p, audio


def test_decode_roundtrip_and_gap_fill():
    rng = np.random.default_rng(0)
    seqs = [10, 11, 12, 15, 16]  # packets 13, 14 lost
    p, audio = make_packets(seqs, rng)
    x, info = decode_packets(p)
    assert x.shape == (7 * 4, N_MIC)
    assert info["missing"] == 2 and info["bad_sync"] == 0
    np.testing.assert_array_equal(x[:12], audio[:3].reshape(-1, N_MIC))
    assert not x[12:20].any()  # zero-filled gap
    np.testing.assert_array_equal(x[20:], audio[3:].reshape(-1, N_MIC))


def test_bad_sync_dropped_and_counter_wrap():
    rng = np.random.default_rng(1)
    p, _ = make_packets([2**32 - 1, 0, 1], rng)
    p[1, 0] = 0  # corrupt sync of the middle packet
    x, info = decode_packets(p)
    assert info["bad_sync"] == 1
    assert x.shape[0] == 3 * 4  # wrap 0xFFFFFFFF -> 1 is a gap of one packet


def _comb_spectrum(f0s, bin_hz=16000 / 4096, b0=13, nf=1012, level=20.0):
    W = np.zeros(nf)
    for f0 in f0s:
        for k in range(1, 9):
            i = int(round(k * f0 / bin_hz)) - b0
            if 0 <= i < nf:
                W[i] = level
    return W


def test_one_drone_two_close_combs_is_one_drone():
    grid = np.arange(60, 601, 2.0)
    W = _comb_spectrum([265.0, 276.0])  # Phantom-like: two rotor groups
    drones = group_combs(extract_combs(W, grid, 16000 / 4096, 13))
    assert len(drones) == 1


def test_two_separated_drones_counted():
    grid = np.arange(60, 601, 2.0)
    W = _comb_spectrum([150.0, 262.0])
    drones = group_combs(extract_combs(W, grid, 16000 / 4096, 13))
    assert len(drones) == 2


def test_no_comb_no_drone():
    grid = np.arange(60, 601, 2.0)
    rng = np.random.default_rng(0)
    W = rng.normal(0, 1.5, 1012)
    assert extract_combs(W, grid, 16000 / 4096, 13) == []


if __name__ == "__main__":  # runs without pytest: python code/tests/test_core.py
    for _name, _fn in list(globals().items()):
        if _name.startswith("test_") and callable(_fn):
            _fn()
            print("ok", _name)
