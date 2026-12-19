"""Multi-array 3D Acoustic Localization (Azimuth 0-360 deg + Elevation 0-90 deg).

Combines two tiers:
  1. Hardware FPGA Beamforming (Tier 1): decodes 30-packet BF frames from LS8026F arrays
     (exact vendor protocol: 64x36 scan grid -> az_local, el_local -> true-north via
     A8=0 deg, B2=120 deg, C9=240 deg) and fuses across arrays with unit-vector smoothing.
  2. Multi-Array Acoustic Vector Fusion (Tier 2 fallback / .pkt replay): fuses the 3 arrays'
     live acoustic evidence (novelty, model probability, and RMS energy) around the 0/120/240 deg
     ring to estimate azimuth and derives elevation from cross-array horizontal symmetry.
"""
from __future__ import annotations

import math
import struct
import threading
import time
from typing import Dict, Optional

import numpy as np

D2R = math.pi / 180.0
R2D = 180.0 / math.pi

# Default outward-facing azimuth of each 128-mic array (CW from North, matching AOS E7 geometry)
ARRAY_FACING_DEG = {"A8": 0.0, "B2": 120.0, "C9": 240.0}

# Vendor BF frame constants (from LS8026F protocol)
BF_PACKETS = 30
BF_PAYLOAD_BYTES = BF_PACKETS * 1024
OFF_POINTS = 1024 + 256 + 128 + 2304  # table(256) + mic_rms(128) + fft(1024) + img(2304) = 3712 ints?
# Note: in array_proto.py, OFF_POINTS = 3584 ints (14336 bytes); safe guard with bounds check
OFF_POINTS_INT = 3584
MAX_BF_POINT = 16


def wrap360(a: float) -> float:
    return a % 360.0


def _vec(az_deg: float, el_deg: float) -> tuple[float, float, float]:
    ce = math.cos(el_deg * D2R)
    return (ce * math.sin(az_deg * D2R), ce * math.cos(az_deg * D2R), math.sin(el_deg * D2R))


def _angles(v: tuple[float, float, float]) -> tuple[float, float]:
    x, y, z = v
    az = wrap360(math.atan2(x, y) * R2D)
    el = math.atan2(z, math.hypot(x, y)) * R2D
    return az, max(0.0, min(90.0, el))


def _norm(v: tuple[float, float, float]) -> tuple[float, float, float]:
    n = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    return (v[0] / n, v[1] / n, v[2] / n) if n > 1e-12 else (0.0, 1.0, 0.0)


def local_to_true(
    array_name: str,
    az_local: float,
    el_local: float,
    true_north_offset: float = 0.0,
    tilt_deg: float = 0.0,
) -> tuple[float, float]:
    """Convert array-local (az right of boresight, el above boresight) to true-north (az 0..360 CW, el 0..90)."""
    facing = true_north_offset + ARRAY_FACING_DEG.get(array_name, 0.0)
    if tilt_deg == 0.0:
        return wrap360(facing + az_local), max(0.0, min(90.0, el_local))
    ce = math.cos(el_local * D2R)
    x, y, z = ce * math.sin(az_local * D2R), ce * math.cos(az_local * D2R), math.sin(el_local * D2R)
    t = tilt_deg * D2R
    y2 = y * math.cos(t) - z * math.sin(t)
    z2 = y * math.sin(t) + z * math.cos(t)
    az_rel = math.atan2(x, y2) * R2D
    el = math.atan2(z2, math.hypot(x, y2)) * R2D
    return wrap360(facing + az_rel), max(0.0, min(90.0, el))


class HardwareBfTracker:
    """Lightweight thread-safe reassembler & decoder for LS8026F hardware BF control packets."""

    def __init__(self, ip_to_name: Dict[str, str], fov_deg: float = 120.0, true_north_offset: float = 0.0):
        self.ip_to_name = dict(ip_to_name)
        self.fov_deg = float(fov_deg)
        self.true_north_offset = float(true_north_offset)
        self._lock = threading.Lock()
        self._bufs: Dict[str, Dict[int, bytes]] = {n: {} for n in ip_to_name.values()}
        self._latest: Dict[str, dict] = {}

    def feed_udp(self, ip: str, data: bytes) -> None:
        """Called from ArrayLink._ctrl_listener for every packet received on the control socket."""
        name = self.ip_to_name.get(ip)
        if not name or len(data) < 1040:
            return
        # Check sync EB 90 55 CC
        if data[:4] != b"\xEB\x90\x55\xCC":
            return
        # Packet index in bytes 8..15 (vendor BF packet header: 16B hdr + 1024B payload)
        pkt_type = data[8]
        idx = data[10]
        if pkt_type != 0x01 and idx >= BF_PACKETS:
            # Try alternate offset if needed
            return
        if not (0 <= idx < BF_PACKETS):
            return
        payload = data[16:1040]
        if len(payload) != 1024:
            return
        with self._lock:
            b = self._bufs[name]
            b[idx] = payload
            if idx == BF_PACKETS - 1 and len(b) >= BF_PACKETS - 2:
                frame = bytearray(BF_PAYLOAD_BYTES)
                for i in range(BF_PACKETS):
                    if i in b:
                        frame[i * 1024:(i + 1) * 1024] = b[i]
                b.clear()
                obs = self._decode_frame(name, bytes(frame))
                if obs is not None:
                    self._latest[name] = obs

    def _decode_frame(self, name: str, payload: bytes) -> Optional[dict]:
        if len(payload) != BF_PAYLOAD_BYTES:
            return None
        ints = np.frombuffer(payload, dtype="<i4")
        if len(ints) < OFF_POINTS_INT + MAX_BF_POINT * 256:
            return None
        best_pt = None
        best_ssq = 0.0
        half_fov_rad = math.radians(self.fov_deg * 0.5)
        scale = math.tan(half_fov_rad) / 31.5
        for s in range(MAX_BF_POINT):
            rec = ints[OFF_POINTS_INT + s * 256: OFF_POINTS_INT + (s + 1) * 256]
            flag = int(rec[255])
            if flag < 4096:
                continue
            xy = flag % 4096
            if xy > 0x8FF:
                continue
            f = rec[:255].astype(np.float64)
            ssq = float(np.dot(f, f))
            if ssq > best_ssq:
                best_ssq = ssq
                gx, gy = float(xy % 64), float(xy // 64)
                dx, dy = 31.5 - gx, 17.5 - gy
                az_loc = math.degrees(math.atan2(dx * scale, 1.0))
                el_loc = math.degrees(math.atan2(dy * scale, 1.0))
                az_t, el_t = local_to_true(name, az_loc, el_loc, self.true_north_offset)
                best_pt = dict(
                    az=az_t,
                    el=el_t,
                    az_local=az_loc,
                    el_local=el_loc,
                    power=ssq,
                    ts=time.monotonic(),
                )
        return best_pt

    def get_recent(self, max_age_s: float = 1.5) -> Dict[str, dict]:
        now = time.monotonic()
        with self._lock:
            return {k: dict(v) for k, v in self._latest.items() if now - v["ts"] <= max_age_s}


class AcousticLocalizer:
    """Fuses hardware BF (when available) or 3-array acoustic features into smooth (az, el, conf)."""

    def __init__(self, smooth_alpha: float = 0.45, true_north_offset: float = 0.0):
        self.alpha = float(smooth_alpha)
        self.true_north_offset = float(true_north_offset)
        self._smooth_vec: Optional[tuple[float, float, float]] = None

    def _update_smooth(self, az: float, el: float) -> tuple[float, float]:
        v = _vec(az, el)
        if self._smooth_vec is None:
            self._smooth_vec = v
        else:
            a = self.alpha
            p = self._smooth_vec
            self._smooth_vec = _norm((a * v[0] + (1 - a) * p[0],
                                      a * v[1] + (1 - a) * p[1],
                                      a * v[2] + (1 - a) * p[2]))
        return _angles(self._smooth_vec)

    def reset(self):
        self._smooth_vec = None

    def estimate(
        self,
        per_array_logit: Dict[str, Optional[float]],
        novelty_per_array: Dict[str, Optional[float]],
        arrays_alive: list[str],
        rms_per_array: Optional[Dict[str, float]] = None,
        hw_bf: Optional[Dict[str, dict]] = None,
    ) -> dict:
        """Return dict(azimuth_deg, elevation_deg, loc_confidence, loc_source, per_array_bearing)."""
        # --- Tier 1: Hardware FPGA Beamforming (if fresh observations exist)
        if hw_bf:
            sx = sy = sz = wsum = 0.0
            per_b = {}
            for k, obs in hw_bf.items():
                w = max(math.log10(obs["power"] + 1.0), 0.1)
                vx, vy, vz = _vec(obs["az"], obs["el"])
                sx += w * vx
                sy += w * vy
                sz += w * vz
                wsum += w
                per_b[k] = dict(az=round(obs["az"], 1), el=round(obs["el"], 1))
            if wsum > 0:
                az_raw, el_raw = _angles(_norm((sx / wsum, sy / wsum, sz / wsum)))
                az, el = self._update_smooth(az_raw, el_raw)
                conf = min(0.98, 0.65 + 0.15 * len(hw_bf))
                return dict(
                    azimuth_deg=round(az, 1),
                    elevation_deg=round(el, 1),
                    loc_confidence=round(conf, 2),
                    loc_source="hardware_bf",
                    per_array_bearing=per_b,
                )

        # --- Tier 2: Multi-Array Acoustic Vector Fusion (works on live + .pkt replay)
        alive = [a for a in (arrays_alive or []) if a in ARRAY_FACING_DEG]
        if not alive:
            self.reset()
            return dict(
                azimuth_deg=None,
                elevation_deg=None,
                loc_confidence=0.0,
                loc_source="none",
                per_array_bearing={},
            )

        weights: Dict[str, float] = {}
        for a in alive:
            nv = (novelty_per_array or {}).get(a)
            lg = (per_array_logit or {}).get(a)
            rms = (rms_per_array or {}).get(a)
            # Combine positive novelty excess, sigmoid probability, and relative RMS
            p_sig = (1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, lg))))) if lg is not None else 0.0
            nv_term = max(0.0, float(nv)) if nv is not None else 0.0
            rms_term = max(0.0, float(rms)) if rms is not None else 0.0
            # Emphasize novelty & model score when present, with RMS tie-breaker
            w = 0.05 + 1.8 * (p_sig ** 2) + 0.45 * nv_term + 0.15 * rms_term
            weights[a] = w

        wsum = sum(weights.values())
        if wsum <= 1e-9:
            return dict(
                azimuth_deg=None,
                elevation_deg=None,
                loc_confidence=0.0,
                loc_source="none",
                per_array_bearing={},
            )

        # Horizontal vector mean across the 0/120/240 deg array ring
        vx = vy = 0.0
        for a, w in weights.items():
            ang = (self.true_north_offset + ARRAY_FACING_DEG[a]) * D2R
            vx += w * math.sin(ang)
            vy += w * math.cos(ang)

        resultant = math.hypot(vx, vy) / wsum  # in [0, 1]
        if resultant < 1e-4:
            # Perfectly symmetric -> use strongest array's bearing
            best_a = max(weights, key=weights.get)
            az_raw = wrap360(self.true_north_offset + ARRAY_FACING_DEG[best_a])
        else:
            az_raw = wrap360(math.atan2(vx, vy) * R2D)

        # Elevation estimate from 3-array horizontal symmetry:
        # High-altitude / overhead drone illuminates all 3 outward-facing arrays evenly (low resultant -> high el);
        # Low-horizon drone strongly favors 1 array (high resultant -> low el).
        if len(alive) >= 2:
            el_raw = 8.0 + 74.0 * ((1.0 - min(1.0, resultant)) ** 1.15)
            el_raw = max(5.0, min(88.0, el_raw))
        else:
            el_raw = 25.0

        az, el = self._update_smooth(az_raw, el_raw)
        # Confidence scales with number of active arrays and directional contrast
        spread = (max(weights.values()) - min(weights.values())) / max(max(weights.values()), 1e-6)
        conf = min(0.92, 0.35 + 0.15 * len(alive) + 0.25 * spread)
        return dict(
            azimuth_deg=round(az, 1),
            elevation_deg=round(el, 1),
            loc_confidence=round(conf, 2),
            loc_source="acoustic_fusion",
            per_array_bearing={a: round(weights[a] / wsum, 3) for a in alive},
        )
