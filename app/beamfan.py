"""Beam-then-detect: a fan of steered beams on every plate (experimental "SkyEar 8 Beam" preset).

Each plate's 128 microphones are combined into 27 beams: 9 azimuths from -60 to +60 degrees around
the plate's facing direction, at 0, 20 and 40 degrees above the plate's tilt. Three plates give 81
beams around the node. For every beam the detector measures how strongly a single source in that
direction dominates the plate, in the band where the plate actually has gain:

    coherence = beam power / mean single-microphone power        (dB, 1.5-6.5 kHz)

About 0 dB means one source in that beam dominates. About -21 dB (1/128) means only uncorrelated
noise. A drone in a beam raises that beam's coherence above the beam's own learned background.
Steady sources such as a generator raise one beam all the time and become part of its background.

Measured on the 17 Dec 2026 hexa recordings (plate C9 facing the drone): the broadside version of
this statistic separated the hexa from the generator background to about 150-200 m with 8 s windows.
See docs/BEAMFAN.md for the limits of that data.

Conventions follow sound_direction.array_geometry: positions in metres (forward, right, up), each
plate centred on its own microphones; azimuth clockwise from the configured forward axis.
"""
from __future__ import annotations

import json
import math
import os
import time
from collections import deque
from pathlib import Path

import numpy as np

FS = 16000
HOP = 8000                      # one worker update = 0.5 s of new audio
NFFT = 512
STEP = 256
BAND = (1500.0, 6500.0)
SUBBANDS = ((1500.0, 2500.0), (2500.0, 4000.0), (4000.0, 6500.0))
AZ_OFFSETS = tuple(range(-60, 61, 15))
ELEVATIONS = (0.0, 20.0, 40.0)
BOARDS = ("A8", "B2", "C9")
SHORT_HOPS = 4                  # 2 s statistic
LONG_HOPS = 16                  # 8 s statistic
SETTINGS = Path(__file__).resolve().parent / "settings"
GAINS_FILE = SETTINGS / "mic_gains.json"
BACKGROUND_FILE = SETTINGS / "beam_background.json"
PRIOR_DB = -18.0                # typical background coherence measured on the plates (17 Dec)
PRIOR_SPREAD = (3.0, 4.5)       # background p95 above median, 8 s and 2 s statistics, before learning
GUARD_DB = 2.0                  # extra margin above a beam's own background p95
LEARN_S = 60.0                  # online learning time when no site background is saved


def unit(az_deg, el_deg):
    """Unit vectors (forward, right, up) for azimuth clockwise from forward and elevation."""
    a, e = np.radians(np.asarray(az_deg, float)), np.radians(np.asarray(el_deg, float))
    return np.stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)], -1)


def wrap180(deg):
    return (np.asarray(deg, float) + 180.0) % 360.0 - 180.0


def load_gains(path=GAINS_FILE):
    """Per-microphone gain corrections {plate: 128 floats}. Missing or invalid files mean unity gains."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    out = {}
    for name in BOARDS:
        g = data.get("gains", {}).get(name) if isinstance(data, dict) else None
        if isinstance(g, list) and len(g) == 128 and all(isinstance(v, (int, float)) and math.isfinite(v) for v in g):
            out[name] = np.clip(np.asarray(g, np.float32), 0.25, 4.0)
    return out


def plate_normal(positions, facing):
    """Unit normal of a plate's microphone plane, pointing to the side the plate faces."""
    p = np.asarray(positions, float)
    n = np.linalg.svd(p - p.mean(0), full_matrices=False)[2][-1]
    return n if n @ np.asarray(facing, float) >= 0 else -n


def layout_key(layout):
    return [round(float(layout[n][k]), 3) for n in BOARDS for k in ("x_m", "forward_m", "height_m", "yaw_deg", "tilt_deg", "roll_deg")]


class BeamFan:
    """Frequency-domain delay-and-sum beams for each plate. Stateless apart from its weights."""

    def __init__(self, positions, speed, layout, gains=None, band=BAND):
        gains = gains or {}
        self.freqs = np.fft.rfftfreq(NFFT, 1.0 / FS)
        self.bins = np.where((self.freqs >= band[0]) & (self.freqs <= band[1]))[0]
        f = self.freqs[self.bins]
        self.sub = [np.where((f >= lo) & (f < hi))[0] for lo, hi in SUBBANDS]
        self.window = np.hanning(NFFT).astype(np.float32)
        self.plates = {}
        for name in BOARDS:
            yaw, tilt = float(layout[name]["yaw_deg"]), float(layout[name]["tilt_deg"])
            dirs = [((yaw + o) % 360.0, min(85.0, tilt + e)) for e in ELEVATIONS for o in AZ_OFFSETS]
            u = unit([d[0] for d in dirs], [d[1] for d in dirs])                  # [B, 3]
            lead = np.asarray(positions[name], float) @ u.T / speed               # [128, B] arrival lead, s
            g = gains.get(name, np.ones(128, np.float32))
            w = np.exp(-2j * np.pi * f[:, None, None] * lead[None]) * (g[None, :, None] / 128.0)
            self.plates[name] = dict(w=w.astype(np.complex64), g=g.astype(np.float32), dirs=dirs, u=u,
                                     normal=plate_normal(positions[name], unit(yaw, tilt)))
        self.n_beams = len(AZ_OFFSETS) * len(ELEVATIONS)
        self.mirror = self._mirror_table()

    def _mirror_table(self, max_deg=15.0):
        """Front/back partner of every beam: [3, B] plate index and beam index, -1 when none.

        A flat plate cannot tell a direction from its mirror image behind the plate by delays alone.
        Its board shadows sound from behind (13 dB or more on the 17 Dec plates), so a source behind
        plate P still forms a weak image in P's beam at the mirrored direction. That mirrored
        direction lies in front of another plate Q, which hears the source directly."""
        names = list(BOARDS)
        plate = np.full((len(names), self.n_beams), -1)
        beam = np.full((len(names), self.n_beams), -1)
        cos_max = math.cos(math.radians(max_deg))
        for i, name in enumerate(names):
            n = self.plates[name]["normal"]
            u = self.plates[name]["u"]
            ref = u - 2 * (u @ n)[:, None] * n[None, :]                      # mirrored directions [B, 3]
            best = np.full(self.n_beams, cos_max)
            for q, other in enumerate(names):
                if q == i:
                    continue
                c = ref @ self.plates[other]["u"].T                          # [B, B]
                k = np.argmax(c, 1)
                better = c[np.arange(self.n_beams), k] > best
                plate[i, better], beam[i, better] = q, k[better]
                best = np.maximum(best, c[np.arange(self.n_beams), k])
        return plate, beam

    def measure(self, name, block):
        """block: int16/float [n, 128]. Returns (beam power [B], beam sub-band power [B, 3], mic power)."""
        p = self.plates[name]
        x = np.asarray(block, np.float32)
        x = x - x.mean(0, keepdims=True)
        n = 1 + (len(x) - NFFT) // STEP
        if n < 1:
            raise ValueError("Audio block shorter than one FFT frame.")
        idx = np.arange(NFFT)[None, :] + STEP * np.arange(n)[:, None]
        spec = np.fft.rfft(x[idx] * self.window[None, :, None], axis=1)[:, self.bins, :]   # [T, F, 128]
        spec = spec.astype(np.complex64, copy=False)
        mic = float(np.mean(np.abs(spec * p["g"][None, None, :]) ** 2))
        y = np.matmul(spec.transpose(1, 0, 2), p["w"])                                     # [F, T, B]
        pw = np.mean(np.abs(y) ** 2, axis=1)                                               # [F, B]
        sub = np.stack([pw[s].mean(0) for s in self.sub], -1)                              # [B, 3]
        return pw.mean(0), sub, mic


class BeamDetector:
    """Per-beam statistics, per-beam adaptive background and a tracker for up to three directions.

    update() takes the newest 0.5 s of raw audio per plate (None for an unusable plate) and returns
    the beam_* fields added to every worker row.
    """

    def __init__(self, fan, layout, background=None, margin_db=6.0, fast_margin_db=9.0, floor_db=-16.0,
                 learn_s=LEARN_S, tracker=None, guard_db=GUARD_DB):
        from tracker import MultiTracker, classify_track, primary
        self.fan, self.layout = fan, layout
        self.primary = primary
        self.margin_db, self.fast_margin_db, self.floor_db, self.guard_db = margin_db, fast_margin_db, floor_db, guard_db
        self.tracker = tracker or MultiTracker()
        self.classify_track = classify_track
        b = fan.n_beams
        self.hist = deque(maxlen=LONG_HOPS)        # per hop: (beam power [3,B], sub [3,B,3], mic [3])
        self.base = np.full((len(BOARDS), b), PRIOR_DB)
        # Each beam's own background variability (p95 above the median). A beam that fluctuates, such as
        # one pointing at a generator, needs a larger rise before it counts as a hit.
        self.spread_long = np.full((len(BOARDS), b), PRIOR_SPREAD[0])
        self.spread_short = np.full((len(BOARDS), b), PRIOR_SPREAD[1])
        self.source = "prior"
        self.learn_left = learn_s
        if background is not None:
            self.base = np.asarray([background["baseline_db"][n] for n in BOARDS], float)
            for key, attr in (("spread_long_db", "spread_long"), ("spread_short_db", "spread_short")):
                if key in background:
                    setattr(self, attr, np.asarray([background[key][n] for n in BOARDS], float))
            self.source = background.get("source", "site file")
            self.learn_left = 0.0
        self.t = 0.0

    @classmethod
    def create(cls, layout, temperature=32.0, background_path=None, gains_path=GAINS_FILE, **kw):
        from sound_direction import array_geometry
        positions, speed = array_geometry(temperature, layout)
        fan = BeamFan(positions, speed, layout, load_gains(gains_path))
        path = background_path or os.environ.get("SKYEAR_BEAM_BACKGROUND") or BACKGROUND_FILE
        return cls(fan, layout, load_background(path, layout), **kw)

    # -- statistics
    def _coherence(self, hops):
        """dB coherence per plate and beam over the newest `hops` updates; NaN where data is missing."""
        recent = list(self.hist)[-hops:]
        out = np.full((len(BOARDS), self.fan.n_beams), np.nan)
        for i in range(len(BOARDS)):
            rows = [h for h in recent if h[0][i] is not None]
            if len(rows) * 2 < hops:
                continue
            bp = np.sum([h[0][i] for h in rows], 0)
            mp = np.sum([h[2][i] for h in rows])
            out[i] = 10 * np.log10(np.maximum(bp, 1e-20) / max(mp, 1e-20))
        return out

    def _learn(self, long_db, short_db, active):
        """Asymmetric background tracking: fall quickly, rise slowly, never inside the active track.

        The spreads follow the mean absolute deviation (x2.06 ~ p95 above the median for Gaussian noise)."""
        ok = np.isfinite(long_db)
        oks = np.isfinite(short_db)
        if self.learn_left > 0:
            rate = 0.5 / 10.0                                            # ~10 s time constant while learning
            dev_l = np.abs(np.where(ok, long_db, self.base) - self.base) * 2.06
            dev_s = np.abs(np.where(oks, short_db, self.base) - self.base) * 2.06
            self.base = np.where(ok, self.base + rate * (long_db - self.base), self.base)
            self.spread_long = np.where(ok, self.spread_long + rate * (np.maximum(dev_l, 1.0) - self.spread_long), self.spread_long)
            self.spread_short = np.where(oks, self.spread_short + rate * (np.maximum(dev_s, 1.5) - self.spread_short), self.spread_short)
            return
        down = 0.5 / 20.0
        up = 0.5 / 600.0
        diff = np.where(ok, long_db - self.base, 0.0)
        rate = np.where(diff < 0, down, up)
        rate = np.where(active, 0.0, rate)
        self.base = self.base + rate * diff

    def update(self, blocks, end):
        t0 = time.perf_counter()
        bp, sp, mp = [], [], []
        for name in BOARDS:
            block = blocks.get(name)
            if block is None or len(block) < NFFT:
                bp.append(None); sp.append(None); mp.append(None)
                continue
            a, b, c = self.fan.measure(name, block)
            bp.append(a); sp.append(b); mp.append(c)
        self.hist.append((bp, sp, mp))
        self.t = end
        short_db, long_db = self._coherence(SHORT_HOPS), self._coherence(LONG_HOPS)
        learning = self.learn_left > 0
        excess_long = long_db - self.base
        excess_short = short_db - self.base
        need_long = np.maximum(self.margin_db, self.spread_long + self.guard_db)
        need_short = np.maximum(self.fast_margin_db, self.spread_short + self.guard_db)
        hit = (((excess_long >= need_long) & (long_db >= self.floor_db)) |
               ((excess_short >= need_short) & (short_db >= self.floor_db)))
        if learning:
            hit[:] = False
        # Drop back images: a hit whose mirrored direction rose more on the plate facing it.
        rise = np.where(np.isfinite(excess_long), excess_long, excess_short)
        mplate, mbeam = self.fan.mirror
        partner = np.where(mplate >= 0, rise[np.maximum(mplate, 0), np.maximum(mbeam, 0)], -np.inf)
        mirrored = hit & (partner > rise)
        hit &= ~mirrored
        hits = []
        for i, name in enumerate(BOARDS):
            for j in np.where(hit[i])[0]:
                az, el = self.fan.plates[name]["dirs"][j]
                score = float(np.nanmax([excess_long[i, j] - need_long[i, j], excess_short[i, j] - need_short[i, j]]))
                hits.append(dict(score=score, az=az, el=el, plate=name, beam=int(j)))
        tracks = self.tracker.update(hits, end)
        track = self.primary(tracks) or dict(confirmed=False, azimuth_deg=None, elevation_deg=None, plate=None,
                                             beam=None, confidence=0.0, age_s=0.0, low_fast=False)
        active = np.zeros_like(self.base, bool)
        for trk in tracks:
            for i, name in enumerate(BOARDS):
                for j, (az, el) in enumerate(self.fan.plates[name]["dirs"]):
                    active[i, j] |= abs(wrap180(az - trk["azimuth_deg"])) <= 30.0
        self._learn(long_db, short_db, active)
        if learning:
            self.learn_left = max(0.0, self.learn_left - 0.5)
        cls = self.classify_track(track, self._track_features(track))
        finite = np.isfinite(long_db)
        status = "LEARNING" if learning else ("READY" if finite.any() else "WARMING")
        return dict(
            beam_status=status,
            beam_present=bool(track["confirmed"] and cls["drone_like"]) if status == "READY" else None,
            beam_track=track["confirmed"],
            beam_class=cls["label"],
            beam_azimuth_deg=track["azimuth_deg"],
            beam_elevation_deg=track["elevation_deg"],
            beam_plate=track["plate"],
            beam_confidence=track["confidence"],
            beam_track_s=track["age_s"],
            beam_low_fast=track["low_fast"],
            beam_tracks=[dict(azimuth_deg=t["azimuth_deg"], elevation_deg=t["elevation_deg"], plate=t["plate"],
                              confidence=t["confidence"], age_s=t["age_s"], score_db=t["score"]) for t in tracks],
            beam_score_db=round(float(np.nanmax(excess_long - need_long)), 2) if finite.any() else None,
            beam_coherence_db=round(float(np.nanmax(long_db)), 2) if finite.any() else None,
            beam_mirrored=int(mirrored.sum()),
            beam_background=self.source,
            beam_ms=round(1000 * (time.perf_counter() - t0), 1),
        )

    def _track_features(self, track):
        """Features for the track classifier: sub-band shape of the track's best beam over 8 s."""
        if not track["confirmed"] or track["plate"] is None:
            return {}
        i = BOARDS.index(track["plate"])
        j = track["beam"]
        sub = [h[1][i][j] for h in self.hist if h[1][i] is not None]
        if not sub:
            return {}
        s = np.sum(sub, 0)
        db = 10 * np.log10(np.maximum(s, 1e-20))
        return dict(slope_db=float(db[2] - db[0]), mid_db=float(db[1] - db[0]))

    # -- site background
    def background(self, source):
        return dict(version=1, layout=layout_key(self.layout), band=list(BAND), source=source,
                    created=time.strftime("%Y-%m-%dT%H:%M:%S"),
                    baseline_db={n: [round(float(v), 3) for v in self.base[i]] for i, n in enumerate(BOARDS)},
                    spread_long_db={n: [round(float(v), 3) for v in self.spread_long[i]] for i, n in enumerate(BOARDS)},
                    spread_short_db={n: [round(float(v), 3) for v in self.spread_short[i]] for i, n in enumerate(BOARDS)})


class BeamDecision:
    """Final SkyEar 8 Beam decision from the Hybrid ensemble and the beam tracks.

    The beam fan finds coherent sources and their direction; it does not know what they are, and on the
    17 Dec data it was not more sensitive than Hybrid. So the decision is Hybrid's, and the tracks add
    bearings. Optionally (min_elevation set, for trials) a confirmed track at or above min_elevation
    raises an alarm on its own: ground clutter arrives near 0 degrees, most drones from above. It is
    off by default because on 17 Dec most such tracks pointed away from the hexa (see docs/BEAMFAN.md).
    Returns (decision or None while the beam fan is not ready, reason).
    """

    def __init__(self, min_elevation=None):
        self.min_elevation = min_elevation

    @classmethod
    def from_env(cls):
        value = os.environ.get("SKYEAR_BEAM_MIN_ELEVATION", "").strip().lower()
        try:
            return cls(float(value)) if value not in ("", "off", "none") else cls()
        except ValueError:
            return cls()

    def update(self, beam, t, hybrid_present):
        if beam.get("beam_status") != "READY":
            return None, None
        tracks = []
        if beam.get("beam_present"):
            tracks = beam.get("beam_tracks") or [dict(elevation_deg=beam.get("beam_elevation_deg"))]
        if hybrid_present:
            return True, ("Hybrid + beam track" if tracks else "Hybrid")
        if self.min_elevation is not None and any(
                k.get("elevation_deg") is not None and k["elevation_deg"] >= self.min_elevation for k in tracks):
            return True, "elevated track"
        return False, ("beam track only, no alarm" if tracks else None)


def load_background(path, layout):
    """Site background saved by tools/beam_background.py. Ignored if the layout or band changed."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return None
    try:
        if data.get("version") != 1 or list(data["band"]) != list(BAND):
            return None
        if not np.allclose(data["layout"], layout_key(layout), atol=1e-3):
            return None
        for key in ("baseline_db", "spread_long_db", "spread_short_db"):
            if key not in data and key != "baseline_db":
                continue
            for n in BOARDS:
                v = data[key][n]
                if len(v) != len(AZ_OFFSETS) * len(ELEVATIONS) or not all(math.isfinite(x) for x in v):
                    return None
    except (KeyError, TypeError, ValueError):
        return None
    return data


def save_background(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1), encoding="utf-8")
