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
import sys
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
MVDR_DIAG_LOAD = 0.05           # diagonal loading fraction gamma * tr(R)/M (EchoHawk Sec. 6.1-6.2)
# MVDR is opt-in (SKYEAR_BEAM_MVDR=1): on the 17 Dec recordings it made bearings worse than delay-and-sum.
LOUD_DB = 6.0                   # a beam this far above its plate's median background is a known loud source
STEER_MIN_TRACK_S = 2.0         # a track must be confirmed this long before its beam is steered into the models
STEER_LAG = 448                 # steered audio lags the raw audio by 28 ms so overlap-add is complete


def mvdr_from_env():
    return os.environ.get("SKYEAR_BEAM_MVDR", "").strip().lower() in ("1", "on", "true", "yes")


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
    """Frequency-domain delay-and-sum / background-MVDR beams for each plate."""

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
            a = np.exp(2j * np.pi * f[:, None, None] * lead[None]).astype(np.complex64)   # [F, 128, B]
            w_das = (np.conj(a) * (g[None, :, None] / 128.0)).astype(np.complex64)
            self.plates[name] = dict(w=w_das.copy(), w_das=w_das, a=a, lead=lead.astype(np.float32),
                                     g=g.astype(np.float32), dirs=dirs, u=u,
                                     normal=plate_normal(positions[name], unit(yaw, tilt)))
        self.n_beams = len(AZ_OFFSETS) * len(ELEVATIONS)
        self.mvdr_active = False
        self.mirror = self._mirror_table()

    def copy(self):
        """Shallow copy with independent beam weight arrays so detectors never mutate a shared BeamFan."""
        other = BeamFan.__new__(BeamFan)
        other.freqs = self.freqs
        other.bins = self.bins
        other.sub = self.sub
        other.window = self.window
        other.n_beams = self.n_beams
        other.mvdr_active = self.mvdr_active
        other.mirror = self.mirror
        other.plates = {name: dict(p, w=p["w"].copy()) for name, p in self.plates.items()}
        return other

    def fit_mvdr(self, cov_sums, frame_counts, diag_load=MVDR_DIAG_LOAD):
        """Fit diagonal-loaded background-covariance MVDR weights per plate (EchoHawk Sec. 6.1-6.2).

        w_MVDR(f, b) = R_bg(f)^{-1} a(f, b) / (a(f, b)^H R_bg(f)^{-1} a(f, b))
        Precomputed once from background covariance so per-hop measure() cost is unchanged.
        """
        fitted = False
        eye = np.eye(128, dtype=np.complex64)[None, :, :]
        for name in BOARDS:
            cnt = int(frame_counts.get(name, 0))
            cov = cov_sums.get(name)
            if cov is None or cnt < 16:
                continue
            p = self.plates[name]
            R = (cov / float(cnt)).astype(np.complex64, copy=False)               # [F, 128, 128]
            tr = np.real(np.trace(R, axis1=1, axis2=2))                           # [F]
            load = np.maximum(diag_load * tr / 128.0, 1e-6).astype(np.float32)
            R_reg = R + load[:, None, None] * eye
            a = p["a"]                                                            # [F, 128, B]
            try:
                Rinv_a = np.linalg.solve(R_reg, a)                                # [F, 128, B]
            except np.linalg.LinAlgError:
                continue
            denom = np.einsum("fmb,fmb->fb", np.conj(a), Rinv_a)                  # [F, B]
            denom = np.where(np.abs(denom) > 1e-12, denom, 1.0 + 0j)
            u = Rinv_a / denom[:, None, :]                                        # [F, 128, B], u^H a = 1
            p["w"] = (np.conj(u) * p["g"][None, :, None]).astype(np.complex64)
            fitted = True
        self.mvdr_active = fitted
        return fitted

    def load_mvdr_weights(self, weights):
        """Install precomputed MVDR weights {plate: complex64 [F, 128, B]}."""
        if not weights:
            return False
        ok = True
        for name in BOARDS:
            w = weights.get(name)
            if w is None or w.shape != self.plates[name]["w_das"].shape or not np.isfinite(w).all():
                ok = False
                break
        if not ok:
            return False
        for name in BOARDS:
            self.plates[name]["w"] = np.asarray(weights[name], np.complex64).copy()
        self.mvdr_active = True
        return True

    def export_mvdr_weights(self):
        if not self.mvdr_active:
            return None
        return {name: self.plates[name]["w"].copy() for name in BOARDS}

    def steer_audio(self, name, block, beam_idx):
        """Synthesize a single-channel 128-mic steered waveform [N] for plate `name` and beam `beam_idx`.

        Uses full-band (0-8 kHz) delay-and-sum steering so low-frequency rotor harmonics keep full
        128-mic array gain, and substitutes MVDR weights in 1.5-6.5 kHz when MVDR is active to null
        steady interferers.
        """
        p = self.plates[name]
        x = np.asarray(block, np.float32)
        n_samp = len(x)
        n = 1 + (n_samp - NFFT) // STEP
        if n < 1:
            return x.mean(1)
        idx = np.arange(NFFT)[None, :] + STEP * np.arange(n)[:, None]
        spec = np.fft.rfft(x[idx] * self.window[None, :, None], axis=1).astype(np.complex64, copy=False)  # [T, F_all, 128]
        lead = p["lead"][:, int(beam_idx)]                                        # [128]
        w_full = (np.exp(-2j * np.pi * self.freqs[:, None] * lead[None, :]) *
                  (p["g"][None, :] / 128.0)).astype(np.complex64)                 # [F_all, 128]
        if self.mvdr_active:
            w_full[self.bins] = p["w"][:, :, int(beam_idx)]
        y_spec = np.einsum("tfm,fm->tf", spec, w_full)                            # [T, F_all]
        frames = np.fft.irfft(y_spec, NFFT, axis=1).astype(np.float32) * self.window[None, :]
        out = np.zeros(n_samp, np.float32)
        norm = np.zeros(n_samp, np.float32)
        win2 = self.window * self.window
        for t in range(n):
            s = t * STEP
            out[s:s + NFFT] += frames[t]
            norm[s:s + NFFT] += win2
        valid = norm > 1e-6
        out[valid] /= norm[valid]
        return out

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

    def measure(self, name, block, return_cov=False):
        """block: int16/float [n, 128]. Returns (beam power [B], beam sub-band power [B, 3], mic power)
        or (pw, sub, mic, cov_sum [F, 128, 128], n_frames) when return_cov=True."""
        p = self.plates[name]
        x = np.asarray(block, np.float32)
        x = x - x.mean(0, keepdims=True)
        n = 1 + (len(x) - NFFT) // STEP
        if n < 1:
            raise ValueError("Audio block shorter than one FFT frame.")
        idx = np.arange(NFFT)[None, :] + STEP * np.arange(n)[:, None]
        spec = np.fft.rfft(x[idx] * self.window[None, :, None], axis=1)[:, self.bins, :]   # [T, F, 128]
        spec = spec.astype(np.complex64, copy=False)
        spec_g = spec * p["g"][None, None, :]
        mic = float(np.mean(np.abs(spec_g) ** 2))
        y = np.matmul(spec.transpose(1, 0, 2), p["w"])                                     # [F, T, B]
        pw = np.mean(np.abs(y) ** 2, axis=1)                                               # [F, B]
        sub = np.stack([pw[s].mean(0) for s in self.sub], -1)                              # [B, 3]
        if return_cov:
            xg = spec_g.transpose(1, 2, 0)                                                 # [F, 128, T]
            cov = np.matmul(xg, np.conj(xg.transpose(0, 2, 1)))                            # [F, 128, 128]
            return pw.mean(0), sub, mic, cov, n
        return pw.mean(0), sub, mic


class BeamDetector:
    """Per-beam statistics, per-beam adaptive background and a tracker for up to three directions.

    update() takes the newest 0.5 s of raw audio per plate (None for an unusable plate) and returns
    the beam_* fields added to every worker row.
    """

    def __init__(self, fan, layout, background=None, margin_db=6.0, fast_margin_db=9.0, floor_db=-16.0,
                 learn_s=LEARN_S, tracker=None, guard_db=GUARD_DB, use_mvdr=None, diag_load=MVDR_DIAG_LOAD):
        from tracker import MultiTracker, classify_track, primary
        self.fan, self.layout = fan.copy(), layout
        self.primary = primary
        self.margin_db, self.fast_margin_db, self.floor_db, self.guard_db = margin_db, fast_margin_db, floor_db, guard_db
        self.tracker = tracker or MultiTracker()
        self.classify_track = classify_track
        self.use_mvdr = mvdr_from_env() if use_mvdr is None else bool(use_mvdr)
        self.diag_load = float(diag_load)
        b = fan.n_beams
        self.hist = deque(maxlen=LONG_HOPS)        # per hop: (beam power [3,B], sub [3,B,3], mic [3])
        self.base = np.full((len(BOARDS), b), PRIOR_DB)
        # Each beam's own background variability (p95 above the median). A beam that fluctuates, such as
        # one pointing at a generator, needs a larger rise before it counts as a hit.
        self.spread_long = np.full((len(BOARDS), b), PRIOR_SPREAD[0])
        self.spread_short = np.full((len(BOARDS), b), PRIOR_SPREAD[1])
        self.source = "prior"
        self.learn_total = float(learn_s)
        self.learn_left = float(learn_s)
        self.learn_paused = 0.0
        self._cov_sums = {n: None for n in BOARDS}
        self._cov_counts = {n: 0 for n in BOARDS}
        self._quiet_cov_hops = 0
        if not self.use_mvdr and self.fan.mvdr_active:
            for p in self.fan.plates.values():
                p["w"] = p["w_das"].copy()
            self.fan.mvdr_active = False
        self._mvdr_fitted = bool(self.fan.mvdr_active)
        if background is not None:
            # Baselines belong to the beamformer they were measured with: MVDR backgrounds sit 10-15 dB
            # below delay-and-sum ones. A background for the other kind of beam is not used.
            if self.use_mvdr and background.get("mvdr") and background.get("mvdr_weights"):
                self._mvdr_fitted = bool(self.fan.load_mvdr_weights(background["mvdr_weights"]))
            if bool(background.get("mvdr")) != self.fan.mvdr_active:
                print(f"Beam fan: the site background was saved with {'MVDR' if background.get('mvdr') else 'delay-and-sum'}"
                      f" beams but {'MVDR' if self.fan.mvdr_active else 'delay-and-sum'} beams are in use;"
                      " learning the site instead.", file=sys.stderr, flush=True)
                background = None
        if background is not None:
            self.base = np.asarray([background["baseline_db"][n] for n in BOARDS], float)
            for key, attr in (("spread_long_db", "spread_long"), ("spread_short_db", "spread_short")):
                if key in background:
                    setattr(self, attr, np.asarray([background[key][n] for n in BOARDS], float))
            self.source = background.get("source", "site file")
            self.learn_left = 0.0
        self.tracks = []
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

    def update(self, blocks, end, quiet=True):
        t0 = time.perf_counter()
        learning = self.learn_left > 0
        # Alarm-gated background covariance collection: only on quiet (non-alarming) hops while learning,
        # so a drone that is already detected is not nulled, and a saved site background is never
        # replaced by a fit made later. Without MVDR weights by the end of learning, beams stay delay-and-sum.
        need_cov_hops = max(16, int(round(self.learn_total)))   # e.g. 60 quiet hops = 30 s for 60 s learn_s
        collect_cov = bool(self.use_mvdr and learning and quiet and not self._mvdr_fitted and self.learn_total >= 10.0)
        bp, sp, mp = [], [], []
        got_cov = False
        for name in BOARDS:
            block = blocks.get(name)
            if block is None or len(block) < NFFT:
                bp.append(None); sp.append(None); mp.append(None)
                continue
            if collect_cov:
                a, b, c, cov, nf = self.fan.measure(name, block, return_cov=True)
                self._cov_sums[name] = cov if self._cov_sums[name] is None else (self._cov_sums[name] + cov)
                self._cov_counts[name] += nf
                got_cov = True
            else:
                a, b, c = self.fan.measure(name, block)
            bp.append(a); sp.append(b); mp.append(c)
        if got_cov:
            self._quiet_cov_hops += 1
        self.hist.append((bp, sp, mp))
        self.t = end
        # Solve background-covariance MVDR once enough quiet background hops have accumulated.
        if collect_cov and self._quiet_cov_hops >= need_cov_hops:
            if self.fan.fit_mvdr(self._cov_sums, self._cov_counts, diag_load=self.diag_load):
                self._mvdr_fitted = True
                self.hist.clear()
                self.base[:] = PRIOR_DB
                self.spread_long[:] = PRIOR_SPREAD[0]
                self.spread_short[:] = PRIOR_SPREAD[1]
                # The statistic changed, so relearn its background before going READY.
                self.learn_left = max(self.learn_left, 0.5 * self.learn_total)
            self._cov_sums = {n: None for n in BOARDS}
            self._cov_counts = {n: 0 for n in BOARDS}
        short_db, long_db = self._coherence(SHORT_HOPS), self._coherence(LONG_HOPS)
        excess_long = long_db - self.base
        excess_short = short_db - self.base
        need_long = np.maximum(self.margin_db, self.spread_long + self.guard_db)
        need_short = np.maximum(self.fast_margin_db, self.spread_short + self.guard_db)
        # The absolute floor also applies to MVDR beams. Dropping it there (their backgrounds sit near -30 to
        # -35 dB) gave tracks on every update of the 17 Dec drone-free recording and wrong bearings at 20 m.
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
        self.tracks = tracks
        active = np.zeros_like(self.base, bool)
        for trk in tracks:
            for i, name in enumerate(BOARDS):
                for j, (az, el) in enumerate(self.fan.plates[name]["dirs"]):
                    active[i, j] |= abs(wrap180(az - trk["azimuth_deg"])) <= 30.0
        if quiet or not learning:
            self._learn(long_db, short_db, active)
        if learning:
            # Learning pauses while an alarm is up, so a drone present at start is not learned as
            # background, but it ends anyway after 3x its length so a noisy site cannot stall it.
            if quiet or self.learn_paused >= 2.0 * self.learn_total:
                self.learn_left = max(0.0, self.learn_left - 0.5)
            else:
                self.learn_paused += 0.5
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
            beam_mvdr=bool(self.fan.mvdr_active),
            beam_tracks=[dict(azimuth_deg=t["azimuth_deg"], elevation_deg=t["elevation_deg"], plate=t["plate"],
                              confidence=t["confidence"], age_s=t["age_s"], score_db=t["score"]) for t in tracks],
            beam_score_db=round(float(np.nanmax(excess_long - need_long)), 2) if finite.any() else None,
            beam_coherence_db=round(float(np.nanmax(long_db)), 2) if finite.any() else None,
            beam_mirrored=int(mirrored.sum()),
            beam_background=self.source,
            beam_ms=round(1000 * (time.perf_counter() - t0), 1),
        )

    def loud_beams(self):
        """[3, B] beams whose background is LOUD_DB above their plate's median: steady loud sources such
        as a generator or its back image. Steering the models at them only feeds them known nuisances."""
        med = np.nanmedian(self.base, axis=1, keepdims=True)
        return self.base >= med + LOUD_DB

    def steer_targets(self, min_age_s=STEER_MIN_TRACK_S):
        """{plate: beam} to steer into the models: the strongest confirmed track per plate that has
        lasted min_age_s and does not point at a known loud background beam. Empty while learning."""
        if self.learn_left > 0:
            return {}
        loud = self.loud_beams()
        out, best = {}, {}
        for trk in self.tracks:
            name, beam = trk.get("plate"), trk.get("beam")
            if name not in BOARDS or beam is None or trk.get("age_s", 0.0) < min_age_s:
                continue
            if loud[BOARDS.index(name), int(beam)]:
                continue
            if trk["score"] > best.get(name, -np.inf):
                out[name], best[name] = int(beam), trk["score"]
        return out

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
                    mvdr=bool(self.fan.mvdr_active),
                    baseline_db={n: [round(float(v), 3) for v in self.base[i]] for i, n in enumerate(BOARDS)},
                    spread_long_db={n: [round(float(v), 3) for v in self.spread_long[i]] for i, n in enumerate(BOARDS)},
                    spread_short_db={n: [round(float(v), 3) for v in self.spread_short[i]] for i, n in enumerate(BOARDS)})


class BeamDecision:
    """Final SkyEar 8 Beam decision from broadside Hybrid, 360° steered Hybrid, and beam tracks.

    Broadside Hybrid alerts are never dropped. When the 128-mic steered channel, aimed at a confirmed
    beam track that is not a known loud background source, triggers the same Hybrid ensemble
    (`steered_present`), it raises an alarm as well. Only once the beam fan is READY.
    Optionally (min_elevation set, for trials) a confirmed track at or above min_elevation raises an
    alarm on its own.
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

    def update(self, beam, t, hybrid_present, steered_present=False):
        if beam.get("beam_status") != "READY":
            # While learning (or unavailable) broadside Hybrid decides alone: the steered channel has no
            # site background yet, and on 17 Dec it alarmed on the generator during a cold start.
            return None, None
        tracks = []
        if beam.get("beam_present"):
            tracks = beam.get("beam_tracks") or [dict(elevation_deg=beam.get("beam_elevation_deg"))]
        if hybrid_present:
            return True, ("Hybrid + beam track" if tracks else "Hybrid")
        if steered_present:
            return True, ("Steered 360° Hybrid + beam track" if tracks else "Steered 360° Hybrid")
        if self.min_elevation is not None and any(
                k.get("elevation_deg") is not None and k["elevation_deg"] >= self.min_elevation for k in tracks):
            return True, "elevated track"
        return False, ("beam track only, no alarm" if tracks else None)


class SteeredRing:
    """Steered 128-mic waveform per plate, extended by 0.5 s per update instead of re-steering 2 s.

    Re-steering a 2 s window costs about 4x more (166 ms against 44 ms per plate on the development
    PC). The ring holds steered audio ending STEER_LAG samples before the newest raw sample, the last
    point where overlap-add is complete. It is rebuilt when the beam changes or updates are not
    contiguous.
    """

    def __init__(self, fan, window):
        self.fan, self.window = fan, int(window)
        self.state = {}                       # plate -> (beam, end, ring)

    @staticmethod
    def _block_len(out_len):
        """Raw samples to steer so out_len samples ending STEER_LAG before the end are fully overlapped."""
        n = out_len + STEER_LAG + STEP
        return n + (-(n - NFFT)) % STEP

    def _segment(self, name, board_latest, beam, out_len):
        n = self._block_len(out_len)
        raw = board_latest(n)
        if raw is None or len(raw) < n:
            return None
        y = self.fan.steer_audio(name, raw, beam)
        return y[n - STEER_LAG - out_len:n - STEER_LAG]

    def get(self, name, board_latest, beam, end):
        beam = int(beam)
        prev = self.state.get(name)
        if prev is not None and prev[0] == beam and abs(end - prev[1] - HOP / FS) < 1e-3:
            new = self._segment(name, board_latest, beam, HOP)
            if new is None:
                return None
            ring = np.concatenate([prev[2][HOP:], new])
        else:
            ring = self._segment(name, board_latest, beam, self.window)
            if ring is None:
                return None
        self.state[name] = (beam, end, ring)
        return ring

    def drop(self, name=None):
        if name is None:
            self.state.clear()
        else:
            self.state.pop(name, None)


def _mvdr_sidecar(path):
    return Path(path).with_suffix(".mvdr.npz")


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
    sidecar = _mvdr_sidecar(path)
    if data.get("mvdr") and sidecar.is_file():
        try:
            with np.load(sidecar, allow_pickle=False) as f:
                data["mvdr_weights"] = {n: f[n].astype(np.complex64) for n in BOARDS}
        except (OSError, KeyError, ValueError):
            pass
    return data


def save_background(path, data, mvdr_weights=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = {k: v for k, v in data.items() if k != "mvdr_weights"}
    path.write_text(json.dumps(clean, indent=1), encoding="utf-8")
    if mvdr_weights is not None:
        np.savez_compressed(_mvdr_sidecar(path), **{n: np.asarray(mvdr_weights[n], np.complex64) for n in BOARDS})
