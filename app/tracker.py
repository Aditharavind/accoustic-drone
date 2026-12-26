"""Track-before-detect for the beam fan (up to three directions at once), plus a first rule-based classifier.

Each 0.5 s update brings the beams that rose above their own background (hits). A drone keeps
producing hits from about the same direction for many seconds. Wind gusts, single shouts and door
slams produce scattered or short-lived hits. A track is confirmed when at least `need` of the last
`window` updates have a hit within `tol_deg` of the track's direction, and released when fewer than
`release` remain (hysteresis, so a drone does not flicker on and off).

Tracker follows one direction. MultiTracker runs up to `max_tracks` of them, so a steady ground source
in one sector cannot capture the only track while a drone is in another (seen on 17 Dec: an
intermittent source near 80 degrees on B2 took the single track from the hexa at 0 degrees on C9).
"""
from __future__ import annotations

from collections import deque

import numpy as np


def _circmean(deg, weights=None):
    r = np.radians(np.asarray(deg, float))
    w = np.ones_like(r) if weights is None else np.asarray(weights, float)
    return float(np.degrees(np.arctan2((w * np.sin(r)).sum(), (w * np.cos(r)).sum())) % 360.0)


def _diff(a, b):
    return (np.asarray(a, float) - b + 180.0) % 360.0 - 180.0


class AzimuthKalman:
    """2-state constant-velocity circular Kalman filter [theta_deg, theta_dot_deg_s] (EchoHawk Sec. 7)."""

    def __init__(self, q_pos=4.0, q_vel=25.0, r_meas=64.0):
        self.q_pos, self.q_vel, self.r_meas = float(q_pos), float(q_vel), float(r_meas)
        self.x = None
        self.P = None
        self.last_t = None

    def reset(self):
        self.x = None
        self.P = None
        self.last_t = None

    def update(self, az_deg, now):
        az = float(az_deg) % 360.0
        if self.x is None or self.last_t is None or now <= self.last_t:
            self.x = np.array([az, 0.0], float)
            self.P = np.diag([self.r_meas, 100.0])
            self.last_t = float(now)
            return az, 0.0
        dt = max(float(now) - self.last_t, 1e-3)
        self.last_t = float(now)
        F = np.array([[1.0, dt], [0.0, 1.0]], float)
        Q = np.array([[self.q_pos * dt, 0.0], [0.0, self.q_vel * dt]], float)
        x_pred = F @ self.x
        x_pred[0] %= 360.0
        P_pred = F @ self.P @ F.T + Q
        innov = float(_diff(az, x_pred[0]))
        S = P_pred[0, 0] + self.r_meas
        K = P_pred[:, 0] / S
        self.x = x_pred + K * innov
        self.x[0] %= 360.0
        self.P = (np.eye(2) - np.outer(K, np.array([1.0, 0.0]))) @ P_pred
        return float(self.x[0]), float(self.x[1])


class Tracker:
    def __init__(self, hop_s=0.5, window=10, need=6, release=3, tol_deg=25.0,
                 low_fast_deg_s=20.0):
        self.hop_s, self.window, self.need, self.release, self.tol = hop_s, window, need, release, tol_deg
        self.low_fast_deg_s = low_fast_deg_s
        self.hist = deque(maxlen=window)    # per update: best hit dict or None
        self.confirmed = False
        self.started = None
        self.direction = None
        self.kalman = AzimuthKalman()

    def reset(self):
        self.hist.clear()
        self.confirmed = False
        self.started = None
        self.direction = None
        self.kalman.reset()

    def update(self, hits, now):
        best = max(hits, key=lambda h: h["score"]) if hits else None
        # Prefer a hit near the existing track, so a brief louder source elsewhere does not steal it.
        if hits and self.direction is not None:
            near = [h for h in hits if abs(_diff(h["az"], self.direction)) <= self.tol]
            if near:
                best = max(near, key=lambda h: h["score"])
        self.hist.append(dict(best, t=now) if best else None)
        seen = [h for h in self.hist if h is not None]
        kf_dir, kf_rate = None, 0.0
        if seen:
            ref = self.direction if self.direction is not None else best["az"] if best else seen[-1]["az"]
            close = [h for h in seen if abs(_diff(h["az"], ref)) <= self.tol]
            if len(close) < len(seen) / 2:         # the newest cluster wins if the old one died out
                ref = seen[-1]["az"]
                close = [h for h in seen if abs(_diff(h["az"], ref)) <= self.tol]
                self.kalman.reset()
            self.direction = _circmean([h["az"] for h in close], [max(h["score"], 0.1) for h in close])
            if best is not None and abs(_diff(best["az"], self.direction)) <= self.tol:
                kf_dir, kf_rate = self.kalman.update(best["az"], now)
            else:
                kf_dir = self.direction
        else:
            close = []
            self.direction = None
            self.kalman.reset()
        count = len(close)
        if not self.confirmed and count >= self.need:
            self.confirmed, self.started = True, now
        elif self.confirmed and count < self.release:
            self.confirmed, self.started = False, None
        latest = close[-1] if close else None
        el = float(np.median([h["el"] for h in close])) if close else None
        low_fast = False
        if self.confirmed and len(close) >= 4 and el is not None and el <= 5.0:
            t = np.array([h["t"] for h in close])
            az = np.unwrap(np.radians([h["az"] for h in close]))
            fit_rate = abs(np.degrees(np.polyfit(t, az, 1)[0])) if np.ptp(t) > 0 else 0.0
            low_fast = max(fit_rate, abs(kf_rate)) > self.low_fast_deg_s
        report_dir = kf_dir if kf_dir is not None else self.direction
        return dict(
            confirmed=self.confirmed,
            azimuth_deg=round(report_dir, 1) if self.confirmed and report_dir is not None else None,
            elevation_deg=el if self.confirmed else None,
            plate=latest["plate"] if self.confirmed and latest else None,
            beam=latest["beam"] if self.confirmed and latest else None,
            confidence=round(count / self.window, 2),
            age_s=round(now - self.started + self.hop_s, 1) if self.confirmed else 0.0,
            low_fast=bool(low_fast),
            az_rate_deg_s=round(kf_rate, 1) if self.confirmed else 0.0,
        )


class MultiTracker:
    """Several Trackers, one per direction. Hits are shared out by azimuth; spare hits start a new track."""

    def __init__(self, max_tracks=3, **kw):
        self.max_tracks, self.kw = max_tracks, kw
        self.tol = kw.get("tol_deg", 25.0)
        self.tracks = []                    # list of [Tracker, last result]

    def reset(self):
        self.tracks = []

    def update(self, hits, now):
        free = sorted(hits, key=lambda h: -h["score"])
        results = []
        # Existing tracks first, strongest-confirmed first, each takes the hits near its direction.
        for entry in sorted(self.tracks, key=lambda e: (not e[1]["confirmed"], -e[1]["confidence"])):
            trk = entry[0]
            mine = [h for h in free if trk.direction is not None and abs(_diff(h["az"], trk.direction)) <= trk.tol]
            free = [h for h in free if h not in mine]
            entry[1] = trk.update(mine, now)
        # Drop tracks with no hits left in their window.
        self.tracks = [e for e in self.tracks if any(h is not None for h in e[0].hist)]
        # Spare hits start new tracks, strongest cluster first. With every slot taken, a new cluster
        # replaces the unconfirmed track with the fewest hits; confirmed tracks are never replaced.
        while free:
            if len(self.tracks) >= self.max_tracks:
                weak = [e for e in self.tracks if not e[1]["confirmed"]]
                if not weak:
                    break
                self.tracks.remove(min(weak, key=lambda e: sum(h is not None for h in e[0].hist)))
            seed = free[0]
            mine = [h for h in free if abs(_diff(h["az"], seed["az"])) <= self.tol]
            free = [h for h in free if h not in mine]
            trk = Tracker(**self.kw)
            self.tracks.append([trk, trk.update(mine, now)])
        for trk, res in self.tracks:
            if res["confirmed"]:
                recent = [h["score"] for h in trk.hist if h is not None]
                results.append(dict(res, score=round(float(np.mean(recent)), 2) if recent else 0.0))
        return results


def primary(tracks, min_elevation=10.0):
    """The track to show first: an elevated one if any, else the most persistent, then the strongest."""
    if not tracks:
        return None
    return max(tracks, key=lambda t: ((t["elevation_deg"] or 0.0) >= min_elevation, t["confidence"], t["score"]))


def classify_track(track, features):
    """First, rule-based classifier for a confirmed track.

    A model trained on fresh, labelled field tracks should replace these rules. Its input is the
    `track` dict from Tracker.update plus `features` from BeamDetector._track_features.
    Rules: a confirmed track is drone-like unless it moves fast at low elevation (vehicle-like).
    The low-fast flag is advisory by default because the 17 Dec hexa flew only 1-5 degrees high.
    """
    if not track.get("confirmed"):
        return dict(label="none", drone_like=False)
    if track.get("low_fast"):
        return dict(label="low-fast (check traffic)", drone_like=True)
    return dict(label="drone-like", drone_like=True)
