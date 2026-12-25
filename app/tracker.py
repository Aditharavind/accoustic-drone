"""Single-target track-before-detect for the beam fan, plus a first rule-based track classifier.

Each 0.5 s update brings the beams that rose above their own background (hits). A drone keeps
producing hits from about the same direction for many seconds. Wind gusts, single shouts and door
slams produce scattered or short-lived hits. A track is confirmed when at least `need` of the last
`window` updates have a hit within `tol_deg` of the track's direction, and released when fewer than
`release` remain (hysteresis, so a drone does not flicker on and off).

This first version follows one dominant source. Two drones at once are reported as the stronger one.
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


class Tracker:
    def __init__(self, hop_s=0.5, window=10, need=6, release=3, tol_deg=25.0,
                 low_fast_deg_s=20.0):
        self.hop_s, self.window, self.need, self.release, self.tol = hop_s, window, need, release, tol_deg
        self.low_fast_deg_s = low_fast_deg_s
        self.hist = deque(maxlen=window)    # per update: best hit dict or None
        self.confirmed = False
        self.started = None
        self.direction = None

    def reset(self):
        self.hist.clear()
        self.confirmed = False
        self.started = None
        self.direction = None

    def update(self, hits, now):
        best = max(hits, key=lambda h: h["score"]) if hits else None
        # Prefer a hit near the existing track, so a brief louder source elsewhere does not steal it.
        if hits and self.direction is not None:
            near = [h for h in hits if abs(_diff(h["az"], self.direction)) <= self.tol]
            if near:
                best = max(near, key=lambda h: h["score"])
        self.hist.append(dict(best, t=now) if best else None)
        seen = [h for h in self.hist if h is not None]
        if seen:
            ref = self.direction if self.direction is not None else best["az"] if best else seen[-1]["az"]
            close = [h for h in seen if abs(_diff(h["az"], ref)) <= self.tol]
            if len(close) < len(seen) / 2:         # the newest cluster wins if the old one died out
                ref = seen[-1]["az"]
                close = [h for h in seen if abs(_diff(h["az"], ref)) <= self.tol]
            self.direction = _circmean([h["az"] for h in close], [max(h["score"], 0.1) for h in close])
        else:
            close = []
            self.direction = None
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
            if np.ptp(t) > 0:
                rate = abs(np.degrees(np.polyfit(t, az, 1)[0]))
                low_fast = rate > self.low_fast_deg_s
        return dict(
            confirmed=self.confirmed,
            azimuth_deg=round(self.direction, 1) if self.confirmed and self.direction is not None else None,
            elevation_deg=el if self.confirmed else None,
            plate=latest["plate"] if self.confirmed and latest else None,
            beam=latest["beam"] if self.confirmed and latest else None,
            confidence=round(count / self.window, 2),
            age_s=round(now - self.started + self.hop_s, 1) if self.confirmed else 0.0,
            low_fast=bool(low_fast),
        )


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
