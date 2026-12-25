"""Beam fan: steering direction, noise behaviour, detection, timing and the saved site background."""
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import time
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import array_layout
import beamfan
from sound_direction import array_geometry

FS = beamfan.FS


def plane_wave(positions, speed, az, el, n, rng, level=1000.0, noise=0.0):
    """128-channel block: band-limited noise arriving from (az, el), plus independent mic noise."""
    s = rng.standard_normal(n)
    S = np.fft.rfft(s)
    f = np.fft.rfftfreq(n, 1.0 / FS)
    S[(f < 800) | (f > 7000)] = 0
    lead = positions @ beamfan.unit(az, el) / speed
    X = S[:, None] * np.exp(2j * np.pi * f[:, None] * lead[None, :])
    x = np.fft.irfft(X, n, axis=0)
    x *= level / x.std()
    return x + noise * rng.standard_normal(x.shape)


class BeamFanTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.layout = array_layout.factory()
        cls.positions, cls.speed = array_geometry(32.0, cls.layout)
        cls.fan = beamfan.BeamFan(cls.positions, cls.speed, cls.layout)
        cls.rng = np.random.default_rng(7)

    def test_peak_points_at_source(self):
        yaw = self.layout["C9"]["yaw_deg"]
        for off, el in ((0, 0), (30, 20), (-45, 40)):
            az = (yaw + off) % 360
            x = plane_wave(self.positions["C9"], self.speed, az, el, beamfan.HOP, self.rng)
            bp, sub, mic = self.fan.measure("C9", x)
            coh = 10 * np.log10(bp / mic)
            best = int(np.argmax(coh))
            baz, bel = self.fan.plates["C9"]["dirs"][best]
            self.assertLess(abs(beamfan.wrap180(baz - az)), 1e-6, (off, el, baz, bel))
            self.assertEqual(bel, el)
            self.assertGreater(coh[best], -1.0)

    def test_uncorrelated_noise_is_minus_21_db(self):
        x = self.rng.standard_normal((beamfan.HOP, 128)) * 300
        bp, sub, mic = self.fan.measure("A8", x)
        coh = 10 * np.log10(bp / mic)
        self.assertLess(abs(np.median(coh) + 21.07), 0.6)
        self.assertLess(coh.max(), -19.0)

    def test_detects_and_tracks_a_steady_source(self):
        det = beamfan.BeamDetector(self.fan, self.layout, background=None, learn_s=0.0)
        yaw = self.layout["B2"]["yaw_deg"]
        az = (yaw + 15) % 360
        rows = []
        for hop in range(24):
            blocks = {k: self.rng.standard_normal((beamfan.HOP, 128)) * 300 for k in beamfan.BOARDS}
            blocks["B2"] = plane_wave(self.positions["B2"], self.speed, az, 20, beamfan.HOP, self.rng, level=100, noise=300)
            rows.append(det.update(blocks, (hop + 1) * 0.5))
        last = rows[-1]
        self.assertTrue(last["beam_present"], last)
        self.assertEqual(last["beam_plate"], "B2")
        self.assertLess(abs(beamfan.wrap180(last["beam_azimuth_deg"] - az)), 10)
        first = next(i for i, r in enumerate(rows) if r["beam_present"])
        self.assertLessEqual(first, 12)

    def test_noise_only_raises_no_track(self):
        det = beamfan.BeamDetector(self.fan, self.layout, background=None, learn_s=0.0)
        for hop in range(30):
            blocks = {k: self.rng.standard_normal((beamfan.HOP, 128)) * 300 for k in beamfan.BOARDS}
            row = det.update(blocks, (hop + 1) * 0.5)
            self.assertFalse(row["beam_track"], row)

    def test_learning_absorbs_a_steady_interferer(self):
        det = beamfan.BeamDetector(self.fan, self.layout, background=None, learn_s=30.0)
        yaw = self.layout["A8"]["yaw_deg"]
        rows = []
        for hop in range(120):
            blocks = {k: self.rng.standard_normal((beamfan.HOP, 128)) * 300 for k in beamfan.BOARDS}
            blocks["A8"] = plane_wave(self.positions["A8"], self.speed, yaw, 0, beamfan.HOP, self.rng, level=100, noise=300)
            rows.append(det.update(blocks, (hop + 1) * 0.5))
        self.assertEqual(rows[0]["beam_status"], "LEARNING")
        self.assertTrue(all(not r["beam_track"] for r in rows[80:]))

    def test_update_time_budget(self):
        det = beamfan.BeamDetector(self.fan, self.layout, background=None, learn_s=0.0)
        blocks = {k: self.rng.standard_normal((beamfan.HOP, 128)).astype(np.float32) for k in beamfan.BOARDS}
        det.update(blocks, 0.5)
        t = time.perf_counter()
        for i in range(5):
            det.update(blocks, 1.0 + i * 0.5)
        per = (time.perf_counter() - t) / 5
        self.assertLess(per, 0.25, f"{per*1000:.0f} ms per update")

    def test_background_round_trip_and_layout_check(self):
        det = beamfan.BeamDetector(self.fan, self.layout, background=None, learn_s=0.0)
        det.base[:] = -17.5
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "bg.json"
            beamfan.save_background(path, det.background("test"))
            loaded = beamfan.load_background(path, self.layout)
            self.assertIsNotNone(loaded)
            again = beamfan.BeamDetector(self.fan, self.layout, background=loaded)
            self.assertEqual(again.learn_left, 0.0)
            np.testing.assert_allclose(again.base, -17.5)
            moved = {k: dict(v) for k, v in self.layout.items()}
            moved["A8"]["yaw_deg"] += 10
            self.assertIsNone(beamfan.load_background(path, moved))


if __name__ == "__main__":
    unittest.main()
