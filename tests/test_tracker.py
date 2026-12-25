"""Tracker confirmation, hysteresis, scattered hits and the low-fast advisory."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from tracker import Tracker, classify_track


def hit(az, el=20.0, score=8.0, plate="C9", beam=4):
    return dict(score=score, az=az, el=el, plate=plate, beam=beam)


class TrackerTest(unittest.TestCase):
    def test_confirms_after_need_hits_and_reports_direction(self):
        tr = Tracker()
        out = [tr.update([hit(100 + (i % 3))], 0.5 * (i + 1)) for i in range(8)]
        self.assertFalse(out[4]["confirmed"])
        self.assertTrue(out[5]["confirmed"])
        self.assertLess(abs(out[-1]["azimuth_deg"] - 101), 2)
        self.assertEqual(out[-1]["plate"], "C9")

    def test_hysteresis_holds_then_releases(self):
        tr = Tracker()
        for i in range(10):
            tr.update([hit(40)], 0.5 * (i + 1))
        states = [tr.update([], 5.5 + 0.5 * i)["confirmed"] for i in range(10)]
        self.assertTrue(states[0])          # 9 of the last 10 still close
        self.assertFalse(states[-1])
        self.assertEqual(states.index(False), 7)   # released below 3 of 10

    def test_scattered_hits_do_not_confirm(self):
        tr = Tracker()
        rng = np.random.default_rng(3)
        for i in range(40):
            hits = [hit(float(rng.uniform(0, 360)))] if i % 2 == 0 else []
            self.assertFalse(tr.update(hits, 0.5 * (i + 1))["confirmed"])

    def test_wraps_around_north(self):
        tr = Tracker()
        for i in range(10):
            out = tr.update([hit(358 if i % 2 else 3)], 0.5 * (i + 1))
        self.assertTrue(out["confirmed"])
        self.assertLess(min(out["azimuth_deg"], 360 - out["azimuth_deg"]), 3)

    def test_low_fast_is_flagged_but_advisory(self):
        tr = Tracker(tol_deg=40)
        for i in range(10):
            out = tr.update([hit(10 + 12 * i, el=0.0)], 0.5 * (i + 1))
        self.assertTrue(out["confirmed"])
        self.assertTrue(out["low_fast"])
        cls = classify_track(out, {})
        self.assertTrue(cls["drone_like"])
        self.assertIn("traffic", cls["label"])

    def test_prefers_hits_near_existing_track(self):
        tr = Tracker()
        for i in range(8):
            tr.update([hit(200)], 0.5 * (i + 1))
        out = tr.update([hit(200, score=7), hit(20, score=15)], 4.5)
        self.assertLess(abs(out["azimuth_deg"] - 200), 1)


if __name__ == "__main__":
    unittest.main()
