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

    def test_mirror_table_pairs_front_and_back(self):
        stand = array_layout.field_stand_1217()
        pos, speed = array_geometry(30.0, stand)
        fan = beamfan.BeamFan(pos, speed, stand)
        names = list(beamfan.BOARDS)
        mp, mb = fan.mirror

        def partner(plate, az, el):
            j = fan.plates[plate]["dirs"].index((float(az), float(el)))
            return names[mp[names.index(plate), j]], fan.plates[names[mp[names.index(plate), j]]]["dirs"][mb[names.index(plate), j]]

        # C9 faces 0, B2 120 and A8 240: 300 on A8 and 60 on B2 are the back images of 0 on C9.
        self.assertEqual(partner("A8", 300, 0), ("C9", (0.0, 0.0)))
        self.assertEqual(partner("B2", 60, 20), ("C9", (0.0, 20.0)))
        self.assertEqual(partner("C9", 0, 0)[1][0], 180.0)
        self.assertTrue((mp >= 0).all())

    def test_back_image_does_not_form_a_track(self):
        """Source straight ahead of C9, heard 13 dB weaker through the backs of A8 and B2."""
        stand = array_layout.field_stand_1217()
        pos, speed = array_geometry(30.0, stand)
        fan = beamfan.BeamFan(pos, speed, stand)
        det = beamfan.BeamDetector(fan, stand, background=None, learn_s=0.0)
        for hop in range(24):
            s = self.rng.integers(1 << 30)
            blocks = {}
            for k in beamfan.BOARDS:
                level = 100 if k == "C9" else 100 * 10 ** (-13 / 20)
                blocks[k] = plane_wave(pos[k], speed, 0, 0, beamfan.HOP, np.random.default_rng(s), level=level)
                blocks[k] = blocks[k] + 300 * self.rng.standard_normal(blocks[k].shape)
            row = det.update(blocks, (hop + 1) * 0.5)
        self.assertTrue(row["beam_track"], row)
        self.assertEqual(row["beam_plate"], "C9")
        self.assertLess(abs(beamfan.wrap180(row["beam_azimuth_deg"])), 10)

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

    def test_mvdr_nulls_steady_interferer_and_preserves_target(self):
        fan = beamfan.BeamFan(self.positions, self.speed, self.layout)
        yaw = self.layout["C9"]["yaw_deg"]
        interf_az = (yaw + 30) % 360
        target_az = (yaw - 30) % 360
        cov_sum, count = None, 0
        for _ in range(12):
            bg = plane_wave(self.positions["C9"], self.speed, interf_az, 0, beamfan.HOP, self.rng, level=1200, noise=100)
            _, _, _, cov, nf = fan.measure("C9", bg, return_cov=True)
            cov_sum = cov if cov_sum is None else cov_sum + cov
            count += nf
        # Measure interferer leakage in the target beam before MVDR (delay-and-sum)
        j_target = fan.plates["C9"]["dirs"].index((float(target_az), 0.0))
        test_interf = plane_wave(self.positions["C9"], self.speed, interf_az, 0, beamfan.HOP, self.rng, level=1200, noise=100)
        bp_das, _, _ = fan.measure("C9", test_interf)
        self.assertTrue(fan.fit_mvdr({"C9": cov_sum}, {"C9": count}, diag_load=0.01))
        self.assertTrue(fan.mvdr_active)
        bp_mvdr, _, _ = fan.measure("C9", test_interf)
        # Interferer power leaking into target beam drops substantially under MVDR
        null_db = 10 * np.log10(bp_das[j_target] / max(bp_mvdr[j_target], 1e-20))
        self.assertGreater(null_db, 10.0, f"Expected >10 dB MVDR nulling, got {null_db:.1f} dB")
        # Target at target_az still keeps unity distortionless gain
        test_target = plane_wave(self.positions["C9"], self.speed, target_az, 0, beamfan.HOP, self.rng, level=1000, noise=0)
        bp_t, _, mic_t = fan.measure("C9", test_target)
        self.assertGreater(10 * np.log10(bp_t[j_target] / mic_t), -1.5)

    def test_steer_audio_recovers_offaxis_128mic_array_gain(self):
        fan = beamfan.BeamFan(self.positions, self.speed, self.layout)
        yaw = self.layout["C9"]["yaw_deg"]
        off_az = (yaw + 45) % 360
        j_off = fan.plates["C9"]["dirs"].index((float(off_az), 0.0))
        # Pure off-axis signal + noise: broadside mean attenuates off-axis, steered 128-mic recovers it
        sig = plane_wave(self.positions["C9"], self.speed, off_az, 0, beamfan.HOP, self.rng, level=1000, noise=0)
        broadside_rms = float(np.std(sig.mean(1)))
        steered_rms = float(np.std(fan.steer_audio("C9", sig, j_off)))
        gain_db = 20 * np.log10(steered_rms / max(broadside_rms, 1e-12))
        self.assertGreater(gain_db, 10.0, f"Expected >10 dB off-axis steering gain over broadside, got {gain_db:.1f} dB")

    def test_mvdr_sidecar_round_trip(self):
        fan = beamfan.BeamFan(self.positions, self.speed, self.layout)
        covs, counts = {}, {}
        for k in beamfan.BOARDS:
            blk = self.rng.standard_normal((beamfan.HOP, 128)) * 200
            _, _, _, cov, nf = fan.measure(k, blk, return_cov=True)
            covs[k], counts[k] = cov, nf
        self.assertTrue(fan.fit_mvdr(covs, counts))
        det = beamfan.BeamDetector(fan, self.layout, background=None, learn_s=0.0, use_mvdr=True)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "bg.json"
            beamfan.save_background(path, det.background("mvdr-test"), mvdr_weights=fan.export_mvdr_weights())
            loaded = beamfan.load_background(path, self.layout)
            self.assertIsNotNone(loaded)
            self.assertIn("mvdr_weights", loaded)
            fan2 = beamfan.BeamFan(self.positions, self.speed, self.layout)
            det2 = beamfan.BeamDetector(fan2, self.layout, background=loaded, use_mvdr=True)
            self.assertTrue(det2.fan.mvdr_active)
            np.testing.assert_allclose(det2.fan.plates["C9"]["w"], fan.plates["C9"]["w"])
            det3 = beamfan.BeamDetector(beamfan.BeamFan(self.positions, self.speed, self.layout), self.layout,
                                        background=loaded, use_mvdr=False)
            self.assertFalse(det3.fan.mvdr_active, "MVDR weights must be ignored when MVDR is off")
            self.assertEqual(det3.source, "prior", "MVDR baselines must not be used with delay-and-sum beams")
            self.assertGreater(det3.learn_left, 0.0)
            del loaded["mvdr_weights"]
            det4 = beamfan.BeamDetector(beamfan.BeamFan(self.positions, self.speed, self.layout), self.layout,
                                        background=loaded, use_mvdr=True)
            self.assertEqual(det4.source, "prior", "MVDR baselines without their weights must not be used")

    def test_mvdr_is_opt_in(self):
        import os
        old = os.environ.pop("SKYEAR_BEAM_MVDR", None)
        try:
            self.assertFalse(beamfan.BeamDetector(self.fan, self.layout).use_mvdr)
            os.environ["SKYEAR_BEAM_MVDR"] = "1"
            self.assertTrue(beamfan.BeamDetector(self.fan, self.layout).use_mvdr)
        finally:
            os.environ.pop("SKYEAR_BEAM_MVDR", None)
            if old is not None:
                os.environ["SKYEAR_BEAM_MVDR"] = old

    def noise_blocks(self, rng):
        return {k: rng.standard_normal((beamfan.HOP, 128)) * 300 for k in beamfan.BOARDS}

    def test_saved_background_is_not_replaced_by_a_late_mvdr_fit(self):
        det0 = beamfan.BeamDetector(self.fan, self.layout, learn_s=0.0, use_mvdr=False)
        bg = det0.background("site")
        bg["baseline_db"] = {n: [-12.0] * self.fan.n_beams for n in beamfan.BOARDS}
        det = beamfan.BeamDetector(self.fan, self.layout, background=bg, use_mvdr=True)
        ref = beamfan.BeamDetector(self.fan, self.layout, background=bg, use_mvdr=False)
        rng = np.random.default_rng(3)
        for h in range(70):                       # 35 s of quiet audio, more than the 30 s an MVDR fit needs
            blocks = self.noise_blocks(rng)
            out = det.update(blocks, (h + 1) * 0.5, quiet=True)
            ref.update(blocks, (h + 1) * 0.5, quiet=True)
            self.assertNotEqual(out["beam_status"], "LEARNING")
        self.assertFalse(det.fan.mvdr_active)
        np.testing.assert_allclose(det.base, ref.base, err_msg="the saved site background must not be reset")

    def test_mvdr_fit_while_learning_relearns_its_background(self):
        det = beamfan.BeamDetector(self.fan, self.layout, learn_s=16.0, use_mvdr=True)
        rng = np.random.default_rng(4)
        rows = [det.update(self.noise_blocks(rng), (h + 1) * 0.5, quiet=bool(h % 2)) for h in range(80)]
        self.assertTrue(det.fan.mvdr_active)
        fit = next(i for i, r in enumerate(rows) if r["beam_mvdr"])
        ready = next(i for i, r in enumerate(rows) if r["beam_status"] == "READY")
        self.assertGreater(fit, 16, "covariance only from quiet hops")
        self.assertGreaterEqual(ready - fit, 16, "the background must be relearned after the MVDR fit")

    def test_learning_pauses_while_alarmed_but_ends(self):
        det = beamfan.BeamDetector(self.fan, self.layout, learn_s=4.0, use_mvdr=False)
        rng = np.random.default_rng(5)
        for h in range(4):
            det.update(self.noise_blocks(rng), (h + 1) * 0.5, quiet=False)
        self.assertEqual(det.learn_left, 4.0)
        for h in range(4, 40):
            det.update(self.noise_blocks(rng), (h + 1) * 0.5, quiet=False)
        self.assertEqual(det.learn_left, 0.0, "a site that never goes quiet must still finish learning")

    def test_steer_targets_need_a_lasting_track_away_from_loud_beams(self):
        det = beamfan.BeamDetector(self.fan, self.layout, learn_s=0.0, use_mvdr=False)
        trk = dict(plate="C9", beam=4, score=10.0, age_s=3.0)
        det.tracks = [trk]
        self.assertEqual(det.steer_targets(), {"C9": 4})
        det.tracks = [dict(trk, age_s=1.0)]
        self.assertEqual(det.steer_targets(), {}, "a track younger than 2 s is not steered")
        det.tracks = [trk]
        det.base[beamfan.BOARDS.index("C9"), 4] = det.base.mean() + 10.0
        self.assertEqual(det.steer_targets(), {}, "a beam on a known loud source is not steered")
        det.learn_left = 5.0
        det.base[:] = beamfan.PRIOR_DB
        self.assertEqual(det.steer_targets(), {}, "nothing is steered while learning")

    def test_steered_ring_matches_direct_steering(self):
        x = plane_wave(self.positions["C9"], self.speed, (self.layout["C9"]["yaw_deg"] + 30.0) % 360, 0.0,
                       48000, np.random.default_rng(6), level=500.0, noise=100.0).astype(np.float32)
        n_now = {"n": 32000}
        latest = lambda n: x[n_now["n"] - n:n_now["n"]] if n <= n_now["n"] else None
        ring = beamfan.SteeredRing(self.fan, 16000)
        for i, n in enumerate((32000, 40000, 48000)):
            n_now["n"] = n
            got = ring.get("C9", latest, 6, 2.0 + i * 0.5)
        lag = beamfan.STEER_LAG
        direct = self.fan.steer_audio("C9", x[48000 - 16000 - lag - 2048:48000], 6)[2048:-lag]
        self.assertEqual(len(got), 16000)
        err = np.abs(got[512:-512] - direct[512:-512]).max() / np.abs(direct).max()
        self.assertLess(err, 0.02)
        self.assertIsNone(ring.get("C9", lambda n: None, 6, 3.5))



class BeamDecisionTest(unittest.TestCase):
    def row(self, present=True, el=0.0, status="READY"):
        return dict(beam_status=status, beam_present=present, beam_elevation_deg=el if present else None)

    def test_decision_is_hybrid_by_default(self):
        d = beamfan.BeamDecision()
        self.assertEqual(d.update(self.row(el=20.0), 1.0, False), (False, "beam track only, no alarm"))
        self.assertEqual(d.update(self.row(el=0.0), 1.5, True), (True, "Hybrid + beam track"))

    def test_elevated_track_alarm_when_enabled(self):
        d = beamfan.BeamDecision(min_elevation=10.0)
        self.assertEqual(d.update(self.row(el=20.0), 1.0, False), (True, "elevated track"))
        self.assertEqual(d.update(self.row(el=0.0), 1.5, False), (False, "beam track only, no alarm"))

    def test_min_elevation_from_environment(self):
        import os
        old = os.environ.get("SKYEAR_BEAM_MIN_ELEVATION")
        try:
            os.environ["SKYEAR_BEAM_MIN_ELEVATION"] = "15"
            self.assertEqual(beamfan.BeamDecision.from_env().min_elevation, 15.0)
            os.environ["SKYEAR_BEAM_MIN_ELEVATION"] = "off"
            self.assertIsNone(beamfan.BeamDecision.from_env().min_elevation)
        finally:
            if old is None:
                os.environ.pop("SKYEAR_BEAM_MIN_ELEVATION", None)
            else:
                os.environ["SKYEAR_BEAM_MIN_ELEVATION"] = old

    def test_not_ready_defers(self):
        d = beamfan.BeamDecision()
        self.assertEqual(d.update(self.row(status="LEARNING"), 1.0, True), (None, None))
        self.assertEqual(d.update(self.row(present=False), 2.0, True), (True, "Hybrid"))
        self.assertEqual(d.update(self.row(present=False), 3.0, False), (False, None))

    def test_never_removes_a_hybrid_detection(self):
        d = beamfan.BeamDecision()
        self.assertEqual(d.update(self.row(present=True, el=0.0), 1.0, True), (True, "Hybrid + beam track"))
        self.assertEqual(d.update(self.row(present=False), 1.5, True), (True, "Hybrid"))

    def test_any_elevated_track_counts(self):
        d = beamfan.BeamDecision(min_elevation=10.0)
        row = self.row(el=0.0)
        row["beam_tracks"] = [dict(elevation_deg=0.0), dict(elevation_deg=20.0)]
        self.assertEqual(d.update(row, 1.0, False), (True, "elevated track"))

    def test_steered_alarms_only_when_ready(self):
        d = beamfan.BeamDecision()
        self.assertEqual(d.update(self.row(status="LEARNING"), 1.0, False, steered_present=True), (None, None))

    def test_steered_360_hybrid_raises_alarm(self):
        d = beamfan.BeamDecision()
        self.assertEqual(d.update(self.row(present=False), 1.0, False, steered_present=True), (True, "Steered 360° Hybrid"))
        self.assertEqual(d.update(self.row(present=True), 1.5, False, steered_present=True), (True, "Steered 360° Hybrid + beam track"))


if __name__ == "__main__":
    unittest.main()
