"""Physical signals with known fundamentals independent of the scene generators."""
from concurrent.futures import Future
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import time
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'app'))
import bpf
from lr_net import LRNet
from rotor_vote import (
    N_BPF, N_JOINT, N_LR, N_Z, RotorModel, RotorMonitor, Rule, build_sequence_features,
)

T = np.arange(32000) / 16000


def comb(hz, rate=0, orders=(1, 2, 3, 4, 5, 6)):
    phase = 2 * np.pi * (hz * T + 0.5 * rate * T ** 2)
    return sum(np.sin(p * phase) / np.sqrt(p) for p in orders)


def inputs(wave, noise=0.3, coh_gain=1.0):
    rng = np.random.default_rng(194)
    plates = []
    for _ in range(3):
        mics = wave[:, None] + rng.normal(0, noise, (len(wave), 8))
        # ch0 simulates coherent 128-mic mean (lower uncorrelated noise)
        ch0 = wave * coh_gain + rng.normal(0, noise / 4.0, len(wave))
        plates.append(np.column_stack([ch0, mics]).astype('f'))
    return plates


def tracks(y):
    return bpf.extract_window(inputs(y))[1]


class TestBPF(unittest.TestCase):
    def test_no_track(self):
        for wave in (T * 0, comb(150, orders=(1,)), comb(230, orders=(1, 2))):
            self.assertFalse(tracks(wave))
        a = inputs(T * 0)
        a[0] = inputs(comb(180))[0]
        self.assertFalse(bpf.extract_window(a)[1])

    def test_constant_modulated_and_fpv(self):
        for frequency, rate in ((145, 0), (135, 16), (247, -11), (389, 40), (850, 12)):
            found = tracks(comb(frequency, rate))
            self.assertEqual(len(found), 1, f'Failed on {frequency} Hz')
            self.assertAlmostEqual(found[0]['hz'], frequency + 1.75 * rate, delta=6)
            self.assertGreaterEqual(found[0]['orders'], 4)
            self.assertEqual(len(found[0]['signature']), 8)
            self.assertEqual(len(found[0]['path_hz']), 15)

    def test_missing_fundamental(self):
        found = tracks(comb(192, -12, orders=(2, 3, 4, 5, 6, 7)))
        self.assertAlmostEqual(found[0]['hz'], 171, delta=4)

    def test_motor_plus_quieter_sweep(self):
        found = tracks(comb(150) + 0.16 * comb(230, 16))
        self.assertEqual(len(found), 2)
        self.assertAlmostEqual(found[0]['hz'], 150, delta=3)
        self.assertAlmostEqual(found[1]['hz'], 258, delta=5)

    def test_stationary_generator_detection_and_peeling(self):
        # 20.833 Hz (1250/2500 RPM) diesel generator + fainter maneuvering 195 Hz drone
        gen = 2.0 * comb(20.833, 0, orders=tuple(range(1, 20)))
        sweep = 0.25 * comb(195, 14, orders=(1, 2, 3, 4, 5, 6))
        hover = 0.25 * comb(195, 0.5, orders=(1, 2, 3, 4, 5, 6))
        f_gen, _, _ = bpf.extract_window(inputs(gen))
        f_sw, t_sw, _ = bpf.extract_window(inputs(gen + sweep))
        f_hv, _, _ = bpf.extract_window(inputs(gen + hover))
        self.assertEqual(f_gen.shape, (N_BPF,))
        self.assertTrue(np.isfinite(f_gen).all())
        self.assertGreater(f_gen[58], 2.0)  # eng_score
        self.assertAlmostEqual(f_gen[57], 20.875, delta=0.5)  # eng_f0
        # Generator-peeled 4 Hz tracker must recover the maneuvering ~220 Hz drone
        self.assertTrue(any(abs(t['hz'] - 220.0) <= 6.0 and t['span_hz'] >= 15.0 for t in t_sw), t_sw)
        # Generator-peeled 0.5 Hz high-res comb (index 75) must rise sharply on hovering drone
        self.assertGreater(f_hv[75], f_gen[75] + 1.0)
        # Also test unseen 50 Hz stationary generator + maneuvering 235 Hz drone
        gen50 = 2.0 * comb(50.0, 0, orders=tuple(range(1, 14)))
        f50, _, _ = bpf.extract_window(inputs(gen50))
        _, t50, _ = bpf.extract_window(inputs(gen50 + 0.25 * comb(235, -12)))
        self.assertGreater(f50[58], 2.0)
        self.assertAlmostEqual(f50[57], 50.0, delta=0.5)
        self.assertTrue(any(abs(t['hz'] - 214.0) <= 6.0 and t['span_hz'] >= 12.0 for t in t50), t50)

    def test_bad_audio(self):
        a = inputs(T * 0)
        a[1][80, 1] = np.nan
        with self.assertRaises(ValueError):
            bpf.extract_window(a)
        with self.assertRaises(ValueError):
            bpf.extract_window(a[:1])

    def test_extract_window_sequence_and_lr_shapes(self):
        a = inputs(np.tile(comb(250, 8), 2))
        seq_f, seq_hr, seq_br = bpf.extract_sequence(a)
        self.assertEqual(seq_f.shape, (5, N_BPF))
        self.assertEqual(seq_hr.shape, (5, 10, 1536))
        self.assertEqual(seq_br.shape, (5, 6, 768))
        for i in range(5):
            win_f, _, (win_hr, win_br) = bpf.extract_window([v[i * 8000:i * 8000 + 32000] for v in a])
            t_hr, t_br = bpf.extract_tensors([v[i * 8000:i * 8000 + 32000] for v in a])
            np.testing.assert_allclose(seq_f[i], win_f, atol=1e-5)
            np.testing.assert_allclose(seq_hr[i], win_hr, atol=1e-5)
            np.testing.assert_allclose(seq_br[i], win_br, atol=1e-5)
            np.testing.assert_allclose(t_hr, win_hr, atol=1e-6)
            np.testing.assert_allclose(t_br, win_br, atol=1e-6)
        # Smoke test LRNet v4 forward pass (4 outputs: drone, gen, nuis, far500)
        net = LRNet().eval()
        with torch.inference_mode():
            out = net(torch.from_numpy(seq_hr), torch.from_numpy(seq_br))
        self.assertEqual(tuple(out.shape), (5, N_LR))
        self.assertTrue(torch.isfinite(out).all())

    def test_drone_permutation_bank(self):
        import drone_bank as db
        self.assertGreaterEqual(db.TOTAL_PERMUTATIONS, 8000)
        f_noise, _, _, m_noise = bpf.extract_window_with_match(inputs(T * 0))
        f_heavy, _, _, m_heavy = bpf.extract_window_with_match(inputs(0.5 * comb(68.0)))
        f_quad, _, _, m_quad = bpf.extract_window_with_match(inputs(0.5 * comb(165.0)))
        f_fpv, _, _, m_fpv = bpf.extract_window_with_match(inputs(0.5 * comb(640.0, orders=(1, 2, 3, 4))))
        self.assertEqual(f_quad.shape, (N_BPF,))
        self.assertEqual(m_heavy['best_class'], 'heavy')
        self.assertAlmostEqual(m_heavy['best_hz'], 68.0, delta=2.0)
        self.assertEqual(m_quad['best_class'], 'quad')
        self.assertAlmostEqual(m_quad['best_hz'], 165.0, delta=2.0)
        self.assertEqual(m_fpv['best_class'], 'fpv')
        self.assertAlmostEqual(m_fpv['best_hz'], 640.0, delta=5.0)
        self.assertGreater(m_quad['bank_score'], m_noise['bank_score'] + 0.4)
        np.testing.assert_allclose(f_quad[102:], bpf.extract_bank_only(inputs(0.5 * comb(165.0))), atol=1e-6)

    def test_steered_beamformer_noise_and_offaxis(self):
        from beam384 import SteeredBeamformer
        from sound_direction import array_geometry, BOARDS
        rng = np.random.default_rng(31)
        bf = SteeredBeamformer(32.0)
        # Pure uncorrelated noise must stay on broadside beam 0 (zero false-alarm inflation)
        noise128 = [rng.standard_normal((32000, 128)).astype(np.float32) for _ in range(3)]
        noise9 = [np.column_stack([x.mean(axis=1), x[:, [0, 18, 36, 54, 73, 91, 109, 127]]]).astype(np.float32) for x in noise128]
        _, beams_n, gains_n = bf.enhance_plates(noise9, noise128)
        self.assertEqual(beams_n, [0, 0, 0])
        self.assertEqual(gains_n, [0.0, 0.0, 0.0])
        # Weak -20 dB off-axis 500 m drone at az=55, el=10 must lock onto an off-axis beam and gain SNR
        positions, speed = array_geometry(32.0)
        a, e = np.deg2rad([55.0, 10.0])
        wave = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
        tt = np.arange(32000 + 128, dtype=np.float32) / 16000.0
        sig = sum(np.sin(2 * np.pi * k * 185.0 * tt) / np.sqrt(k) for k in range(1, 7)).astype(np.float32)
        sig = sig / np.std(sig) * 0.10
        full_off, p9_off = [], []
        for name in BOARDS:
            samples = (positions[name] @ wave) * (16000.0 / speed)
            whole = np.floor(samples).astype(np.int32)
            frac = (samples - whole).astype(np.float32)
            ix0 = whole + 64 + np.arange(32000)[:, None]
            x = sig[ix0] * (1.0 - frac) + sig[ix0 + 1] * frac + rng.standard_normal((32000, 128)).astype(np.float32)
            full_off.append(x)
            p9_off.append(np.column_stack([x.mean(axis=1), x[:, [0, 18, 36, 54, 73, 91, 109, 127]]]).astype(np.float32))
        enh, beams, gains = bf.enhance_plates(p9_off, full_off)
        self.assertTrue(any(b != 0 and g >= 3.0 for b, g in zip(beams, gains)), (beams, gains))
        f_raw, _, _ = bpf.extract_window(p9_off)
        f_enh, _, _ = bpf.extract_window(enh)
        self.assertGreater(f_enh[67], f_raw[67])


class RuleTests(unittest.TestCase):
    def setUp(self):
        self.cfg = dict(
            version=2,
            inputs=N_JOINT,
            bias=0.0,
            trees=[[[-1, 0.0, -1, -1, 0.0]]],
            alpha=0.0,
            fast_threshold=2.0,
            slow_threshold=1.0,
            slow_floor=0.5,
            slow_k=4,
            preserve_floor=None,
        )
        self.r = Rule(self.cfg)

    def test_dropouts_traffic_and_fast_votes(self):
        step = lambda t, s, ok=True: self.r.step_score(t, False, s, ok)[0]
        self.assertFalse(step(2.0, 2.5))
        self.assertTrue(step(2.5, 2.5))
        # Traffic veto resets history
        self.assertFalse(step(3.0, 2.5, False))
        self.assertFalse(step(3.5, 2.5))
        # Gap resets history
        self.assertFalse(step(5.0, 2.5))
        self.assertTrue(step(5.5, 2.5))

    def test_slow_and_deep_long_range_integrator(self):
        # Sustained modest scores (+1.2) below fast_threshold (2.0) confirm at hop 4
        step = lambda t, s, ok=True: self.r.step_score(t, False, s, ok)[0]
        self.assertFalse(step(2.0, 1.2))
        self.assertFalse(step(2.5, 1.2))
        self.assertFalse(step(3.0, 1.2))
        self.assertTrue(step(3.5, 1.2))
        # One drop below slow_floor breaks sustained confirmation
        self.assertFalse(step(4.0, 0.2))
        self.assertFalse(step(4.5, 1.3))
        # Deep 500 m integrator (deep_k=7) confirms steady faint +0.75 below slow_threshold (1.0)
        r_deep = Rule(dict(self.cfg, deep_k=7, deep_threshold=0.7, deep_floor=0.4))
        for k in range(6):
            self.assertFalse(r_deep.step_score(2.0 + 0.5 * k, False, 0.75, True)[0])
        self.assertTrue(r_deep.step_score(5.0, False, 0.75, True)[0])

    def test_generator_suppression_overrides_hybrid(self):
        # When Hybrid falsely triggers on a generator, strong negative joint score suppresses it
        res, add, sup = self.r.step_score(2.0, True, -1.5, True)
        self.assertEqual((res, add, sup), (False, False, True))

    def test_joint_sequence_parity(self):
        cfg = dict(
            self.cfg,
            trees=[[[119, 0.0, 1, 2, 0.0], [-1, 0.0, -1, -1, -1.0], [-1, 0.0, -1, -1, 2.5]]],
            alpha=0.2,
            lin_idx=[5, 119, 121],
            lin_mean=[0.0, 0.0, 0.0],
            lin_scale=[1.0, 1.0, 1.0],
            lin_weights=[0.5, 1.0, 0.5],
            lin_bias=0.1,
        )
        model = RotorModel(cfg)
        rng = np.random.default_rng(7)
        t_seq = np.array([2.0, 2.5, 3.0, 3.5, 5.0, 5.5])
        ok_seq = np.array([True, True, False, True, True, True])
        z17 = rng.normal(0, 1, (6, N_Z)).astype('f')
        bpf_f = rng.normal(0, 1, (6, N_BPF)).astype('f')
        lr = rng.normal(0, 1, (6, N_LR)).astype('f')
        lin = rng.normal(0, 1, 6).astype('f')
        batch_j = build_sequence_features(t_seq, ok_seq, z17, bpf_f, lr, lin)
        rule = Rule(cfg)
        for i in range(6):
            sc, _, _, _ = rule.step_joint(float(t_seq[i]), False, z17[i], bpf_f[i], lr[i], float(lin[i]), model, bool(ok_seq[i]))
            if ok_seq[i]:
                self.assertAlmostEqual(sc, model.score(batch_j[i]), places=6)
            else:
                self.assertIsNone(sc)

    def test_fallback_and_no_stale_completion(self):
        with TemporaryDirectory() as d, self.assertLogs(level='WARNING'):
            ch = RotorMonitor(d, active=True)

        def base():
            return dict(
                state='OK', drone_present=True, hybrid_present=True, baseline_present=True,
                original_fusion_score=0.0, fusion_inputs=[0.0] * N_Z, alarm_onset=True,
            )

        row = base()
        ch.finish(row, 2.0)
        self.assertEqual(row['bpf_status'], 'ERROR')
        self.assertTrue(row['drone_present'])

        ch.rule = self.r
        ch.model = RotorModel(self.cfg)
        ch.status = 'BUSY'
        ch.pending = Future()
        ch.ticket = 2.5
        ch.finish(row, 2.5, deadline=time.monotonic() - 1)
        self.assertEqual(row['bpf_status'], 'TIMEOUT')
        self.assertTrue(row['drone_present'])
        self.assertFalse(row['alarm_onset'])
        # Late completion from hop 2.5 must never leak into hop 3.0
        ch.pending.set_result((np.zeros(N_BPF, dtype='f'), [{'hz': 110}], (-4.0, 2.0, 1.0, -3.0), [0, 0, 0], [0.0, 0.0, 0.0], {'best_class': 'quad'}, 12.0))
        ch.start([None] * 3, 3.0)
        row = base()
        ch.finish(row, 3.0)
        self.assertFalse(row['bpf_tracks'])
        self.assertIsNone(row['bpf_present'])
        self.assertTrue(row['drone_present'])

    def test_noisy_or_and_bundled_weights_checksum(self):
        cfg = dict(
            self.cfg,
            combine='noisy_or',
            offset_a=1.0,
            offset_b=2.0,
            trees=[[[-1, 0.0, -1, -1, 1.5]]],
            lin_idx=[0],
            lin_mean=[0.0],
            lin_scale=[1.0],
            lin_weights=[1.0],
            lin_bias=0.0,
        )
        m = RotorModel(cfg)
        x = np.zeros(N_JOINT, dtype='f')
        x[0] = 2.5  # sa = 2.5 - 1.0 = 1.5, sb = 1.5 - 2.0 = -0.5 -> max = 1.5
        self.assertAlmostEqual(m.score(x), 1.5, places=6)
        x[0] = -2.0  # sa = -3.0, sb = -0.5 -> max = -0.5
        self.assertAlmostEqual(m.score(x), -0.5, places=6)
        # Verify real bundled app/bpf.json + app/lr_net.pt load and pass SHA-256 checks
        app_dir = Path(__file__).resolve().parents[1] / 'app'
        mon = RotorMonitor(app_dir, active=True, enabled=True)
        self.assertEqual(mon.status, 'UNAVAILABLE')
        self.assertIsNotNone(mon.model)
        self.assertIsNotNone(mon.lr_model)
        self.assertIsNotNone(mon.rule)

    def test_nf_tracker_svd_and_kalman(self):
        from nf_tracker import NFTracker
        from sound_direction import array_geometry
        import array_layout
        layout = array_layout.factory()
        positions, speed = array_geometry(32.0, layout)
        rng = np.random.default_rng(123)
        with TemporaryDirectory() as td:
            prof = Path(td) / 'nf_site_profile.npz'
            trk = NFTracker(32.0, layout, profile_path=prof)
            # 1. Learn 7.5 s of stationary noise (10 SVD hops + 5 baseline hops) -> save profile
            trk.start_learning(duration_s=7.5, save=True)
            t_grid = np.arange(4000, dtype=np.float32) / 16000.0
            for i in range(15):
                blocks = {k: (rng.standard_normal((4000, 128), dtype=np.float32) * 50.0) for k in ('A8', 'B2', 'C9')}
                res = trk.process(blocks, 0.5 * (i + 1))
                if i < 10:
                    self.assertEqual(res['nf_status'], 'LEARNING')
            self.assertTrue(prof.is_file())
            self.assertTrue(trk.site_loaded)
            # 2. Reload saved profile on a fresh NFTracker instance
            trk2 = NFTracker(32.0, layout, profile_path=prof)
            self.assertTrue(trk2.site_loaded)
            self.assertEqual(trk2.nlearn_b, trk.nlearn_b)
            # 3. Feed a synthetic plane wave harmonic drone at az=60 deg, el=+20 deg
            az, el = np.deg2rad(60.0), np.deg2rad(20.0)
            u = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], dtype=np.float32)
            tracked_any = False
            for i in range(18):
                blocks = {}
                for k in ('A8', 'B2', 'C9'):
                    tau = (positions[k] @ u) / float(speed)
                    sig = rng.standard_normal((4000, 128), dtype=np.float32) * 15.0
                    for h in range(1, 7):
                        sig += (200.0 / h) * np.sin(2.0 * np.pi * (160.0 * h) * (t_grid[:, None] + tau[None, :]))
                    blocks[k] = sig
                res = trk2.process(blocks, 6.0 + 0.5 * i)
                if res['nf_tracked']:
                    tracked_any = True
                    self.assertLess(abs(((res['nf_azimuth_deg'] - 60.0 + 180.0) % 360.0) - 180.0), 12.0)
                    self.assertLess(abs(res['nf_elevation_deg'] - 20.0), 12.0)
            self.assertTrue(tracked_any)


if __name__ == '__main__':
    unittest.main()
