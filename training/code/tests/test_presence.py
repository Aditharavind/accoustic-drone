"""Tests for the supervisor detector. Run from the SkyEar project root."""
from pathlib import Path
import json
import sys
import unittest

import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from skyear.hybrid import Hybrid, combine, smooth
from skyear.presence import WIN, HOP, decisions, extract, health
from train_presence import OUT, protocol, threshold_from
from check_v4_presence import compare
from skyear.data import make_split
import baseline_scores


class PresenceTests(unittest.TestCase):
    def test_gap_vote_reset(self):
        x = smooth(np.array([2, 2, 2, np.nan, 2, 2, 2]))
        self.assertEqual(decisions(x, 1).tolist(), [False, False, True, False, False, False, True])
        self.assertFalse(np.isfinite(x[3]))
        self.assertEqual(smooth([1, 2, np.nan, -3])[-1], -3)
        with self.assertRaises(ValueError):
            threshold_from([np.full(10, np.nan)])

    def test_bad_sensor_excluded(self):
        valid = np.array([[1,0,1], [0,0,0]], bool)
        x = combine(np.array([[1, 1e6, 3],[1,2,3]]), np.array([.5, .5]), valid)
        self.assertEqual(x[0], 1)
        self.assertTrue(np.isnan(x[1]))

    def test_packet_and_clip(self):
        a = np.random.default_rng(19).normal(size=(WIN,9)).astype('f')*80
        self.assertTrue(health(a)[0][0])
        a[:WIN//4] = 0
        self.assertFalse(health(a)[0][0])
        a[:] = 32767
        self.assertFalse(health(a)[0][0])

    def test_causal_features(self):
        a = np.random.default_rng(7).normal(size=(WIN+2*HOP,9)).astype('f')*50
        longer = extract(a)[0]
        self.assertEqual(longer.shape, (3,64))
        for i in range(3):
            np.testing.assert_allclose(longer[i], extract(a[i*HOP:i*HOP+WIN])[0][0], atol=1e-4)

    def test_disjoint(self):
        idx = json.loads(Path('features/cache/index.json').read_text())
        for fold in ('p2c','c2p','day7'):
            groups = protocol(idx, fold, True)
            flat = sum(groups.values(), [])
            self.assertEqual(len(flat), len(set(flat)))
            self.assertTrue(all('20261114_line' not in k for k in flat))
            self.assertTrue(set(np.load(OUT/'paired.npz')['background']) <= set(groups['train']))
            if fold == 'day7':
                self.assertTrue(all('20261207_line' not in s for s in groups['train']+groups['calibration']))

    def test_v4_comparison_with_v3_fixture(self):
        idx = json.loads(Path('features/cache/index.json').read_text())
        entries = {e['id']:e for e in idx}
        split = make_split(idx, 'chinese_to_phantom', True)
        info = {key+'_sessions':[e['id'] for e in split[key]] for key in ('train','val','test')}
        info['fold'] = 'chinese_to_phantom'
        with np.load(OUT/'c2p_v3.npz') as scores:
            r = compare(info, scores, entries)
            self.assertEqual(r['outdoor']['smoothed']['sessions_detected'], 6)
            self.assertTrue(set(r['site']['calibration']).isdisjoint(r['site']['raw']['sessions']))
            with self.assertRaises(ValueError):
                compare(dict(info, train_sessions=info['test_sessions']), scores, entries)

    def test_inference_and_scores(self):
        config = json.loads((OUT/'hybrid_day7.json').read_text())
        with self.assertRaises(ValueError):
            Hybrid(dict(config, forest_sha256='wrong'))
        detector = Hybrid(config)
        self.assertFalse(list(detector.replay([None]*3))[0]['alarm'])
        quiet = np.zeros((WIN+2*HOP, 9))
        rows = list(detector.replay([quiet]*3))
        self.assertTrue(all(x['state']=='BLIND' and not x['alarm'] for x in rows))
        sid = '20261207_line__drone__0002_drone_180357'
        arr = np.load(Path('features/cache')/sid/'A8.npy')
        rows = list(detector.replay([arr[:WIN],None,None]))
        self.assertEqual(rows[0]['state'],'DEGRADED')
        json.dumps(rows, allow_nan=False)
        self.assertEqual(rows[0]['t_s'],2.)
        baseline_scores.init(Path(config['cnn']).parent)
        _, _, pred = baseline_scores.score((sid,'A8'))
        np.testing.assert_allclose(pred, np.load(OUT/'c2p_v3.npz')[sid][:,0], atol=1e-4)


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
