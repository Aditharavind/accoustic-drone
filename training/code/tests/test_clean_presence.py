"""Run from the project root with python code/tests/test_clean_presence.py."""
import json
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from detect_clean import summary
from skyear.clean_presence import CleanPresence, DecisionState, correction, evidence, updates
from skyear.presence import WIN, HOP


def simulate(scores):
    raw = np.array(scores)
    valid = np.broadcast_to(np.isfinite(raw[:, None]), (len(raw), 3))
    return list(updates(raw, valid, np.zeros(valid.shape), np.zeros(len(raw)),
                        dict(alpha=1., threshold=0.)))


class CleanTests(unittest.TestCase):
    def test_blind_reset(self):
        rows = simulate([3, 3, 3, np.nan, 3, 3, 3])
        self.assertEqual([r['alarm'] for r in rows], [False,False,True,False,False,False,True])
        self.assertEqual(rows[3]['state'], 'BLIND')
        self.assertTrue(rows[6]['alarm_onset'])
        json.dumps(rows, allow_nan=False)

    def test_weak_start_and_release(self):
        rows = simulate([.1]*5 + [-.1]*5 + [-1]*3)
        self.assertEqual(summary(rows)['alarm_onsets_s'], [4.])
        self.assertTrue(rows[9]['alarm'])
        self.assertFalse(rows[-1]['alarm'])
        self.assertFalse(any(r['alarm'] for r in simulate([.1]*4+[-2]*7)))

    def test_no_complete_audio(self):
        rows = list(updates([], None, None, None, {}))
        self.assertEqual(summary(rows)['result'], 'BLIND')
        self.assertEqual(summary(simulate([np.nan]*10))['result'], 'BLIND')

    def test_invalid_board_ignored(self):
        x = np.random.default_rng(10).normal(0, 25, (WIN,9))
        ok = np.array([[True,False,False]])
        np.testing.assert_equal(correction([x, None, None], ok),
                                correction([x, x*1000, x*np.nan], ok))
        self.assertEqual(correction([None]*3, np.zeros((1,3), bool))[0], 0.)

    def test_causal_statistics(self):
        x = np.random.default_rng(7).normal(0, 25, (WIN+4*HOP,9))
        z = evidence(x)
        for i in range(len(z)):
            np.testing.assert_allclose(evidence(x[i*HOP:i*HOP+WIN])[0], z[i], atol=1e-5)

    def test_stream_equivalent(self):
        cfg = json.loads(Path('runs/clean_presence/config.json').read_text())
        model = CleanPresence(cfg)
        state = DecisionState(cfg)
        arrays = [np.random.default_rng(i).normal(0, 80, (WIN+6*HOP,9)).astype('f') for i in range(3)]
        batch = list(model.replay(arrays))
        for i, expected in enumerate(batch):
            row = model.step(state, expected['t_s'], [x[i*HOP:i*HOP+WIN] for x in arrays])
            self.assertAlmostEqual(row['score'], expected['score'], places=4)
            self.assertEqual(row['alarm'], expected['alarm'])
        self.assertEqual(model.step(state,6.,[None]*3)['state'], 'BLIND')
        self.assertIsNone(state.previous)
        self.assertEqual(len(state.penalties), 0)
        with self.assertRaises(ValueError):
            model.step(state,7.,arrays)


if __name__=='__main__':
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
