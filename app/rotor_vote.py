"""Portable v9.0 universal 500 m BPF + LRNet v4 verifier and triple-timescale causal voter.

All temporal state is strictly causal, bounded (<= 9 hops / 4.5 s), and resets on
gaps, missing audio, timeouts, or traffic vetoes. A late or failed worker result
never corrupts the primary detector and falls back cleanly to SkyEar 8 Hybrid.
"""
from collections import deque
from pathlib import Path
import hashlib
import json
import math
import numpy as np

N_Z = 17
N_BPF = 120   # 57 fast-track + 45 high-res/peeled + 18 parametric 8,640-permutation drone bank
N_LR = 4      # [lr_drone, lr_gen, lr_nuis, lr_far]
N_ROLL = 12   # 4.5 s bounded causal rolling statistics (9 hops)
N_JOINT = N_Z + N_BPF + N_LR + N_ROLL  # 153

# Feature indices used for causal rolling context
IDX_WHINE = 5       # whine_logit inside z17 (fusion_inputs)
IDX_COH_LOW = 101   # 128-mic spatial coherence excess (60-1000 Hz) inside bpf102


def push_and_build(buf, z17, bpf102, lr4, linear_score):
    """Append causal summary tuple to bounded deque(maxlen=9) and build 135-dim joint vector."""
    z = np.asarray(z17, dtype=np.float32)
    b = np.asarray(bpf102, dtype=np.float32)
    lr = np.asarray(lr4, dtype=np.float32)
    if z.shape != (N_Z,) or b.shape != (N_BPF,) or lr.shape != (N_LR,):
        raise ValueError(f'Unexpected joint feature shapes: {z.shape}, {b.shape}, {lr.shape}')
    entry = (
        float(lr[0]),           # 0: lr_drone
        float(lr[1]),           # 1: lr_gen
        float(lr[2]),           # 2: lr_nuis
        float(lr[3]),           # 3: lr_far (500 m specialist)
        float(z[IDX_WHINE]),    # 4: whine
        float(linear_score),    # 5: original hybrid linear
        float(b[IDX_COH_LOW]),  # 6: 128-mic spatial coherence excess
    )
    buf.append(entry)
    all_rows = list(buf)
    last3 = all_rows[-3:]
    last5 = all_rows[-5:]
    n3 = float(len(last3))
    n5 = float(len(last5))
    n9 = float(len(all_rows))
    roll = np.array([
        sum(r[0] for r in last3) / n3,     # 0: lr_drone_mean3 (1.5 s)
        sum(r[0] for r in last5) / n5,     # 1: lr_drone_mean5 (2.5 s)
        sum(r[0] for r in all_rows) / n9,  # 2: lr_drone_mean9 (4.5 s long-range)
        min(r[0] for r in last5),          # 3: lr_drone_min5  (2.5 s floor)
        sum(r[3] for r in last3) / n3,     # 4: lr_far_mean3   (1.5 s 500 m specialist)
        sum(r[3] for r in all_rows) / n9,  # 5: lr_far_mean9   (4.5 s 500 m specialist)
        min(r[3] for r in last5),          # 6: lr_far_min5    (2.5 s 500 m floor)
        sum(r[1] for r in last3) / n3,     # 7: lr_gen_mean3
        sum(r[2] for r in last3) / n3,     # 8: lr_nuis_mean3
        sum(r[4] for r in last3) / n3,     # 9: whine_mean3
        sum(r[5] for r in last3) / n3,     # 10: linear_mean3
        sum(r[6] for r in last3) / n3,     # 11: coh_mean3
    ], dtype=np.float32)
    out = np.concatenate([z, b, lr, roll]).astype(np.float32, copy=False)
    if not np.isfinite(out).all():
        raise ValueError('Non-finite joint features')
    return out


def build_sequence_features(t_seq, ok_seq, z17_seq, bpf_seq, lr_seq, lin_seq):
    """Exact causal sequence feature builder matching live RotorMonitor step-for-step."""
    n = len(t_seq)
    out = np.zeros((n, N_JOINT), dtype=np.float32)
    buf = deque(maxlen=9)
    last_t = None
    for i in range(n):
        t = float(t_seq[i])
        ok = bool(ok_seq[i])
        if last_t is None or abs(t - last_t - 0.5) > 0.01 or not ok:
            buf.clear()
            last_t = None
        if not ok:
            continue
        last_t = t
        out[i] = push_and_build(buf, z17_seq[i], bpf_seq[i], lr_seq[i], float(lin_seq[i]))
    return out


class RotorModel:
    """Portable two-expert verifier: regularized GBDT (Expert B) + monotonic steady linear scorer (Expert A)."""
    def __init__(self, cfg):
        if (cfg.get('version') not in (2, 3) or not cfg.get('trees') or cfg.get('inputs') != N_JOINT
                or not all(math.isfinite(cfg[k]) for k in ('bias', 'fast_threshold', 'slow_threshold', 'slow_floor'))):
            raise ValueError('Invalid BPF configuration')
        self.cfg = cfg
        self.combine = str(cfg.get('combine', 'blend'))
        if self.combine not in ('blend', 'noisy_or'):
            raise ValueError(f'Unknown BPF combine mode: {self.combine}')
        self.alpha = float(cfg.get('alpha', 0.0))
        self.offset_a = float(cfg.get('offset_a', 0.0))
        self.offset_b = float(cfg.get('offset_b', 0.0))
        self.use_lin = (self.combine == 'noisy_or') or (self.alpha != 0.0)
        if self.use_lin:
            self.lin_idx = [int(i) for i in cfg['lin_idx']]
            self.lin_mean = [float(v) for v in cfg['lin_mean']]
            self.lin_scale = [float(v) for v in cfg['lin_scale']]
            self.lin_weights = [float(v) for v in cfg['lin_weights']]
            self.lin_bias = float(cfg['lin_bias'])
            if not (len(self.lin_idx) == len(self.lin_mean) == len(self.lin_scale) == len(self.lin_weights)):
                raise ValueError('Invalid linear expert parameters')

    def score(self, x):
        sample = np.asarray(x, dtype=np.float32).tolist()
        if len(sample) != self.cfg['inputs'] or not all(map(math.isfinite, sample)):
            raise ValueError('Invalid BPF joint inputs')
        tree_score = float(self.cfg['bias'])
        for nodes in self.cfg['trees']:
            i = 0
            for _ in range(8):
                feature, cut, left, right, value = nodes[i]
                if left < 0:
                    tree_score += value
                    break
                i = left if sample[feature] <= cut else right
            else:
                raise ValueError('Invalid BPF tree depth')
        score = tree_score
        if self.use_lin:
            lin = self.lin_bias
            for idx, m, sc, w in zip(self.lin_idx, self.lin_mean, self.lin_scale, self.lin_weights):
                z = (sample[idx] - m) / sc
                if z > 4.0:
                    z = 4.0
                elif z < -4.0:
                    z = -4.0
                lin += z * w
            if self.combine == 'noisy_or':
                sa = lin - self.offset_a
                sb = tree_score - self.offset_b
                score = sa if sa >= sb else sb
            else:
                score = (1.0 - self.alpha) * tree_score + self.alpha * lin
        if not math.isfinite(score):
            raise ValueError('Non-finite BPF evidence')
        return float(score)


class Rule:
    """Triple-timescale causal confirmation rule: fast 2-of-3 + sustained slow_k + deep 500 m deep_k."""
    def __init__(self, settings):
        self.settings = settings
        self.slow_k = int(settings.get('slow_k', 4))
        self.deep_k = int(settings.get('deep_k', 8))
        self.deep_threshold = float(settings.get('deep_threshold', 99.0))
        self.deep_floor = float(settings.get('deep_floor', 99.0))
        self.preserve_floor = settings.get('preserve_floor', None)
        self.feat_buf = deque(maxlen=9)
        self.scores = deque(maxlen=max(9, self.slow_k, self.deep_k))
        self.fast_votes = deque(maxlen=3)
        self.last = None

    def reset(self):
        self.last = None
        self.feat_buf.clear()
        self.scores.clear()
        self.fast_votes.clear()

    def step_score(self, t, hybrid, score, allowed):
        if self.last is None or abs(t - self.last - 0.5) > 0.01 or not allowed:
            self.reset()
        if not allowed:
            return bool(hybrid), False, False
        self.last = t
        s = float(score)
        self.scores.append(s)
        fast_now = s > float(self.settings['fast_threshold'])
        self.fast_votes.append(fast_now)
        fast_hit = bool(fast_now and sum(self.fast_votes) >= 2)

        slow_hit = False
        if len(self.scores) >= self.slow_k:
            tail = list(self.scores)[-self.slow_k:]
            slow_thr = float(self.settings['slow_threshold'])
            slow_hit = bool(
                s > slow_thr
                and min(tail) > float(self.settings['slow_floor'])
                and (sum(tail) / float(self.slow_k)) > slow_thr
            )

        deep_hit = False
        if self.deep_threshold < 50.0 and len(self.scores) >= self.deep_k:
            tail_d = list(self.scores)[-self.deep_k:]
            deep_hit = bool(
                s > self.deep_threshold
                and min(tail_d) > self.deep_floor
                and (sum(tail_d) / float(self.deep_k)) > self.deep_threshold
            )

        if self.preserve_floor is None:
            result = bool(fast_hit or slow_hit or deep_hit)
        else:
            pf = float(self.preserve_floor)
            recent3 = list(self.scores)[-3:]
            quiet = len(recent3) >= 2 and max(recent3) <= pf
            result = bool(fast_hit or slow_hit or deep_hit or (hybrid and not quiet))
        return result, bool(result and not hybrid), bool(hybrid and not result)

    def step_joint(self, t, hybrid, z17, bpf102, lr4, linear_score, model, allowed):
        if self.last is None or abs(t - self.last - 0.5) > 0.01 or not allowed:
            self.reset()
        if not allowed:
            return None, bool(hybrid), False, False
        joint = push_and_build(self.feat_buf, z17, bpf102, lr4, linear_score)
        score = model.score(joint)
        if self.last is None:
            self.last = t - 0.5
        result, added, suppressed = self.step_score(t, hybrid, score, True)
        return score, result, added, suppressed


class RotorMonitor:
    """Allow one outstanding analysis. A late result is never attached to another hop."""
    def __init__(self, root, active=False, enabled=True, beamformer=None):
        from concurrent.futures import ThreadPoolExecutor
        self.active = active
        self.beamformer = beamformer
        self.last_alarm = False
        self.pending = None
        self.ticket = None
        self.rule = None
        self.model = None
        self.lr_model = None
        self.status = 'OFF'
        if not enabled:
            return
        try:
            import bpf
            from lr_net import LRModel
            self.bpf = bpf
            self.pool = ThreadPoolExecutor(1, thread_name_prefix='bpf')
            self.status = 'UNAVAILABLE'
            root = Path(root)
            data = (root / 'bpf.json').read_bytes()
            if hashlib.sha256(data).hexdigest() != MODEL_SHA256:
                raise ValueError('BPF checksum failed')
            cfg = json.loads(data)
            self.lr_model = LRModel(root, expected_sha256=LR_MODEL_SHA256)
            self.model = RotorModel(cfg)
            self.rule = Rule(cfg)
        except Exception as exc:
            import logging
            logging.warning('BPF model unavailable, retaining earlier detector: %s', exc)
            self.status = 'ERROR'

    def set_beamformer(self, beamformer):
        self.beamformer = beamformer

    def _measure(self, plates, full128=None):
        import time
        start = time.monotonic()
        beams, gains = [0, 0, 0], [0.0, 0.0, 0.0]
        use_plates = plates
        if self.beamformer is not None and full128 is not None and all(x is not None for x in full128):
            try:
                use_plates, beams, gains = self.beamformer.enhance_plates(plates, full128)
            except Exception:
                use_plates = plates
        bpf_feats, tracks, (hi_res, broad), bank_match = self.bpf.extract_window_with_match(use_plates)
        lr4 = self.lr_model.score(hi_res, broad)
        elapsed = round(1000.0 * (time.monotonic() - start), 2)
        return bpf_feats, tracks, lr4, beams, gains, bank_match, elapsed

    def start(self, plates, t, full128=None):
        self.ticket = None
        if not self.rule:
            return
        if any(a is None for a in plates):
            self.status = 'UNAVAILABLE'
            return
        if self.pending is not None and not self.pending.done():
            self.status = 'BUSY'
            return
        try:
            self.pending = self.pool.submit(self._measure, plates, full128)
            self.ticket = t
            self.status = 'BUSY'
        except RuntimeError:
            self.status = 'ERROR'

    def finish(self, row, t, deadline=None):
        import time
        row.update(
            bpf_status=self.status,
            bpf_tracks=[],
            bpf_present=None,
            bpf_added=False,
            bpf_suppressed=False,
        )
        if row['state'] != 'OK' and self.rule:
            row['bpf_status'] = 'UNAVAILABLE'
        elif self.ticket == t and self.rule:
            try:
                timeout = max(0.0, deadline - time.monotonic()) if deadline is not None else None
                bpf_feats, tracks, lr4, beams, gains, bank_match, elapsed = self.pending.result(timeout=timeout)
                row.update(
                    bpf_status='READY',
                    bpf_tracks=tracks,
                    bpf_ms=elapsed,
                    lr_drone_score=round(float(lr4[0]), 5),
                    lr_gen_score=round(float(lr4[1]), 5),
                    lr_nuis_score=round(float(lr4[2]), 5),
                    lr_far_score=round(float(lr4[3]), 5),
                    bpf_beams=beams,
                    bpf_beam_gain_db=gains,
                    drone_bank_match=bank_match,
                    bpf_features=np.round(bpf_feats.astype(float), 6).tolist(),
                )
                if ('hybrid_present' in row
                        and row.get('original_fusion_score') is not None
                        and row.get('fusion_inputs') is not None):
                    ok = not (row.get('traffic_veto') or row.get('traffic_suppressed'))
                    score, result, add, remove = self.rule.step_joint(
                        t,
                        row['hybrid_present'],
                        row['fusion_inputs'],
                        bpf_feats,
                        lr4,
                        row['original_fusion_score'],
                        self.model,
                        ok,
                    )
                    if score is not None:
                        row['bpf_score'] = round(score, 5)
                    row.update(bpf_present=result, bpf_added=add, bpf_suppressed=remove)
            except TimeoutError:
                row['bpf_status'] = 'TIMEOUT'
            except Exception:
                row['bpf_status'] = 'ERROR'
                import logging
                logging.exception('BPF inference skipped')
        self.ticket = None
        if row['bpf_present'] is None and self.rule:
            self.rule.reset()
        if self.active:
            if row['bpf_present'] is not None:
                row['drone_present'] = row['bpf_present']
                row['additional_detection'] = bool(row['drone_present'] and not row['baseline_present'])
            row['alarm_onset'] = bool(row['drone_present'] and not self.last_alarm)
            self.last_alarm = bool(row['drone_present'])

    def clear(self):
        if self.rule:
            self.rule.reset()
        self.last_alarm = False
        self.ticket = None


# Generated from the exact weights during packaging.
MODEL_SHA256 = '4d937732d5bcf32755551b6f6fd85f16b51732c8d39281f1d0794836a3b695cf'
LR_MODEL_SHA256 = '43839ec58a5d3e527464dfea4a55d4fa6eef9bcdb6e8c1152d4ca9b17b752f6b'
