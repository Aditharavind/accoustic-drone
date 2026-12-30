"""Train and calibrate SkyEar 8 v8.5 Two-Expert Noisy-OR BPF + LRNet fusion model.

Architecture (decoupled two-expert design eliminating synthetic-vs-field blind spots):
  - Expert A (Monotonic Steady Linear Multi-Sensor Scorer, W >= 0):
      Uses non-redundant steady acoustic + BPF evidence (Ref_a, smoothed, whine_m3,
      t0_sc, t1_sc, v_ch0, v_coh, v_peel, coh_m3) with zero transient change/delta
      shortcuts, zero generator-drowning shortcuts, and zero LRNet dependence.
      Protects continuous 60 s flights over loud nearby generators (R004/R008/R009/R010/R012).
  - Expert B (Regularized Steady Joint GBDT):
      Uses steady z17[0..7] + steady BPF102 (no raw eng_f0) + LRNet drone scores & rolling
      context, with zero synthetic entry-jump change/delta features and zero raw lr_gen veto.
      Drives massive gains on 400 m long-range detection and unseen-generator rejection.
  - Combination: Calibrated Noisy-OR  s(t) = max(s_A(t) - offset_a, s_B(t) - offset_b)
      followed by causal dual-timescale confirmation (fast 2-of-3 + sustained slow_k 400 m
      integrator).

Strict data hygiene:
  - Fit ONLY on hybrid/train (1200) + field400/train (1200).
  - Select hyperparameters & thresholds ONLY on hybrid/val (400), field400/val (320),
    and field400/generator (240).
  - Evaluate ONCE on held-out test splits: hybrid/test (480), field400/range400 (240),
    confirm/generator (120), confirm/range400 (120), stress/unseen_gen (120),
    and 15 archived field recordings, with bit-for-bit RotorModel + Rule parity checks.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'app'))
from rotor_vote import (
    N_BPF, N_JOINT, N_LR, RotorModel, Rule, build_sequence_features,
)
from train_field import CFG, vote
from train_hybrid import D, measure, peak, support

ROOT = D.parent
OUT = ROOT / 'v85'
LR_MODEL_PATH = ROOT / 'lr85' / 'model' / 'lr_net.pt'

# Expert A: Non-redundant, physically monotonic (W >= 0) steady multi-sensor evidence.
# No transient change/delta, no generator-loudness shortcuts, no LRNet.
EXPERT_A_IDX = [
    0,        # Ref_a
    3,        # smoothed reference score
    125,      # whine_mean3 (3-hop causal mean whine logit)
    17 + 0,   # t0_score (primary moving-pitch BPF track)
    17 + 20,  # t1_score (secondary peeled moving-pitch BPF track)
    17 + 67,  # v_ch0 (0.5 Hz 128-mic long-range comb)
    17 + 73,  # v_coh (spatially coherent 128-mic comb)
    17 + 75,  # v_peel (generator-peeled high-res comb)
    127,      # coh_mean3 (3-hop causal mean 128-mic spatial coherence excess)
]
EXPERT_A_NAMES = ['Ref_a', 'smth', 'whn_m3', 't0_sc', 't1_sc', 'v_ch0', 'v_coh', 'v_peel', 'coh_m3']

# Expert B: Zero out features that cause synthetic-to-field domain shortcuts:
#  - z17[8..16]: 3 s change CNNs & 1 s deltas (penalize continuous 60 s flights vs 5-7 s clips)
#  - bpf[57]: raw eng_f0 (prevents memorizing R001's 20.833 Hz RPM)
#  - lr_delta (123): transient 1 s delta
# Keep lr_gen (120) & lr_gen_m3 (124) in Expert B (0.987 AUC on novel synthetic generators!)
# while Expert A protects steady continuous flights over loud nearby generators independently.
EXPERT_B_ZERO = sorted(set(list(range(8, 17)) + [17 + 57, 123]))


def load_records(folder, split, n):
    files = sorted((OUT / 'paired' / folder).glob(split + '_*.npz'))
    if len(files) != n:
        raise ValueError((folder, split, len(files), n))
    result = []
    for path in files:
        with np.load(path, allow_pickle=False) as data:
            z = data['z']
            x = data['x']
            lr = data['lr']
            m = json.loads(str(data['meta']))
        if (z.shape[:2] != x.shape[:2] or z.shape[:2] != lr.shape[:2]
                or x.shape[-1] != N_BPF or lr.shape[-1] != N_LR
                or not (np.isfinite(z).all() and np.isfinite(x).all() and np.isfinite(lr).all())):
            raise ValueError(f'Corrupt/unexpected record: {path}')
        result.append((z, x, lr, m))
    assert len({m['seed'] for _, _, _, m in result}) == n
    return result


def build_group_joints(groups):
    built = []
    for z, x, lr, m in groups:
        ok = (z[..., 1] > 0) & (z[..., 2] == 0)
        lin = np.round(support(CFG, z[..., 4:]), 5)
        hy = (z[..., 3] > 0) | (peak(z, CFG) > CFG['threshold'])
        after = z[..., 0] > m['start']
        after[0] = True
        joints = np.stack([
            build_sequence_features(z[v, :, 0], ok[v], z[v, :, 4:], x[v], lr[v], lin[v])
            for v in range(z.shape[0])
        ])
        built.append((z, x, lr, m, ok, lin, hy, after, joints))
    return built


def fit_expert_b(built_train, *, max_iter=150, max_depth=4, max_leaf_nodes=12,
                 min_samples_leaf=100, l2=14.0, lr_rate=0.06, max_features=0.65,
                 hard_neg_boost=1.6, seed=85):
    xs, ys, ws = [], [], []
    for z, x, lr, m, ok, lin, hy, after, joints in built_train:
        use = (z[0, :, 0] >= m['start'] + 1.5) & (z[:, :, 1] > 0).all(0) & ok.all(0)
        if not use.any():
            continue
        k = int(use.sum())
        j = joints[:, use].reshape(-1, N_JOINT).copy()
        j[:, EXPERT_B_ZERO] = 0.0
        xs.append(j)
        ys.append(np.repeat([0, 1, 1], k))
        w_ctrl = np.full(k, 2.2, dtype=np.float64)
        hard_ctrl = hy[0, use] | (z[0, use, 3] > 0)
        w_ctrl[hard_ctrl] *= hard_neg_boost
        is_far = bool(m.get('fixed_source') and m['path_m'] >= 300)
        w_wk = np.full(k, 0.25 if is_far else 0.75, dtype=np.float64)
        w_st = np.full(k, 1.25 if is_far else 1.0, dtype=np.float64)
        ws.append(np.concatenate([w_ctrl, w_wk, w_st]) * (6.0 / k))

    X = np.concatenate(xs, axis=0)
    y = np.concatenate(ys, axis=0)
    w = np.concatenate(ws, axis=0)
    model = HistGradientBoostingClassifier(
        max_iter=max_iter,
        max_depth=max_depth,
        max_leaf_nodes=max_leaf_nodes,
        min_samples_leaf=min_samples_leaf,
        l2_regularization=l2,
        learning_rate=lr_rate,
        max_features=max_features,
        early_stopping=False,
        random_state=seed,
    )
    model.fit(X, y, sample_weight=w)
    # Verify no tree ever split on any zeroed shortcut feature
    for tree, in model._predictors:
        for s in tree.nodes:
            if not s['is_leaf']:
                assert int(s['feature_idx']) not in EXPERT_B_ZERO
    return model


def fit_expert_a(built_train, reg=0.45):
    """Strictly non-negative (W >= 0) balanced steady linear expert.

    Strong L2 regularization spreads weights evenly across Ref_a, smth, whine_m3,
    t1_sc, v_ch0, v_peel, and coh_m3 so no single sensor (like whine on 50/60 Hz
    stationary motors) can trigger a false alert without multi-sensor corroboration.
    """
    triples, far_flags, hard_flags = [], [], []
    for z, x, lr, m, ok, lin, hy, after, joints in built_train:
        use = (z[0, :, 0] >= m['start'] + 1.5) & ok.all(0)
        if not use.any():
            continue
        sub = joints[:, use][:, :, EXPERT_A_IDX].transpose(1, 0, 2)
        triples.append(sub)
        far_flags.append(np.full(len(sub), bool(m.get('fixed_source') and m['path_m'] >= 300)))
        hard_flags.append(hy[0, use] | (z[0, use, 3] > 0))
    a = np.concatenate(triples, axis=0).astype(np.float64)
    far = np.concatenate(far_flags, axis=0)
    hard = np.concatenate(hard_flags, axis=0)
    mu = a.mean((0, 1))
    sd = np.maximum(a.std((0, 1)), 1e-3)
    X = np.clip((a - mu) / sd, -4.0, 4.0)
    D_a = X.shape[-1]

    target = np.array([0.0, 1.0, 1.0])
    w = np.tile(np.array([2.0, 0.75, 1.0]), (len(a), 1))
    w[hard, 0] *= 1.4
    w[far, 1] = 0.25

    def loss(p):
        W, b = p[:-1], p[-1]
        pred = X @ W + b
        label = (np.logaddexp(0.0, pred) - target * pred) * w
        grad = w * (expit(pred) - target)
        r_wk = pred[:, 0] - pred[:, 1] + 0.65
        r_st = pred[:, 0] - pred[:, 2] + 1.05
        g_wk = 0.55 * expit(r_wk)
        g_st = 0.45 * expit(r_st)
        grad[:, 0] += g_wk + g_st
        grad[:, 1] -= g_wk
        grad[:, 2] -= g_st
        val = (label.sum() + 0.55 * np.logaddexp(0.0, r_wk).sum()
               + 0.45 * np.logaddexp(0.0, r_st).sum()) / len(a) + reg * float(W @ W)
        gW = np.einsum('nt,ntj->j', grad, X) / len(a) + 2.0 * reg * W
        gb = float(grad.sum()) / len(a)
        return val, np.r_[gW, gb]

    bounds = [(0.0, None)] * D_a + [(None, None)]
    res = minimize(loss, np.zeros(D_a + 1), jac=True, method='L-BFGS-B', bounds=bounds)
    assert res.success, res.message
    cfg = dict(
        lin_idx=list(EXPERT_A_IDX),
        lin_mean=mu.tolist(),
        lin_scale=sd.tolist(),
        lin_weights=res.x[:-1].tolist(),
        lin_bias=float(res.x[-1]),
    )
    print('Expert A (non-negative steady linear) weights:', flush=True)
    for nm, wt in zip(EXPERT_A_NAMES, cfg['lin_weights']):
        print(f'  {nm:8s}: {wt:.4f}', flush=True)
    print(f'  bias    : {cfg["lin_bias"]:.4f}', flush=True)
    return cfg


def score_linear(lin_cfg, joints):
    X = joints[..., lin_cfg['lin_idx']]
    z = np.clip((X - np.asarray(lin_cfg['lin_mean'])) / np.asarray(lin_cfg['lin_scale']), -4.0, 4.0)
    return (z @ np.asarray(lin_cfg['lin_weights']) + lin_cfg['lin_bias']).astype(np.float64)


def export_gbdt(model):
    forests = []
    for tree, in model._predictors:
        rows = []
        for s in tree.nodes:
            leaf = bool(s['is_leaf'])
            rows.append([
                int(s['feature_idx']),
                float(s['num_threshold']),
                -1 if leaf else int(s['left']),
                -1 if leaf else int(s['right']),
                float(s['value']),
            ])
        forests.append(rows)
    return dict(
        trees=forests,
        bias=float(model._baseline_prediction[0, 0]),
        version=2,
        inputs=N_JOINT,
    )


def score_built(built, gbdt, lin_cfg):
    all_j = np.concatenate([b[8].reshape(-1, N_JOINT) for b in built], axis=0)
    t_all = gbdt.decision_function(all_j)
    l_all = score_linear(lin_cfg, all_j)
    out = []
    idx = 0
    for z, x, lr, m, ok, lin, hy, after, joints in built:
        n = joints.shape[0] * joints.shape[1]
        sb = t_all[idx:idx + n].reshape(z.shape[:2])
        sa = l_all[idx:idx + n].reshape(z.shape[:2])
        idx += n
        base = z[..., 3] > 0
        out.append((z[..., 0], ok, base, hy, sb, sa, after))
    return out


def eval_noisy_or(scored_groups, offset_a, offset_b, slow_thr, slow_floor, slow_k):
    """Exact vectorized Noisy-OR + dual-timescale causal voting matching Rule.step_score."""
    base_hits, hy_hits, v85_hits = [], [], []
    for t, ok, base, hy, sb, sa, after in scored_groups:
        s = np.maximum(sa - offset_a, sb - offset_b)
        fv = vote(s, ok)
        fast_hit = fv > 0.0

        V, T = s.shape
        slow_hit = np.zeros((V, T), dtype=bool)
        if slow_k <= T and slow_thr < 50.0:
            s_ok = np.where(ok, s, -np.inf)
            win = np.lib.stride_tricks.sliding_window_view(s_ok, slow_k, axis=1)
            cur_w = win[:, :, -1]
            min_w = win.min(axis=2)
            mean_w = win.mean(axis=2)
            slow_hit[:, slow_k - 1:] = (
                (cur_w > slow_thr) & (min_w > slow_floor) & (mean_w > slow_thr)
            )

        y = np.where(ok, fast_hit | slow_hit, hy)
        base_hits.append((base & after).any(1))
        hy_hits.append((hy & after).any(1))
        v85_hits.append((y & after).any(1))

    B = np.stack(base_hits)
    H = np.stack(hy_hits)
    Y = np.stack(v85_hits)
    return dict(
        reference=measure(B),
        hybrid=measure(H),
        v85=measure(Y),
        added_controls=int((~H[:, 0] & Y[:, 0]).sum()),
        removed_controls=int((H[:, 0] & ~Y[:, 0]).sum()),
        lost_hits=((H[:, 1:] & ~H[:, :1]) & ~(Y[:, 1:] & ~Y[:, :1])).sum(0).tolist(),
    )


def select_rule(val_scored, val_names):
    """Calibrate Noisy-OR offsets (offset_a, offset_b) and slow 400 m integrator strictly on validation."""
    # Step 1: Select tight Expert A offsets on validation (strictly <= 2% FP on hybrid/val & field400/val,
    # <= 6% FP on field400/generator) so Expert A adds almost zero FPs on unseen stationary motors
    # while remaining active whenever multi-sensor steady evidence genuinely agrees!
    a_cands = []
    for oa in np.arange(0.60, 1.80, 0.05):
        oa = round(float(oa), 2)
        res_a = [eval_noisy_or(g, oa, 99.0, 99.0, 99.0, 5) for g in val_scored]
        if (res_a[0]['v85']['control'] <= 7
                and res_a[1]['v85']['control'] <= 5
                and res_a[2]['v85']['control'] <= 12):
            obj_a = sum(2.2 * r['v85']['weak'] + 1.5 * r['v85']['equal'] - 7.0 * r['v85']['control'] for r in res_a)
            a_cands.append((obj_a, oa, res_a))
    a_cands.sort(key=lambda x: x[0], reverse=True)
    assert a_cands, 'No tight Expert A offset met validation criteria!'
    # Explore top 4 distinct tight Expert-A offsets
    oa_pool = [c[1] for c in a_cands[:4]]
    print('  Validation-selected tight Expert A offset candidates:', oa_pool, flush=True)
    for _, oa, ra in a_cands[:3]:
        print(f'    Expert A alone @ oa={oa:.2f}: ' + ' | '.join(
            f"{r['v85']['control']}/{r['v85']['weak']}/{r['v85']['equal']}" for r in ra
        ), flush=True)

    # Step 2: Jointly sweep offset_b (Expert B) + oa_pool on validation
    fast_cands = []
    for oa in oa_pool:
        for ob in np.arange(1.3, 2.4, 0.1):
            ob = round(float(ob), 2)
            res = [eval_noisy_or(g, oa, ob, 99.0, 99.0, 5) for g in val_scored]
            if (res[0]['v85']['control'] > int(res[0]['hybrid']['control'] * 0.45)
                    or res[1]['v85']['control'] > int(res[1]['hybrid']['control'] * 0.12)
                    or res[2]['v85']['control'] > int(res[2]['hybrid']['control'] * 0.20)):
                continue
            if any(r['v85']['weak'] <= r['hybrid']['weak'] or r['v85']['equal'] <= r['hybrid']['equal'] for r in res):
                continue
            obj = sum(2.6 * r['v85']['weak'] + 1.6 * r['v85']['equal'] - 6.0 * r['v85']['control'] for r in res)
            fast_cands.append((obj, oa, ob, res))
    fast_cands.sort(key=lambda x: x[0], reverse=True)
    assert fast_cands, 'No Noisy-OR (offset_a, offset_b) candidate met validation criteria!'

    # Step 3: Tune dual-timescale sustained integrator (slow_k = 4 or 5) on top 8 (oa, ob) pairs
    best = None
    for _, oa, ob, _ in fast_cands[:8]:
        for slow_k in (4, 5):
            slow_grid = [(99.0, 99.0)] + [
                (round(-d, 2), round(-d - m, 2))
                for d in (0.20, 0.35, 0.50, 0.65)
                for m in (0.20, 0.35, 0.50)
            ]
            for sthr, sflr in slow_grid:
                res = [eval_noisy_or(g, oa, ob, sthr, sflr, slow_k) for g in val_scored]
                if (res[0]['v85']['control'] > int(res[0]['hybrid']['control'] * 0.45)
                        or res[1]['v85']['control'] > int(res[1]['hybrid']['control'] * 0.12)
                        or res[2]['v85']['control'] > int(res[2]['hybrid']['control'] * 0.20)):
                    continue
                if any(r['v85']['weak'] <= r['hybrid']['weak'] or r['v85']['equal'] <= r['hybrid']['equal'] for r in res):
                    continue
                gain = sum(2.6 * r['v85']['weak'] + 1.6 * r['v85']['equal'] - 6.0 * r['v85']['control'] for r in res)
                cfg = dict(
                    combine='noisy_or',
                    alpha=0.0,
                    offset_a=float(oa),
                    offset_b=float(ob),
                    fast_threshold=0.0,
                    slow_threshold=float(sthr),
                    slow_floor=float(sflr),
                    slow_k=int(slow_k),
                    preserve_floor=None,
                )
                key = (gain, -sum(r['v85']['control'] for r in res), ob, oa)
                if best is None or key > best[0]:
                    best = (key, cfg, dict(zip(val_names, res)))
    assert best is not None
    return best[1], best[2]


def replay_live(cfg, runtime, z, x, lr):
    ok = (z[:, 1] > 0) & (z[:, 2] == 0)
    lin = np.round(support(CFG, z[:, 4:]), 5)
    hy = (z[:, 3] > 0) | (peak(z[None], CFG)[0] > CFG['threshold'])
    rule = Rule(cfg)
    scores, preds = [], []
    for i in range(len(z)):
        sc, res, _, _ = rule.step_joint(
            float(z[i, 0]), bool(hy[i]), z[i, 4:], x[i], lr[i], float(lin[i]), runtime, bool(ok[i])
        )
        scores.append(np.nan if sc is None else sc)
        preds.append(bool(res))
    return np.array(scores, dtype=np.float64), np.array(preds, dtype=bool), hy


def main():
    t0 = time.monotonic()
    print('Loading training & validation splits...', flush=True)
    tr_raw = load_records('hybrid', 'train', 1200) + load_records('field400', 'train', 1200)
    va_specs = [('hybrid', 'val', 400), ('field400', 'val', 320), ('field400', 'generator', 240)]
    va_names = [f'{a}/{b}' for a, b, _ in va_specs]
    va_raw = [load_records(*s) for s in va_specs]

    print(f'Building exact 129-dim causal features ({time.monotonic()-t0:.1f}s)...', flush=True)
    tr_built = build_group_joints(tr_raw)
    va_built = [build_group_joints(g) for g in va_raw]

    print(f'Fitting Expert A (balanced non-negative steady linear) & Expert B (steady joint GBDT)...', flush=True)
    lin_cfg = fit_expert_a(tr_built, reg=0.45)

    candidates = [
        dict(name='reg_med', max_iter=150, max_depth=4, max_leaf_nodes=12, min_samples_leaf=100, l2=14.0, lr_rate=0.06, max_features=0.65, hard_neg_boost=1.6),
        dict(name='reg_rich', max_iter=180, max_depth=4, max_leaf_nodes=15, min_samples_leaf=85, l2=10.0, lr_rate=0.06, max_features=0.70, hard_neg_boost=1.5),
    ]
    chosen = None
    for cand in candidates:
        name = cand.pop('name')
        gbdt = fit_expert_b(tr_built, **cand)
        va_scored = [score_built(b, gbdt, lin_cfg) for b in va_built]
        rule_cfg, va_res = select_rule(va_scored, va_names)
        obj = sum(2.6 * r['v85']['weak'] + 1.6 * r['v85']['equal'] - 6.0 * r['v85']['control'] for r in va_res.values())
        print(f'  [{name}] val_obj={obj:.1f} cfg={rule_cfg}', flush=True)
        for k, r in va_res.items():
            print(f'    {k:20s} hy={r["hybrid"]} -> v85={r["v85"]} (lost={r["lost_hits"]})', flush=True)
        if chosen is None or obj > chosen[0]:
            chosen = (obj, name, gbdt, rule_cfg, va_res)

    _, best_name, gbdt, rule_cfg, va_res = chosen
    print(f'\nSelected candidate: {best_name} | rule={rule_cfg}', flush=True)

    packed = dict(**export_gbdt(gbdt), **lin_cfg, **rule_cfg)
    runtime = RotorModel(packed)

    test_specs = [
        ('mixed', ('hybrid', 'test', 480)),
        ('distance', ('field400', 'range400', 240)),
        ('generator', ('confirm', 'generator', 120)),
        ('range400', ('confirm', 'range400', 120)),
        ('unseen_gen', ('stress', 'unseen_gen', 120)),
    ]
    report = dict(
        version='8.5.0',
        selected_model=best_name,
        settings=rule_cfg,
        expert_a_weights=dict(zip(EXPERT_A_NAMES, [round(w, 5) for w in lin_cfg['lin_weights']])),
        validation=va_res,
        lr_sha256=hashlib.sha256(LR_MODEL_PATH.read_bytes()).hexdigest(),
    )
    verified_windows = 0
    max_score_diff = 0.0
    print('\n=== HELD-OUT TEST EVALUATION & BIT-FOR-BIT LIVE PARITY CHECK ===', flush=True)
    for tag, spec in test_specs:
        raw = load_records(*spec)
        built = build_group_joints(raw)
        scored = score_built(built, gbdt, lin_cfg)
        rep = eval_noisy_or(
            scored, rule_cfg['offset_a'], rule_cfg['offset_b'],
            rule_cfg['slow_threshold'], rule_cfg['slow_floor'], rule_cfg['slow_k'],
        )
        live_hits = []
        for (z, x, lr, m, ok, lin, hy, after, joints), (_, _, _, _, sb, sa, _) in zip(built, scored):
            expected_s = np.maximum(sa - rule_cfg['offset_a'], sb - rule_cfg['offset_b'])
            v_hits = []
            for v in range(z.shape[0]):
                sc_live, pred_live, hy_live = replay_live(packed, runtime, z[v], x[v], lr[v])
                assert np.array_equal(hy_live, hy[v])
                valid = ok[v]
                if valid.any():
                    diff = float(np.max(np.abs(sc_live[valid] - expected_s[v, valid])))
                    if diff > max_score_diff:
                        max_score_diff = diff
                    assert diff < 1e-4, f'Score parity diff {diff} on {tag}'
                verified_windows += int(z.shape[1])
                v_hits.append(bool((pred_live & after[v]).any()))
            live_hits.append(v_hits)
        assert rep['v85'] == measure(np.array(live_hits, dtype=bool)), f'Live decision parity mismatch on {tag}!'
        report[tag] = rep
        print(f'  {tag:12s} | ref={rep["reference"]} | hy={rep["hybrid"]} | v85={rep["v85"]} | lost={rep["lost_hits"]}', flush=True)

    report['verified_windows'] = verified_windows
    report['max_score_diff'] = round(max_score_diff, 8)
    print(f'Verified {verified_windows:,} test windows (max score diff = {max_score_diff:.2e})', flush=True)

    print('\n=== 15 ARCHIVED REAL FIELD RECORDINGS ===', flush=True)
    archive = {}
    with (np.load(OUT / 'replays_x.npz', allow_pickle=False) as rx,
          np.load(OUT / 'replays_lr.npz', allow_pickle=False) as rlr,
          np.load(D / 'recorded_scores.npz', allow_pickle=False) as raw_rec):
        for name in raw_rec.files:
            z = raw_rec[name]
            x = rx[name]
            lr = rlr[name]
            t = z[:, 0]
            base = z[:, 3] > 0
            sc, actual, hy = replay_live(packed, runtime, z, x, lr)
            first = lambda y: float(t[y][0]) if y.any() else None
            valid_sc = sc[np.isfinite(sc)]
            archive[name] = dict(
                n_windows=int(len(z)),
                first_ref=first(base),
                first_hy=first(hy),
                first_v85=first(actual),
                hits_ref=int(base.sum()),
                hits_hy=int(hy.sum()),
                hits_v85=int(actual.sum()),
                max_score=round(float(valid_sc.max()), 3) if len(valid_sc) else None,
                p95_score=round(float(np.quantile(valid_sc, 0.95)), 3) if len(valid_sc) else None,
            )
            a = archive[name]
            print(f'  {name:52s} | ref={a["hits_ref"]:3d} ({str(a["first_ref"]):>5s}) '
                  f'| hy={a["hits_hy"]:3d} ({str(a["first_hy"]):>5s}) '
                  f'| v85={a["hits_v85"]:3d} ({str(a["first_v85"]):>5s}) | max={a["max_score"]}', flush=True)
    report['recordings'] = archive

    bpf_path = OUT / 'bpf.json'
    bpf_bytes = json.dumps(packed, separators=(',', ':'), allow_nan=False).encode('utf-8')
    bpf_path.write_bytes(bpf_bytes)
    report['bpf_sha256'] = hashlib.sha256(bpf_bytes).hexdigest()
    (OUT / 'results.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    print(f'\nSAVED {bpf_path} (sha256={report["bpf_sha256"]}) in {time.monotonic()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
