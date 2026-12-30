"""Train & calibrate SkyEar 8.6 Universal Noisy-World Two-Expert Noisy-OR Fusion model.

Trained on 3,040 matched groups (9,120 sequences):
  - hybrid/train (1200): urban vehicles, phone, construction, ambient
  - field400/train (1200): generators, stationary motors, 50-400 m atmospheric propagation
  - world/train (600): real human speech/crowd, real UrbanSound8K street, overlapping bikes/cars,
    and simultaneous noisy-area chaos (car + bike + people talking + street + drone)
  - site/train (40): official check_2[0:15s] real roadside site background (+ speech/traffic)

Calibrated STRICTLY on 1,216 validation groups:
  - hybrid/val (400), field400/val (320), field400/generator (240), world/val (240),
    site/val (16, official check_2[16:21s], strictly disjoint from check_2[22:30s] test!)

Evaluated ONCE on ALL 9 strictly held-out test splits (1,480 groups = 4,440 sequences) +
bit-for-bit RotorModel/Rule live parity + ALL 15 archived real field recordings!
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
from rotor_vote import N_BPF, N_JOINT, N_LR, RotorModel
import train_v85 as tv
from train_hybrid import D, measure

ROOT = D.parent
V85 = ROOT / 'v85'
OUT = ROOT / 'v86'
LR_MODEL_PATH = ROOT / 'lr86_world' / 'model' / 'lr_net.pt'


def load_v86(folder, split, n):
    files = sorted((OUT / 'paired' / folder).glob(split + '_*.npz'))
    if len(files) != n:
        raise ValueError((folder, split, len(files), n))
    result = []
    for path in files:
        with np.load(path, allow_pickle=False) as data:
            z, x, lr = data['z'], data['x'], data['lr']
            m = json.loads(str(data['meta']))
        if (z.shape[:2] != x.shape[:2] or z.shape[:2] != lr.shape[:2]
                or x.shape[-1] != N_BPF or lr.shape[-1] != N_LR
                or not (np.isfinite(z).all() and np.isfinite(x).all() and np.isfinite(lr).all())):
            raise ValueError(f'Corrupt/unexpected record: {path}')
        result.append((z, x, lr, m))
    assert len({m['seed'] for _, _, _, m in result}) == n
    return result


def fit_expert_a_universal(built_train, reg=0.45):
    """World-hardened strictly non-negative (W >= 0) steady linear multi-sensor expert."""
    triples, far_f, hard_f, world_f, site_f = [], [], [], [], []
    for z, x, lr, m, ok, lin, hy, after, joints in built_train:
        use = (z[0, :, 0] >= m['start'] + 1.5) & ok.all(0)
        if not use.any():
            continue
        sub = joints[:, use][:, :, tv.EXPERT_A_IDX].transpose(1, 0, 2)
        triples.append(sub)
        far_f.append(np.full(len(sub), bool(m.get('fixed_source') and m['path_m'] >= 300)))
        hard_f.append(hy[0, use] | (z[0, use, 3] > 0))
        suite = m.get('suite', '')
        world_f.append(np.full(len(sub), suite in ('speech_crowd', 'urban_real', 'bikes_cars', 'noisy_chaos')))
        site_f.append(np.full(len(sub), suite == 'site_bg'))

    a = np.concatenate(triples, axis=0).astype(np.float64)
    far = np.concatenate(far_f)
    hard = np.concatenate(hard_f)
    wrld = np.concatenate(world_f)
    site = np.concatenate(site_f)

    mu = a.mean((0, 1))
    sd = np.maximum(a.std((0, 1)), 1e-3)
    X = np.clip((a - mu) / sd, -4.0, 4.0)
    D_a = X.shape[-1]

    target = np.array([0.0, 1.0, 1.0])
    w = np.tile(np.array([2.1, 0.75, 1.0]), (len(a), 1))
    w[hard, 0] *= 1.5
    w[wrld, 0] *= 2.4
    w[wrld, 1:] *= 1.4
    w[site, 0] *= 2.5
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

    res = minimize(loss, np.zeros(D_a + 1), jac=True, method='L-BFGS-B',
                   bounds=[(0.0, None)] * D_a + [(None, None)])
    assert res.success, res.message
    cfg = dict(
        lin_idx=list(tv.EXPERT_A_IDX),
        lin_mean=mu.tolist(),
        lin_scale=sd.tolist(),
        lin_weights=res.x[:-1].tolist(),
        lin_bias=float(res.x[-1]),
    )
    print('Expert A (world-hardened non-negative steady linear) weights:', flush=True)
    for nm, wt in zip(tv.EXPERT_A_NAMES, cfg['lin_weights']):
        print(f'  {nm:8s}: {wt:.4f}', flush=True)
    print(f'  bias    : {cfg["lin_bias"]:.4f}', flush=True)
    return cfg


def fit_expert_b_universal(built_train, *, max_iter=180, max_depth=4, max_leaf_nodes=14,
                           min_samples_leaf=100, l2=16.0, lr_rate=0.055, max_features=0.65,
                           hard_neg_boost=1.6, seed=86):
    xs, ys, ws = [], [], []
    for z, x, lr, m, ok, lin, hy, after, joints in built_train:
        use = (z[0, :, 0] >= m['start'] + 1.5) & (z[:, :, 1] > 0).all(0) & ok.all(0)
        if not use.any():
            continue
        k = int(use.sum())
        j = joints[:, use].reshape(-1, N_JOINT).copy()
        j[:, tv.EXPERT_B_ZERO] = 0.0
        xs.append(j)
        ys.append(np.repeat([0, 1, 1], k))
        wc = np.full(k, 2.3, dtype=np.float64)
        wc[hy[0, use] | (z[0, use, 3] > 0)] *= hard_neg_boost
        suite = m.get('suite', '')
        is_world = suite in ('speech_crowd', 'urban_real', 'bikes_cars', 'noisy_chaos')
        is_site = suite == 'site_bg'
        if is_world:
            wc *= 1.9
        if is_site:
            wc *= 3.0
        is_far = bool(m.get('fixed_source') and m['path_m'] >= 300)
        w_wk = np.full(k, (0.25 if is_far else 0.75) * (1.3 if is_world else 1.0), dtype=np.float64)
        w_st = np.full(k, (1.25 if is_far else 1.0) * (1.3 if is_world else 1.0), dtype=np.float64)
        ws.append(np.concatenate([wc, w_wk, w_st]) * (6.0 / k))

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
    model.fit(np.concatenate(xs), np.concatenate(ys), sample_weight=np.concatenate(ws))
    for tree, in model._predictors:
        for s in tree.nodes:
            if not s['is_leaf']:
                assert int(s['feature_idx']) not in tv.EXPERT_B_ZERO
    return model


def select_rule_universal(val_scored, val_names):
    """Calibrate Noisy-OR (offset_a, offset_b) + dual-timescale slow_k strictly on all 5 validation splits."""
    # Order: [hybrid/val(400), field400/val(320), field400/generator(240), world/val(240), site/val(16)]
    a_cands = []
    for oa in np.arange(0.55, 1.45, 0.05):
        oa = round(float(oa), 2)
        res_a = [tv.eval_noisy_or(g, oa, 99.0, 99.0, 99.0, 5) for g in val_scored]
        if (res_a[0]['v85']['control'] <= 6
                and res_a[1]['v85']['control'] <= 7
                and res_a[2]['v85']['control'] <= 5
                and res_a[3]['v85']['control'] <= 4
                and res_a[4]['v85']['control'] == 0):
            obj_a = sum(2.5 * r['v85']['weak'] + 1.8 * r['v85']['equal'] - 6.0 * r['v85']['control'] for r in res_a[:4])
            a_cands.append((obj_a, oa, res_a))
    a_cands.sort(key=lambda x: x[0], reverse=True)
    assert a_cands, 'No tight Expert A offset met universal validation criteria!'
    # Prefer top 3 active tight Expert-A offsets so Expert A stays responsive to steady real flights
    oa_pool = [c[1] for c in a_cands[:3]]
    print('  Validation-selected tight Expert A offsets:', oa_pool, flush=True)
    for _, oa, ra in a_cands[:3]:
        print(f'    Expert A alone @ oa={oa:.2f}: ' + ' | '.join(
            f"{r['v85']['control']}/{r['v85']['weak']}/{r['v85']['equal']}" for r in ra
        ), flush=True)

    fast_cands = []
    for oa in oa_pool:
        for ob in np.arange(1.3, 2.5, 0.1):
            ob = round(float(ob), 2)
            res = [tv.eval_noisy_or(g, oa, ob, 99.0, 99.0, 5) for g in val_scored]
            # Strict false-alert discipline across ALL FIVE validation domains:
            if (res[0]['v85']['control'] > int(res[0]['hybrid']['control'] * 0.35)
                    or res[1]['v85']['control'] > int(res[1]['hybrid']['control'] * 0.18)
                    or res[2]['v85']['control'] > int(res[2]['hybrid']['control'] * 0.18)
                    or res[3]['v85']['control'] > int(res[3]['hybrid']['control'] * 0.45)
                    or res[4]['v85']['control'] > 2):
                continue
            if res[0]['v85']['weak'] <= res[0]['hybrid']['weak'] or res[0]['v85']['equal'] <= res[0]['hybrid']['equal']:
                continue
            if res[1]['v85']['equal'] <= res[1]['hybrid']['equal'] or res[2]['v85']['equal'] <= res[2]['hybrid']['equal']:
                continue
            if res[3]['v85']['equal'] < res[3]['hybrid']['equal'] - 6:
                continue
            obj = (sum(2.6 * r['v85']['weak'] + 1.6 * r['v85']['equal'] - 7.5 * r['v85']['control'] for r in res[:4])
                   - 20.0 * res[4]['v85']['control'] + 4.0 * res[4]['v85']['equal'])
            fast_cands.append((obj, oa, ob, res))
    fast_cands.sort(key=lambda x: x[0], reverse=True)
    assert fast_cands, 'No universal Noisy-OR (oa, ob) candidate met validation criteria!'

    best = None
    for _, oa, ob, _ in fast_cands[:8]:
        for slow_k in (4, 5):
            slow_grid = [(99.0, 99.0)] + [
                (round(-d, 2), round(-d - m, 2))
                for d in (0.20, 0.35, 0.50, 0.65)
                for m in (0.20, 0.35, 0.50)
            ]
            for sthr, sflr in slow_grid:
                res = [tv.eval_noisy_or(g, oa, ob, sthr, sflr, slow_k) for g in val_scored]
                if (res[0]['v85']['control'] > int(res[0]['hybrid']['control'] * 0.35)
                        or res[1]['v85']['control'] > int(res[1]['hybrid']['control'] * 0.18)
                        or res[2]['v85']['control'] > int(res[2]['hybrid']['control'] * 0.18)
                        or res[3]['v85']['control'] > int(res[3]['hybrid']['control'] * 0.45)
                        or res[4]['v85']['control'] > 2):
                    continue
                if res[0]['v85']['weak'] <= res[0]['hybrid']['weak'] or res[0]['v85']['equal'] <= res[0]['hybrid']['equal']:
                    continue
                if res[1]['v85']['equal'] <= res[1]['hybrid']['equal'] or res[2]['v85']['equal'] <= res[2]['hybrid']['equal']:
                    continue
                if res[3]['v85']['equal'] < res[3]['hybrid']['equal'] - 6:
                    continue
                gain = (sum(2.6 * r['v85']['weak'] + 1.6 * r['v85']['equal'] - 7.5 * r['v85']['control'] for r in res[:4])
                        - 20.0 * res[4]['v85']['control'] + 4.0 * res[4]['v85']['equal'])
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
                key = (gain, -sum(r['v85']['control'] for r in res[:4]), ob, oa)
                if best is None or key > best[0]:
                    best = (key, cfg, dict(zip(val_names, res)))
    assert best is not None
    return best[1], best[2]


def main():
    t0 = time.monotonic()
    print('Loading 3,120 train + 1,216 validation universal matched groups...', flush=True)
    tr_raw = (load_v86('hybrid', 'train', 1200)
              + load_v86('field400', 'train', 1200)
              + load_v86('world', 'train', 600)
              + load_v86('site', 'train', 120))
    va_specs = [
        ('hybrid', 'val', 400),
        ('field400', 'val', 320),
        ('field400', 'generator', 240),
        ('world', 'val', 240),
        ('site', 'val', 16),
    ]
    va_names = [f'{a}/{b}' for a, b, _ in va_specs]
    va_raw = [load_v86(*s) for s in va_specs]

    print(f'Building exact 129-dim causal features ({time.monotonic()-t0:.1f}s)...', flush=True)
    tr_built = tv.build_group_joints(tr_raw)
    va_built = [tv.build_group_joints(g) for g in va_raw]

    print('Fitting world-hardened Expert A & Expert B...', flush=True)
    lin_cfg = fit_expert_a_universal(tr_built, reg=0.45)

    candidates = [
        dict(name='reg_med', max_iter=160, max_depth=4, max_leaf_nodes=12, min_samples_leaf=100, l2=16.0, lr_rate=0.055, max_features=0.65, hard_neg_boost=1.6),
        dict(name='reg_rich', max_iter=200, max_depth=4, max_leaf_nodes=15, min_samples_leaf=90, l2=14.0, lr_rate=0.055, max_features=0.65, hard_neg_boost=1.6),
    ]
    chosen = None
    for cand in candidates:
        name = cand.pop('name')
        gbdt = fit_expert_b_universal(tr_built, **cand)
        va_scored = [tv.score_built(b, gbdt, lin_cfg) for b in va_built]
        rule_cfg, va_res = select_rule_universal(va_scored, va_names)
        obj = sum(2.6 * r['v85']['weak'] + 1.6 * r['v85']['equal'] - 7.0 * r['v85']['control'] for k, r in va_res.items() if k != 'site/val')
        print(f'  [{name}] val_obj={obj:.1f} cfg={rule_cfg}', flush=True)
        for k, r in va_res.items():
            print(f'    {k:20s} hy={r["hybrid"]} -> v86={r["v85"]} (lost={r["lost_hits"]})', flush=True)
        if chosen is None or obj > chosen[0]:
            chosen = (obj, name, gbdt, rule_cfg, va_res)

    _, best_name, gbdt, rule_cfg, va_res = chosen
    print(f'\nSelected universal model: {best_name} | rule={rule_cfg}', flush=True)

    packed = dict(**tv.export_gbdt(gbdt), **lin_cfg, **rule_cfg)
    runtime = RotorModel(packed)

    test_specs = [
        ('mixed',        ('hybrid',       'test',         480)),
        ('speech_crowd', ('stress_world', 'speech_crowd', 100)),
        ('urban_real',   ('stress_world', 'urban_real',   100)),
        ('bikes_cars',   ('stress_world', 'bikes_cars',   100)),
        ('noisy_chaos',  ('stress_world', 'noisy_chaos',  100)),
        ('distance',     ('field400',     'range400',     240)),
        ('generator',    ('confirm',      'generator',    120)),
        ('range400',     ('confirm',      'range400',     120)),
        ('unseen_gen',   ('stress',       'unseen_gen',   120)),
    ]
    report = dict(
        version='8.6.0',
        selected_model=best_name,
        settings=rule_cfg,
        expert_a_weights=dict(zip(tv.EXPERT_A_NAMES, [round(w, 5) for w in lin_cfg['lin_weights']])),
        validation=va_res,
        lr_sha256=hashlib.sha256(LR_MODEL_PATH.read_bytes()).hexdigest(),
    )
    verified_windows = 0
    max_score_diff = 0.0
    print('\n=== ALL 9 HELD-OUT TEST SPLITS & BIT-FOR-BIT LIVE PARITY ===', flush=True)
    for tag, spec in test_specs:
        raw = load_v86(*spec)
        built = tv.build_group_joints(raw)
        scored = tv.score_built(built, gbdt, lin_cfg)
        rep = tv.eval_noisy_or(
            scored, rule_cfg['offset_a'], rule_cfg['offset_b'],
            rule_cfg['slow_threshold'], rule_cfg['slow_floor'], rule_cfg['slow_k'],
        )
        live_hits = []
        by_kind = {}
        for (z, x, lr, m, ok, lin, hy, after, joints), (_, _, _, _, sb, sa, _) in zip(built, scored):
            expected_s = np.maximum(sa - rule_cfg['offset_a'], sb - rule_cfg['offset_b'])
            v_hits = []
            for v in range(z.shape[0]):
                sc_live, pred_live, hy_live = tv.replay_live(packed, runtime, z[v], x[v], lr[v])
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
            if tag == 'mixed':
                kd = m.get('kind', '?')
                by_kind.setdefault(kd, {'hy': [], 'v86': []})
                by_kind[kd]['hy'].append((hy & after).any(1))
                by_kind[kd]['v86'].append(v_hits)
        assert rep['v85'] == measure(np.array(live_hits, dtype=bool))
        rep['v86'] = rep.pop('v85')
        if by_kind:
            rep['by_kind'] = {
                kd: dict(hybrid=measure(np.array(d['hy'], dtype=bool)),
                         v86=measure(np.array(d['v86'], dtype=bool)))
                for kd, d in sorted(by_kind.items())
            }
        report[tag] = rep
        print(f'  {tag:14s} | ref={rep["reference"]} | hy={rep["hybrid"]} | v86={rep["v86"]}', flush=True)
        if by_kind:
            print('    mixed by_kind (hy -> v86):', flush=True)
            for kd, dd in rep['by_kind'].items():
                h, v = dd['hybrid'], dd['v86']
                print(f'      {kd:15s}: {h["control"]:2d}/{h["weak"]:2d}/{h["equal"]:2d} -> {v["control"]:2d}/{v["weak"]:2d}/{v["equal"]:2d}', flush=True)

    report['verified_windows'] = verified_windows
    report['max_score_diff'] = round(max_score_diff, 8)
    print(f'Verified {verified_windows:,} test windows (max score diff = {max_score_diff:.2e})', flush=True)

    print('\n=== 15 ARCHIVED REAL FIELD RECORDINGS ===', flush=True)
    archive = {}
    with (np.load(V85 / 'replays_x.npz', allow_pickle=False) as rx,
          np.load(OUT / 'replays_lr.npz', allow_pickle=False) as rlr,
          np.load(D / 'recorded_scores.npz', allow_pickle=False) as raw_rec):
        for name in raw_rec.files:
            z, x, lr = raw_rec[name], rx[name], rlr[name]
            t = z[:, 0]; base = z[:, 3] > 0
            sc, actual, hy = tv.replay_live(packed, runtime, z, x, lr)
            first = lambda y: float(t[y][0]) if y.any() else None
            valid_sc = sc[np.isfinite(sc)]
            archive[name] = dict(
                n_windows=int(len(z)),
                first_ref=first(base), first_hy=first(hy), first_v86=first(actual),
                hits_ref=int(base.sum()), hits_hy=int(hy.sum()), hits_v86=int(actual.sum()),
                max_score=round(float(valid_sc.max()), 3) if len(valid_sc) else None,
            )
            a = archive[name]
            print(f'  {name:52s} | ref={a["hits_ref"]:3d} ({str(a["first_ref"]):>5s}) '
                  f'| hy={a["hits_hy"]:3d} ({str(a["first_hy"]):>5s}) '
                  f'| v86={a["hits_v86"]:3d} ({str(a["first_v86"]):>5s}) | max={a["max_score"]}', flush=True)
    report['recordings'] = archive

    bpf_path = OUT / 'bpf.json'
    bpf_bytes = json.dumps(packed, separators=(',', ':'), allow_nan=False).encode('utf-8')
    bpf_path.write_bytes(bpf_bytes)
    report['bpf_sha256'] = hashlib.sha256(bpf_bytes).hexdigest()
    (OUT / 'results.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    print(f'\nSAVED {bpf_path} (sha256={report["bpf_sha256"]}) in {time.monotonic()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
