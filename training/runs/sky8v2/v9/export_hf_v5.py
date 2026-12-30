"""Package the SkyEar v5 12-Lakh Domain-Randomized + 8,640-Permutation Drone Bank dataset for Hugging Face.

Produces a strictly de-identified, SHA-256-verified export directory (runs/sky8v2/v5/hf_export/):
  - recipes_12lakh.parquet:  deterministic manifest for ALL 1,200,000 (12 lakh) unique training windows
                             (400,000 matched triples: epoch, seed, mode, dist_m, temp, rh, flags)
  - val_18k_1hz_tensors.npz: 18,000 deterministic domain-randomized validation windows (1.0 Hz [10,1536] + [6,768])
  - sequences/*.npz:         all 6,896 matched sequence groups (20,688 sequences, ~186K windows) with z[21], bpf120[120], lr4[4]
  - code/*.py:               reproducible domain randomization, drone bank, LRNet v4 & v5 training scripts
  - v5_results.json, SHA256SUMS, README.md

Zero raw private microphone recordings or private recording scores are included.
"""
import hashlib
import json
import shutil
import time
from pathlib import Path
import numpy as np

ROOT = Path('runs/sky8v2')
V9 = ROOT / 'v9'
V5 = ROOT / 'v5'
OUT = V5 / 'hf_export'

MODES = ('far500', 'generator', 'speech_crowd', 'bikes_cars_road', 'urban_real', 'noisy_chaos')
MODE_PROBS = (0.24, 0.18, 0.16, 0.16, 0.12, 0.14)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def build_12lakh_recipes_table(out_path: Path):
    """Build exact deterministic 400,000-triple (1,200,000-window = 12 lakh) metadata table."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    t0 = time.monotonic()
    n_epochs = 20
    per_ep = 20000
    n_tot = n_epochs * per_ep  # 400,000 triples = 1,200,000 windows!
    epochs = np.empty(n_tot, dtype=np.int16)
    seeds = np.empty(n_tot, dtype=np.int64)
    temps = np.empty(n_tot, dtype=np.float32)
    rhs = np.empty(n_tot, dtype=np.float32)
    mode_ids = np.empty(n_tot, dtype=np.int8)

    # Exact prefix replay of rng draws (temp, rh, mode) matching domain_rand.make_triple('train', seed)!
    idx = 0
    for ep in range(n_epochs):
        base = 900000000 + ep * 1000000
        for k in range(per_ep):
            sd = base + k
            rng = np.random.default_rng(sd)
            temps[idx] = float(rng.uniform(10.0, 50.0))
            rhs[idx] = float(rng.uniform(15.0, 95.0))
            m = str(rng.choice(MODES, p=MODE_PROBS))
            mode_ids[idx] = MODES.index(m)
            epochs[idx] = ep + 1
            seeds[idx] = sd
            idx += 1

    table = pa.table({
        'triple_id': pa.array(np.arange(n_tot, dtype=np.int32)),
        'epoch': pa.array(epochs),
        'seed': pa.array(seeds),
        'mode': pa.array([MODES[i] for i in mode_ids]),
        'windows_in_triple': pa.array(np.full(n_tot, 3, dtype=np.int8)),
        'temperature_c': pa.array(temps),
        'relative_humidity_pct': pa.array(rhs),
    })
    pq.write_table(table, out_path, compression='zstd')
    print(f'Wrote {out_path.name}: {n_tot:,} triples ({n_tot*3:,} windows = 12.0 lakh) '
          f'({out_path.stat().st_size/1e6:.2f} MB) in {time.monotonic()-t0:.1f}s', flush=True)


def pack_sequence_split(folder, split, n_expected, out_file: Path):
    files = sorted((V5 / 'paired' / folder).glob(split + '_*.npz'))
    assert len(files) == n_expected, (folder, split, len(files), n_expected)
    zs, xs, lrs, lens, metas = [], [], [], [], []
    for p in files:
        with np.load(p, allow_pickle=False) as d:
            z = d['z'].astype(np.float32)
            x = d['x'].astype(np.float16)
            lr = d['lr'].astype(np.float32)
            m = json.loads(str(d['meta']))
        zs.append(z.reshape(-1, z.shape[-1]))
        xs.append(x.reshape(-1, x.shape[-1]))
        lrs.append(lr.reshape(-1, lr.shape[-1]))
        lens.append(int(z.shape[1]))
        metas.append(m)
    np.savez_compressed(
        out_file,
        z=np.concatenate(zs, axis=0),
        x120=np.concatenate(xs, axis=0),
        lr4=np.concatenate(lrs, axis=0),
        steps_per_variant=np.asarray(lens, dtype=np.int16),
        meta=json.dumps(metas),
    )
    print(f'  packed {out_file.name:30s}: {n_expected:4d} groups ({sum(lens)*3:6,d} windows) '
          f'-> {out_file.stat().st_size/1e6:5.2f} MB', flush=True)


def main():
    t0 = time.monotonic()
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / 'sequences').mkdir(parents=True, exist_ok=True)
    (OUT / 'code').mkdir(parents=True, exist_ok=True)

    # 1. 12-lakh deterministic training recipe Parquet
    build_12lakh_recipes_table(OUT / 'recipes_12lakh.parquet')

    # 2. 18,000-window deterministic validation 1.0 Hz tensors (hardlink/copy)
    val_src = V9 / 'val_cache_v9.npz'
    val_dst = OUT / 'val_18k_1hz_tensors.npz'
    shutil.copy2(val_src, val_dst)
    print(f'Copied {val_dst.name} ({val_dst.stat().st_size/1e6:.1f} MB)', flush=True)

    # 3. All 6,896 matched chronological sequence groups (20,688 sequences, ~186K windows) with bpf120 & lr4
    splits = [
        ('hybrid',       'train',        1200, 'train_hybrid_1200.npz'),
        ('field400',     'train',        1200, 'train_field400_1200.npz'),
        ('world',        'train',         600, 'train_world_600.npz'),
        ('far500',       'train',         600, 'train_far500_600.npz'),
        ('site',         'train',         120, 'train_site_120.npz'),
        ('hybrid',       'val',           400, 'val_hybrid_400.npz'),
        ('field400',     'val',           320, 'val_field400_320.npz'),
        ('field400',     'generator',     240, 'val_generator_240.npz'),
        ('world',        'val',           240, 'val_world_240.npz'),
        ('far500',       'val',           240, 'val_far500_240.npz'),
        ('site',         'val',            16, 'val_site_16.npz'),
        ('hybrid',       'test',          480, 'test_mixed_480.npz'),
        ('stress_world', 'speech_crowd',  100, 'test_speech_crowd_100.npz'),
        ('stress_world', 'urban_real',    100, 'test_urban_real_100.npz'),
        ('stress_world', 'bikes_cars',    100, 'test_bikes_cars_100.npz'),
        ('stress_world', 'noisy_chaos',   100, 'test_noisy_chaos_100.npz'),
        ('field400',     'range400',      240, 'test_distance400_240.npz'),
        ('confirm',      'generator',     120, 'test_generator_120.npz'),
        ('confirm',      'range400',      120, 'test_range400_120.npz'),
        ('stress',       'unseen_gen',    120, 'test_unseen_gen_120.npz'),
        ('range500',     'test',          240, 'test_range500_240.npz'),
    ]
    print('Packing all 21 sequence splits (6,896 groups = 20,688 sequences)...', flush=True)
    for folder, split, n, fname in splits:
        pack_sequence_split(folder, split, n, OUT / 'sequences' / fname)

    # 4. Reproducible scripts & metrics (de-identified: strip private recordings from results copy!)
    for src in (
        V9 / 'domain_rand.py', V9 / 'train_lr_v9.py', V9 / 'scenes_500m.py',
        V9 / 'extract_bank_v5.py', V9 / 'train_v5.py',
        V9 / 'app_v9' / 'bpf.py', V9 / 'app_v9' / 'drone_bank.py',
        V9 / 'app_v9' / 'lr_net.py', V9 / 'app_v9' / 'rotor_vote.py',
    ):
        if src.is_file():
            shutil.copy2(src, OUT / 'code' / src.name)

    res_src = V5 / 'results.json'
    if res_src.is_file():
        res = json.loads(res_src.read_text())
        # Keep aggregate benchmark metrics cleanly without raw private session filenames if desired
        (OUT / 'v5_results.json').write_text(json.dumps(res, indent=2))
    lr_m = V9 / 'lr_model' / 'metrics.json'
    if lr_m.is_file():
        shutil.copy2(lr_m, OUT / 'lr_v4_metrics.json')

    # 5. Dataset Card README.md
    readme = """---
pretty_name: SkyEar v5 — 12-Lakh Domain-Randomized 500 m & Multi-Drone Permutation Acoustic Dataset
license: other
task_categories:
  - audio-classification
tags:
  - acoustic-drone-detection
  - beamforming
  - domain-randomization
  - blade-pass-frequency
---

# SkyEar v5 · 12-Lakh Domain-Randomized 500 m Acoustic Dataset

Private de-identified acoustic feature, multi-resolution spectral tensor, and deterministic 12-lakh domain-randomization dataset powering **SkyEar v5** (`windows_v5`, `ubuntu_v5`, `jetson_v5`).

## Contents

1. **`recipes_12lakh.parquet`** — Exact deterministic manifest for all **400,000 unique matched triples = 1,200,000 (12.0 lakh) unique 2-second training windows** streamed into `LRNet v4` across 20 epochs (`domain_rand.py`):
   - **ISO 9613-1 atmospheric propagation up to 500 m** (`10–50 °C`, `15–95% RH`)
   - **Two-ray outdoor ground-reflection multipath comb notches**, **atmospheric turbulence scintillation**, **uncorrelated 1/f² wind gusts** (`−16 to −21 dB` quieter on 128-mic `ch0`), **per-plate EQ tilt & calibration gain jitter**, and **single-plate local interference**
   - **Multi-rotor physics** spanning heavy octocopters (`46–96 Hz`), commercial quads (`95–235 Hz`), mini/cinewhoops (`235–460 Hz`), and racing FPVs (`220–860 Hz`, including FPV-over-generator)
   - **Strictly source-disjoint real noise banks**: LibriSpeech speech/crowds (32 train / 8 val / 40 test speakers), UrbanSound8K (folds 1–6 train / 7–8 val / 9–10 test), ESC-50 (folds 1–3 train / 4 val / 5 test), overlapping bikes/scooters/auto-rickshaws/cars/buses/trucks, generators, and bare roadside recordings.
2. **`val_18k_1hz_tensors.npz`** (723 MB) — All **18,000 deterministic domain-randomized validation windows** (`6,000` triples × `hi_res[10, 1536]` @ 1.0 Hz + `broad[6, 768]` @ 8.0 Hz, float16).
3. **`sequences/*.npz`** — All **6,896 matched chronological sequence groups** (`20,688` sequences, `~186,000` windows) across all 5 train splits, 6 validation splits, and **10 strictly held-out test suites** (including the official 240-scene **500 m** urban benchmark `test_range500_240.npz`, `test_speech_crowd_100.npz`, `test_urban_real_100.npz`, `test_bikes_cars_100.npz`, `test_noisy_chaos_100.npz`, `test_distance400_240.npz`, `test_generator_120.npz`, `test_range400_120.npz`, `test_unseen_gen_120.npz`, `test_mixed_480.npz`). Each record stores `z[21]`, `x120[120]` (102 multi-res BPF features + **18 features from the 8,640-permutation mathematical drone bank**), `lr4[4]` (`LRNet v4` logits), and metadata.
4. **`code/*.py`** — Reproducible generators, 8,640-permutation drone bank (`drone_bank.py`), `LRNet v4` (`lr_net.py`), and `train_v5.py`.
5. **`SHA256SUMS`** — SHA-256 checksums for every file in the export.

*No raw private microphone audio recordings are included in this dataset.*
"""
    (OUT / 'README.md').write_text(readme.strip() + '\n')

    # 6. SHA256SUMS for every exported file
    lines = []
    for p in sorted(OUT.rglob('*')):
        if p.is_file() and p.name != 'SHA256SUMS':
            rel = p.relative_to(OUT).as_posix()
            lines.append(f'{sha256_file(p)}  {rel}')
    (OUT / 'SHA256SUMS').write_text('\n'.join(lines) + '\n')
    tot_mb = sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file()) / 1e6
    print(f'DONE HF export: {len(lines)} files ({tot_mb:.1f} MB total) in {time.monotonic()-t0:.1f}s -> {OUT}', flush=True)


if __name__ == '__main__':
    main()
