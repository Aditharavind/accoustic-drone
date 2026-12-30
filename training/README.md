# Training and data generation

The packaged app runs without this directory or a Hugging Face account. To retrain, use a separate Linux working copy and Python 3.12. Run the following commands from the repository root. Use a machine with enough RAM to load the complete feature sets. PyTorch uses CUDA when available for whine training. The final fusion fit uses NumPy and SciPy on CPU.

```bash
cd training
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
hf auth login
rev=83f4992357917b74bb9ff120908fdcdaebeea739
python restore_features.py hybrid --revision "$rev"
bash run.sh hybrid
```

This account must have read access to the [private data](https://huggingface.co/datasets/Aditharavind/skyear360-drone-dataset/tree/83f4992357917b74bb9ff120908fdcdaebeea739). To use a local copy, replace `--revision "$rev"` with `--local /path/to/dataset-root`. The restore script checks SHA-256 sums before use.

## Refit the released fusion

Each of 2,080 scenes has a control, a faint positive and a louder positive. The feature tables contain 1,200 training, 400 calibration and 480 test scenes. The columns encode time, health, veto, reference alert and 17 acoustic features. Only the last 17 enter the learned score. The loader removes padding using the entry time. These are frozen scores produced by the exact upstream models. Recompute the tables when changing any upstream component.

`runs/sky8v2/train_hybrid.py` fits and calibrates the model and runs a whine ablation. `refine.py` selects the optional Traffic support threshold. The files under `runs/sky8v2/hybrid/` include `final.json`, `results.json` and `screen.json`. The latter omits private field replays when their recordings are absent. Compare the new model with `../app/hybrid.json`. Floating-point library versions can affect the last digits. The release was reproduced byte for byte on the training host from the exported sequence files.

## Refit upstream models

In the same environment, run the section you need. Neither command replaces the shipped weights in `app/`.

```bash
# 115,200 matched spectral examples for the propeller branch
python restore_features.py sky8v2 --revision "$rev"
bash run.sh whine

# Earlier compact feature collection and two reference components
python restore_features.py million --revision "$rev"
bash run.sh compact
```

The spectral shards have 38,400 matched groups, each containing three arrays of shape 6 × 896. Training uses 32,000 groups. Validation and test each use 3,200. `full_audit.py` checks balance and seed overlap. Original source IDs were verified during generation and then removed. The export cannot independently verify recording identity. `train_motor.py` trains the final whine candidate under `runs/sky8v2/candidate_c/`. The MLP and transformer use the earlier physics-aware objective in `runs/million_1218/src/fit.py`. Use `SKY_DEVICE=cuda bash run.sh compact` on a suitably sized CUDA system.

The remaining ensemble uses previously trained heads and calibration. See `runs/presence_1218/src/`, `runs/weak_1218/src/`, `runs/traffic_1218/src/`, `runs/reject_1218/src/`, `runs/change_1218/src/` and `runs/kalman_1218/src/`. The older experiments and utilities in `code/` and run directories preserve their original data requirements and some host-specific paths. They are outside the three restore commands.

## Generate fresh examples from audio

Use a clean Linux working copy with the original recording caches or adapt the source readers to your own licensed audio. Generation uses forked workers. Inspect the worker counts before using a smaller host. The private feature export does not contain waveforms. See `code/any_mix.py`, `code/night_mix.py`, `code/eval_public.py` and `runs/sky8v2/generate_hard.py` for the source layout.

- Read the recording split from `reports/hybrid_comparison.json` and per-recording arrays from `features/cache/<recording>/{A8,B2,C9}.npy`.
- Supply the three board streams for the field caches in `runs/clean_presence/cache/Rxxx_i.npy` and `runs/traffic_1218/data/{A8,B2,C9}.npy`. The source sets include R001, R002, R003, R005 and R011.
- Supply `data_noise/esc50/noise_bank.npz` and `data_public/`. For the reported sequence test, the public reader returns 24 events. Keep all versions of each source in its own split. The generator checks the expected caches and sizes.

```bash
# Use the shipped upstream models in a new working copy.
python prepare_reference.py
bash run.sh generate
bash run.sh sequences
bash run.sh hybrid
source runs/sky8v2/env.sh
python "$v/range_check.py"
python "$v/export_features.py"
python "$v/export_sequences.py"
```

`prepare_reference.py` verifies the release manifest entries and refuses to overwrite a different experiment. The generators mix recorded and procedural rotors, detuning, multiple sources, wind, traffic, machinery, mobile-phone playback and environmental audio with temperature-dependent filtering. The spectral examples use prescribed signal-to-noise ratios. `range_check.py` instead applies a source-level assumption and distance loss. See [measurements and limitations](../docs/ARCHITECTURE.md) before interpreting a result.

The two exporters write training features under `runs/sky8v2/export/` and `runs/sky8v2/packed/`. They do not upload audio. Evaluate any new candidate on independent flights and long nuisance-only captures before changing the packaged model.

## SkyEar 8 Field trial

After restoring and fitting Hybrid above, add the new sequence feature tables and fit the 100-tree classifier. The commands below run from `training/` and use the same Python environment.

```bash
python restore_features.py field400 --revision b113fcb35fd5efce9254a83353fed721bbbd852b
bash run.sh field
```

The first stage creates `runs/sky8v2/field400/field.json` and `metrics.json` for the tree-only experiment. The blend stage creates `blended_field.json` and `blend.json`. The packaged `app/field.json` is the blended file. A fresh restore and refit on Deeptech reproduced its SHA-256 digest exactly. The private recording comparison is omitted when local recording scores are unavailable. To regenerate the added examples on the original Linux training host, use `bash run.sh field-scenes` with the source caches required by `generate_hybrid.py`, all three R001 channel caches and the public drone clips. For the additional confirmation groups, run `python runs/sky8v2/field_scenes.py --confirm` after sourcing the training environment. The shared dataset only contains extracted features. Use `python runs/sky8v2/export_sequences.py --field` after sourcing `runs/sky8v2/env.sh` to export.

For a labeled v8.3.0 live run, use `python score_field_log.py /path/to/live_skyear8_run.jsonl`. Each new mark starts a separate interval. Exclude unknown scenes and the first two seconds after each mark to reduce overlap with the previous scene. Compare only healthy rows with both scores available. Count active windows as correlated observations. A flight can already be in progress when marked.

## SkyEar 8.4 BPF verifier

Run these commands in the training directory with the environment above. The private BPF feature export includes the paired acoustic score tables. On a clean checkout the trainer reads the original configuration from `../app/hybrid.json`. Keep the original configuration fixed when reproducing a run.

```bash
python restore_features.py bpf84
bash run.sh bpf
```

This writes `runs/sky8v2/bpf84/bpf.json` and `results.json`. The 15-recording regression check requires local recording descriptors and original recorded scores. It is skipped on a feature-only installation. Use the bundled weight hash in `app/rotor_vote.py` to identify the release.

To rebuild features from the original caches, restore the Hybrid and Field score tables and run `bash run.sh bpf-scenes` on the original training host. This step uses fork-based Linux workers, raw source caches, local recording inputs and temporary spectral files. Use `SKY_JOBS` to control worker count. Run `python runs/sky8v2/export_bpf.py` to package de-identified feature tables without the audio or recording scores. The [tracker documentation](../docs/BPF.md) describes the split and evaluation.

## SkyEar 8.6 universal noisy-world BPF + LRNet

The v8.6 universal pipeline on the training host (`runs/sky8v2/`) builds strictly source-disjoint noisy-world corpora and trains both `LRNet v3` and the Two-Expert Noisy-OR verifier:

1. `noisy_bank.py` — speaker-disjoint LibriSpeech (`dev-clean` split 32/8 train/val, `test-clean` 40 unseen speakers test-only) and fold-disjoint UrbanSound8K (folds 1–6 train, 7–8 val, 9–10 test-only).
2. `generate_lr.py` + `generate_lr_world.py` — generates 64,000 train + 7,200 val matched triples covering 400 m propagation, generators, speech/crowds, real urban streets, bikes/cars, and simultaneous noisy-area chaos.
3. `train_lr_world.py` — trains `LRNet v3` (71,586 params, <1 ms CPU) -> `runs/sky8v2/lr86_world/model/lr_net.pt`.
4. `extract_v85.py`, `world_scenes.py`, `stress_noisy_world.py`, and `rescore_lr_v86.py` — extracts paired 102-dim BPF features and exact `LRNet v3` scores across all train, validation, all 9 held-out test splits, and all 15 archived field recordings.
5. `train_v86.py` — fits the world-hardened non-negative linear Expert A and regularized steady GBDT Expert B, calibrates Noisy-OR + dual-timescale voting strictly on validation, verifies bit-for-bit live `RotorModel`/`Rule` parity across 39,960 test windows, and exports `runs/sky8v2/v86/bpf.json` and `results.json`.

## SkyEar 9.0 12-lakh domain-randomized 500 m engine

Under `training/runs/sky8v2/v9/`:

1. `domain_rand.py` — strictly source-disjoint physical domain-randomization generator (ISO 9613-1 up to 500 m, two-ray ground multipath, atmospheric turbulence, uncorrelated 1/f² wind gusts, per-plate EQ/gain jitter, heavy octocopters/quads/FPVs, generators, pitch-warped LibriSpeech speech/crowds, UrbanSound8K, ESC-50, vehicles, and bare `check_2[0:15s]`).
2. `train_lr_v9.py` — streams **400,000 unique never-repeated triples (1,200,000 = 12 lakh windows)** across 64 CPU workers into RTX PRO 6000 GPU to train 389K-parameter 1.0 Hz Residual SE `LRNet v4` (4 heads: `drone`, `gen`, `nuis`, `far500`) -> `runs/sky8v2/v9/lr_model/lr_net.pt`.
3. `scenes_500m.py` + `rescore_lr_v9.py` — builds the official 240-scene `range500` held-out test suite, 7–9 s `far500` train/val sequences, and `site` roadside train/val splits, and rescores all 5,680 existing paired groups + 15 archived recordings with `LRNet v4`.
4. `train_v9.py` — fits 135-dim (4.5 s causal rolling) Two-Expert Noisy-OR fusion across 3,720 train groups, calibrates strictly on 1,456 validation groups across 6 domains, verifies bit-for-bit live parity across 46,440 test windows (all 10 held-out test suites + 15 archived field recordings), and exports `runs/sky8v2/v9/bpf.json` and `results.json`.

## SkyEar v5 (9.5.0) 8,640-permutation math engine & private 12-lakh HF dataset

Under `training/runs/sky8v2/v9/`:

1. `app/drone_bank.py` — parametric 8,640-permutation multi-drone matched-filter mathematical engine (4 classes × 480 log-spaced fundamentals × 3 blade counts × 3 ISO 9613-1 range tilts × 2 rotor beat-widths + generator-peeled templates, 18 deterministic features, `~2.4 ms` CPU).
2. `extract_bank_v5.py` — extracts exact 18-dim permutation-bank features across all 6,896 paired groups (21 splits) + 15 official archived recordings (`replays_x120.npz`), upgrading `X` from 102 to 120 BPF+Bank features with verified `0.00e+00` bit-for-bit parity against `app/bpf.extract_window`.
3. `train_v5.py` — trains the 153-dim (4.5 s causal rolling) Two-Expert Noisy-OR verifier (`101` bank tree splits in Expert B, `bk_far` & `bk_peel` in Expert A), evaluates all 10 held-out test suites (`46,440` windows, `max_score_diff = 0.0`), runs full real-dataset evaluation across all **41 real archived multi-array field recordings** (15 official + 26 extended Nov–Dec sessions), and exports `runs/sky8v2/v5/bpf.json` and `results.json`.
4. `export_hf_v5.py` + `push_hf_v5.py` — exports de-identified 12-lakh recipes (`recipes_12lakh.parquet`, 400K triples = 1.2M windows), 18,000 1.0 Hz validation tensors (`val_18k_1hz_tensors.npz`), all 21 sequence splits (6,896 groups / 20,688 sequences), scripts, metrics, and `SHA256SUMS` to the private Hugging Face dataset **[Aditharavind/skyear-v5-12lakh-dataset](https://huggingface.co/datasets/Aditharavind/skyear-v5-12lakh-dataset)** (zero raw private audio).
