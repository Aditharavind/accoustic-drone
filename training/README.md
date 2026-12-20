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
