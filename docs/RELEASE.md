# SkyEar v5 (9.5.0) · 8,640-Permutation Drone Math Engine, 12-Lakh 500 m & Universal Noisy-World Detection

Each offline package (`windows_v5.zip`, `ubuntu_v5.tar.gz`, `jetson_v5.tar.gz`) includes all models, offline CPU runtime, local browser UI, 8,640-permutation multi-drone math engine, live 384-mic steered beamforming, array layout editor, and automated self-tests. No internet connection, cloud login, or model download is required.

- **Windows x64 (`windows_v5.zip`)** — Extract the complete ZIP to a fresh writable folder. Run `Check_model.bat` and then `SkyEar360.bat`.
- **Ubuntu x86-64 (`ubuntu_v5.tar.gz`) or Jetson ARM64 (`jetson_v5.tar.gz`)** — Extract the matching tar.gz. Enter `SkyEar360`, run `bash check_model.sh`, then `bash run_ui.sh`. On-device Jetson timing should be verified locally.

## What's new in SkyEar v5 (9.5.0)

- **Parametric 8,640-Permutation Multi-Drone Mathematical Engine (`app/drone_bank.py`):** Evaluates **8,640 physical drone hypotheses** in **`~2.4 ms`** CPU (zero extra FFTs): 4 drone classes (`heavy 42–95 Hz`, `quad 95–235 Hz`, `mini 235–460 Hz`, `fpv 460–940 Hz`) × 3 blade counts (`B ∈ {2, 3, 4}` + shaft-imbalance subharmonics) × 3 ISO 9613-1 range-tilt profiles (`near`, `mid`, `far500`) × 2 rotor beat-widths, plus generator-peeled templates and multi-rotor sideband beating vs single-shaft pins. Emits 18 deterministic physics features (`101` tree splits in Expert B + `bk_far` weight `+0.0574` in Expert A) and live `drone_bank_match` telemetry in UI & JSONL logs.
- **12-Lakh (1,200,000) Physically Domain-Randomized `LRNet v4` (`app/lr_net.py`, `app/lr_net.pt`) + Private HF Dataset:** Trained online across **400,000 unique never-repeated triples = 1,200,000 (12 lakh) windows** and exported to **[Aditharavind/skyear-v5-12lakh-dataset](https://huggingface.co/datasets/Aditharavind/skyear-v5-12lakh-dataset)**. `389,359`-parameter (~1.6 MB, **`~3 ms` laptop CPU**) Residual SE-1D network operating at native **1.0 Hz resolution (`[10, 1536]`)** with narrowband line-sharpness & inter-plate far-field spread channels, a 216-pitch 1.0 Hz comb, a 108-pitch 8 Hz FPV comb (up to 928 Hz), and 4 multi-task heads (`drone`, `generator`, `nuisance`, `far500`).
- **Live 384-Microphone Steered Narrowband Beamformer (`app/beam384.py`):** Scans a 25-direction hemisphere grid across all 384 live microphones on `50–1,600 Hz @ 0.5 Hz` using the saved array layout and air temperature, recovering `+5 to +10 dB` coherent array gain for off-axis 400–500 m arrivals with zero false-alarm inflation on pure noise.
- **Verified Across All 10 Held-Out Test Suites (`1,720` scenes, `46,440` windows, `max_score_diff = 0.0`):** Cuts overall false alerts by **78%** vs Hybrid (`303 → 67 / 1,720`, **3.89%** vs 17.6%) while lifting faint detections **+86%** (`180 → 334`) and stronger detections **+64%** (`521 → 856`):
  - **Official 500 m urban (`range500`, 240):** FP `32 → 9` (**−72%**), **faint `2 → 18` (9.0×!)**, **strong `38 → 94` (2.47×!)** (`0/24` FP on motorcycle, bus, and construction).
  - **400 m propagation (`field400/range400`, 240):** FP `30 → 4` (**−87%**, 1.7%), faint `9 → 28` (**3.11×**), strong `49 → 99` (**2.02×**).
  - **People talking & crowds (`speech_crowd`, 100):** FP `27 → 2` (**−93%**, 2.0%), faint `28 → 29`, strong `36 → 57` (**+58%**).
  - **Real urban street (`urban_real`, 100):** FP `12 → 4` (**−67%**), faint `13 → 21` (**+62%**), strong `37 → 47` (+27%).
  - **Bikes, scooters & cars (`bikes_cars`, 100):** FP `16 → 5` (**−69%**), faint `12 → 19` (**+58%**), strong `38 → 51` (+34%).
  - **Simultaneous noisy chaos (`noisy_chaos`, 100):** FP `36 → 9` (**−75%**), faint `11 → 16`, strong `22 → 45` (**2.05×**).
  - **Mixed urban (`hybrid/test`, 480):** FP `64 → 21` (**−67%**), faint `48 → 117` (**2.44×**), strong `194 → 275` (+42%).
  - **Generator (`confirm/generator`, 120) & Unseen 25–60 Hz (`stress/unseen_gen`, 120):** FP `49 → 5` (**−90%**, strong `48 → 89`) and `20 → 6` (**−70%**, strong `35 → 56`).
- **Full Real-Dataset Evaluation (41 Real Multi-Array Field Recordings):** **13/15 real backgrounds stay at 0 FP** (4/4 Dec 7 backgrounds, Dec 17 diesel generator `R001` `0/62`, 8/8 Dec 4–5 backgrounds) and **22/26 real flights are detected** (including **7/9 Dec 17 loud-generator flights** and all held-out Nov 11 / Dec 6 flights; Dec 7 `0003` detected **32.0 s faster** than Hybrid).
- **4.5-Second Causal Joint Verifier (`app/rotor_vote.py`, `app/bpf.json`):** `153` joint features combining 120 BPF + permutation-bank descriptors, 4 `LRNet v4` heads, frozen Reference/Whine scores, and 9-hop (4.5 s) bounded causal rolling context. Laptop CPU median: **40.0 ms BPF+Bank+LRNet / 60.8 ms total** (budget: 500 ms).
- **Array Layout Presets (`app/array_layout.py`):** Custom `(x, forward, height, yaw, tilt, roll)` geometry plus one-click **120° triangle** and **Forward sector (±45°)** presets driving both direction estimation and the live 384-mic steered beamformer.

## Field operation & limits

- Select **SkyEar 8 BPF** for the SkyEar v5 engine across noisy field sites and 400–500 m range trials, or keep **SkyEar 8 Hybrid** as the comparison baseline (both log simultaneously in every JSONL session).
- **Physical 400–500 m range and live crowded-street flights still require on-site physical verification.** Loud nearby generators, wind, and close traffic can still mask faint flights (`R009` `0`, `R012` `0`, `20261207_0004` `0`) or cause occasional alerts (`check_2` tail `2/13`, `20261206_bg_0001` `13/370` at `108.5 s`). Independent confirmation is required.

See [docs/BPF.md](BPF.md) and [docs/bpf_results.json](bpf_results.json) for full benchmarks, checksums, and all 41 real archived field-recording results.
