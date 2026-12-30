# SkyEar v5 (9.5.0) · 8,640-Permutation Multi-Drone Math Engine, 12-Lakh 500 m & Universal Noisy-World Detection

**Operating limit.** Built on **1,200,000 (12 lakh) unique physically domain-randomized windows** (private HF dataset: [Aditharavind/skyear-v5-12lakh-dataset](https://huggingface.co/datasets/Aditharavind/skyear-v5-12lakh-dataset)), a **parametric 8,640-permutation multi-drone matched-filter mathematical engine** (`app/drone_bank.py`), `1.0 Hz` Residual SE `LRNet v4`, and live **384-microphone steered narrowband beamforming** (`app/beam384.py`), **SkyEar v5** was evaluated across **1,720 strictly held-out simulated scenes** (10 suites including the official 240-scene **500 m** urban propagation benchmark, unseen LibriSpeech speech/crowds, unseen UrbanSound8K streets, bikes/cars/buses/trucks, simultaneous noisy chaos, diesel & unseen 25–60 Hz generators, and 400 m propagation) plus **41 real archived multi-array field recordings**. Across all 1,720 held-out scenes, **SkyEar v5 cuts overall false alerts by 78%** (`303 → 67 / 1,720`, **3.89%** vs 17.6%) while lifting faint detections **+86%** (`180 → 334`) and stronger detections **+64%** (`521 → 856`). On the official 240-scene **500 m** urban propagation benchmark, faint detections jump **9.0×** (`2 → 18`) and strong detections **2.47×** (`38 → 94`) while cutting false alerts **−72%** (`32 → 9`). **Physical 400–500 m on-site field flights and live crowded-street trials have not yet been recorded or verified on site.** Wind, terrain reflections, loud nearby generators, and close traffic can still mask faint flights or trigger occasional alerts. Across all 41 real archived multi-array sessions, SkyEar v5 stays **0 FP on 13 of 15 real backgrounds** (including 4/4 Dec 7 backgrounds and Dec 17 diesel generator `R001` `0/62`) and detects **22 of 26 real flights** (including 7/9 Dec 17 loud-generator flights), while staying conservative on `R009` (`0`, `max +0.034`), `R012` (`0`, `max −0.624`), `20261207_0004` (`0`, `max +1.790`), and showing occasional late alerts on `check_2` (`2/13`) and `20261206_bg_0001` (`13/370` at `108.5 s`). `SkyEar 8 Hybrid` remains available and logs in parallel on every run.

## Field controls

- Choose **SkyEar 8 BPF** for the **SkyEar v5** 8,640-permutation multi-drone math engine + 12-lakh 1.0 Hz `LRNet v4` + live 384-mic steered beamforming engine (recommended for all noisy sites and 400–500 m long-range trials).
- Choose **SkyEar 8 Hybrid** to keep the earlier default alarm behavior while logging SkyEar v5 decisions in parallel (`bpf_present`, `bpf_score`, `lr_drone_score`, `lr_gen_score`, `lr_nuis_score`, `lr_far_score`, `drone_bank_match`, `bpf_beams`, `bpf_beam_gain_db`, `bpf_tracks`).
- **SkyEar 8 Field**, **SkyEar 8 Traffic**, and original **SkyEar 8** remain available.
- Open **ARRAY LAYOUT** to configure plate centres, yaw, tilt, and roll (including quick **120° triangle** and **Forward sector (±45°)** presets). Save and restart capture after layout changes — both direction estimation and the live **384-mic steered beamformer** automatically use the saved geometry and air temperature.

Under **BPF TRACKS**, each line shows an estimated blade-pass pitch trajectory over the last two seconds (68–920 Hz covering heavy low-RPM octocopters through high-RPM FPV drones), along with the top **8,640-permutation bank match** (`class`, fundamental pitch `Hz`, blade count, range tilt profile, and bank score). Bars show relative harmonic strengths across orders 1–8. Never interpret two tracks as an aircraft count or use pitch curves or bank profiles to estimate distance.

| Indicator | Meaning |
|---|---|
| ALARM INPUT | `SkyEar 8 BPF` is controlling the alarm with SkyEar v5 two-expert + 8,640-permutation bank + 384-mic evidence. |
| MONITOR | Another preset controls the alarm; SkyEar v5 logs in parallel for comparison. |
| FALLBACK | BPF scoring timed out, failed integrity check, or lost clean audio; earlier detector retained. |
| No clear pattern | Neither display track met visual criteria; quiet 400–500 m drones can still trigger via 1.0 Hz / permutation bank / `LRNet v4` evidence. |

## Signal processing, 8,640-permutation bank, 384-mic beamforming & two-expert architecture

```mermaid
flowchart TD
  A0["Live 3 x 128 microphones (384 ch) + saved layout & air temperature"] --> B0["SteeredBeamformer (app/beam384.py): 25-beam hemisphere scan on 50-1600 Hz; replaces ch0 only if off-axis gain >= +2.5 dB"]
  B0 --> A["Three healthy plates (3 x 32000 x 9: steered/broadside ch0 + 8 raw mics)"]
  A --> B["0.5 Hz full-2s FFT & 3 x 1.0 s FFTs (ch0 & ch1..8)"]
  A --> C["4 Hz STFT moving-pitch DP tracker (68-920 Hz)"]
  B --> D["0.125 Hz sub-68 Hz stationary engine detector (15-67.9 Hz)"]
  D --> E["Selective stationary harmonic peeling (Pass 2 & peeled 0.5 Hz comb)"]
  B --> F["128-mic spatial coherence excess, line sharpness & inter-plate spread"]
  B --> PB["Parametric 8,640-Permutation Drone Bank (app/drone_bank.py, ~2.4 ms CPU): 4 classes x 3 blade counts x 3 ISO-9613 range tilts x 2 beat widths + generator-peeled templates"]
  B --> G["1.0 Hz tensors: hi_res[10,1536] + broad[6,768]"]
  C --> H["120 BPF + Bank descriptors + 0..2 display tracks + drone_bank_match"]
  E --> H
  F --> H
  PB --> H
  G --> I["LRNet v4 Residual SE-CNN (389K params, ~3 ms CPU): lr_drone, lr_gen, lr_nuis, lr_far"]
  J["Frozen Reference + Whine steady features (z17[0..7])"] --> K["Expert A: World-hardened non-negative steady linear scorer (W >= 0, incl. bk_far & bk_peel)"]
  H --> K
  J --> L["Expert B: Universal 500 m steady joint GBDT (153-dim w/ 4.5 s rolling context, 101 bank splits)"]
  H --> L
  I --> L
  K --> M["Calibrated Noisy-OR: max(s_A - 1.10, s_B - 1.90)"]
  L --> M
  M --> N["Causal confirmation rule (2-of-3 / 5-step long-range, resets on gaps/vetoes/timeouts)"]
  N --> O["Alert & paired JSONL log"]
```

### What's new in SkyEar v5 (9.5.0)

1. **Parametric 8,640-Permutation Multi-Drone Mathematical Engine (`app/drone_bank.py`, `~2.4 ms` CPU, zero extra FFTs):**
   - Evaluates **8,640 analytical drone acoustic hypotheses** directly on the 0.5 Hz full-window coherent spectrum, raw spectrum, spatial coherence excess, and generator-peeled spectrum:
     - **4 drone classes** across **480 log-spaced fundamentals** (`heavy` 42–95 Hz octocopters/agricultural rigs, `quad` 95–235 Hz consumer/enterprise quadcopters, `mini` 235–460 Hz compact/mini quads, `fpv` 460–940 Hz racing/high-RPM FPVs),
     - **3 blade counts** (`B ∈ {2, 3, 4}` with blade-pass harmonic ladders plus shaft-imbalance subharmonics `f/B`, `2f/B`, ...),
     - **3 ISO 9613-1 range-tilt profiles** (`near`, `mid`, `far500` emphasizing low-order harmonics that survive 400–500 m air absorption),
     - **2 rotor beat-widths** (`tight` hovering lock vs `spread` multi-rotor RPM differential sidebands) contrasted against single-shaft generator/motor pins.
   - Emits `18` deterministic physics features (`N_FEATURES = 120` in `app/bpf.py`, `153` joint features in `app/rotor_vote.py`), actively used by **101 tree splits** in Expert B plus `bk_far` (`+0.0574`) and `bk_peel` in Expert A, alongside live `drone_bank_match` telemetry in UI & JSONL logs.
2. **12-Lakh (1,200,000) Unique Physically Domain-Randomized `LRNet v4` (`app/lr_net.py`, `app/lr_net.pt`):**
   - Trained online across **400,000 unique never-repeated matched triples = 1,200,000 (12 lakh) unique windows** on Deeptech's RTX PRO 6000 GPU + 64 CPU workers with ISO 9613-1 propagation up to 500 m, two-ray ground multipath, atmospheric turbulence, uncorrelated 1/f² gusting wind, per-plate EQ/gain jitter, heavy octocopters/quads/FPVs, generators, pitch-warped speaker-disjoint LibriSpeech speech/crowds, fold-disjoint UrbanSound8K street audio, ESC-50, overlapping bikes/scooters/autos/cars/buses/trucks, and bare `check_2[0:15s]` roadside captures.
   - De-identified 12-lakh dataset exported and published to the new private Hugging Face repo: **[Aditharavind/skyear-v5-12lakh-dataset](https://huggingface.co/datasets/Aditharavind/skyear-v5-12lakh-dataset)** (all 400K/12-lakh recipes, 18,000 1.0 Hz validation tensors, all 21 sequence splits covering 6,896 matched groups / 20,688 sequences, training scripts, SHA-256 manifest, zero raw private audio).
   - `389,359`-parameter (~1.6 MB, **`~3 ms` laptop CPU**) Residual SE-1D CNN on `1.0 Hz [10, 1536]` tensors (`ch 8` narrowband sharpness, `ch 9` inter-plate far-field spread), 216-pitch 1.0 Hz comb, 108-pitch 8 Hz FPV comb (up to 928 Hz), and 4 multi-task heads (`lr_drone`, `lr_gen`, `lr_nuis`, `lr_far`).
3. **Live 384-Microphone Steered Narrowband Beamformer (`app/beam384.py`):**
   - Scans a 25-direction hemisphere grid across all 384 live microphones on `50–1,600 Hz @ 0.5 Hz` using the saved array geometry and air temperature. Replaces `ch0` with ONE exact time-domain 128-mic delay-and-sum waveform **only** when an off-axis beam beats broadside by `>= +2.5 dB` coherent narrowband SNR (`0/3` false switches on pure noise, `+5.6 to +6.4 dB` off-axis SNR gain at −22 dB 500 m).
4. **4.5-Second Causal Joint Verifier (`app/rotor_vote.py`, `app/bpf.json`):**
   - `153` joint features combining `120` BPF + 8,640-permutation bank descriptors, `4` `LRNet v4` heads, frozen Reference/Whine features, and 9-hop (4.5 s) bounded causal rolling context. Selected strictly on 1,456 validation groups (`offset_a = 1.10`, `offset_b = 1.90`, `fast_threshold = 0.0`, `slow_threshold = -0.15`, `slow_floor = -0.5`, `slow_k = 5`). Median laptop CPU latency: **40.0 ms BPF + Bank + LRNet v4 / 60.8 ms total** (well within the 500 ms real-time budget).

## Held-out evaluation results (all 10 suites, 1,720 matched groups)

All hyperparameters and thresholds were selected strictly on 1,456 validation groups (`hybrid/val`, `field400/val`, `field400/generator`, `world/val`, `far500/val`, `site/val`) and evaluated once on all 10 held-out test splits with bit-for-bit live `RotorModel`/`Rule` parity verified across **46,440 test windows** (`max_score_diff = 0.0`). Format: `control false alerts / faint credited hits / stronger credited hits`.

| Held-out test suite | SkyEar 8 Ref | SkyEar 8 Hybrid | v8.6 Universal | **SkyEar v5** | Change vs Hybrid |
|---|---:|---:|---:|---:|---|
| Mixed urban (`hybrid/test`, 480) | 63 / 39 / 168 | 64 / 48 / 194 | 25 / 104 / 270 | **21 / 117 / 275** | **FP −67%**, weak **2.44×**, strong +42% |
| People talking & crowds (`speech_crowd`, 100) | 19 / 22 / 40 | 27 / 28 / 36 | 6 / 19 / 41 | **2 / 29 / 57** | **FP −93%** (`2%`), strong **+58%** |
| Real urban street (`urban_real`, 100) | 10 / 11 / 36 | 12 / 13 / 37 | 5 / 21 / 36 | **4 / 21 / 47** | **FP −67%**, weak **+62%**, strong +27% |
| Bikes, scooters & cars (`bikes_cars`, 100) | 14 / 7 / 30 | 16 / 12 / 38 | 5 / 17 / 42 | **5 / 19 / 51** | **FP −69%**, weak **+58%**, strong +34% |
| Simultaneous noisy chaos (`noisy_chaos`, 100) | 26 / 8 / 27 | 36 / 11 / 22 | 9 / 11 / 38 | **9 / 16 / 45** | **FP −75%**, weak +45%, strong **2.05×** |
| 400 m propagation (`field400/range400`, 240) | 29 / 7 / 36 | 30 / 9 / 49 | 14 / 11 / 89 | **4 / 28 / 99** | **FP −87%** (`1.7%`), weak **3.11×**, strong **2.02×** |
| Generator (`confirm/generator`, 120) | 44 / 25 / 45 | 49 / 33 / 48 | 1 / 38 / 79 | **5 / 52 / 89** | **FP −90%**, weak **+58%**, strong **+85%** |
| 400 m confirm (`confirm/range400`, 120) | 17 / 4 / 19 | 17 / 4 / 24 | 5 / 8 / 57 | **2 / 6 / 43** | **FP −88%** (`1.7%`), weak +50%, strong +79% |
| Unseen generators (`stress/unseen_gen`, 120) | 17 / 14 / 32 | 20 / 20 / 35 | 4 / 30 / 54 | **6 / 28 / 56** | **FP −70%**, weak +40%, strong **+60%** |
| **Official 500 m urban (`range500`, 240)** | 30 / 2 / 34 | 32 / 2 / 38 | — | **9 / 18 / 94** | **FP −72%**, **faint 9.00×**, **strong 2.47×** |
| **1,480 shared scenes (vs v8.6)** | 239 / 137 / 433 | 271 / 178 / 483 | 74 / 259 / 706 | **58 / 316 / 762** | **Beats v8.6 on FP (−22%), wk (+22%), st (+8%)** |
| **TOTAL (all 1,720 held-out scenes)** | **269 / 139 / 467** | **303 / 180 / 521** | — | **67 / 334 / 856** | **FP −78% (3.89% vs 17.6%), wk +86%, st +64%** |

### Official 500 m urban breakdown (`range500`, 24 scenes per environment: Hybrid → SkyEar v5)

| Environment @ 500 m | Hybrid (`FP / faint / strong`) | **SkyEar v5 (`FP / faint / strong`)** |
|---|---:|---:|
| Motorcycle | 2 / 0 / 7 | **0 / 2 / 15** |
| Bus | 4 / 0 / 1 | **0 / 2 / 13** |
| Construction | 0 / 0 / 0 | **0 / 0 / 3** |
| Scooter | 5 / 0 / 5 | **1 / 1 / 12** |
| Auto-rickshaw | 2 / 2 / 9 | **1 / 2 / 11** |
| Truck | 5 / 0 / 6 | **1 / 3 / 11** |
| Phone music | 2 / 0 / 2 | **1 / 3 / 10** |
| Mixed street | 5 / 0 / 3 | **1 / 3 / 10** |
| Car | 3 / 0 / 2 | **1 / 1 / 4** |
| Ambient | 4 / 0 / 3 | **3 / 1 / 5** |

## Full real-dataset benchmark (41 archived multi-array field recordings)

Evaluated end-to-end across **every real archived 3-plate recording** on the training server (**15 official held-out sessions + 26 extended Nov–Dec multi-array sessions**). Overall: **13/15 real backgrounds stay at 0 false alerts** and **22/26 real flights are detected** (including **7/9 Dec 17 flights over a loud on-site diesel generator**).

### 15 official held-out field recordings

- **Dec 7 real backgrounds (4/4): 0 false alerts** (`0001..0004` all `0`, max scores `−1.906` to `−0.607`).
- **Dec 17 real diesel generator background (`R001`, 62 windows): 0 false alerts** (`0/62`, `max = −0.930`).
- **Dec 18 `check_2` roadside tail (`22–30 s`, 13 windows):** `2/13` (`first 4.0 s`, `max = +1.397`; improved from `5/13` in v8.6; original 6-model reference was `55/57`).
- **Dec 7 real flights:** `0001` **129/130 hits @ 2.5 s** (Hybrid 128 @ 3.0 s), `0003` **9/135 hits @ 7.5 s** (Hybrid 22 @ 39.5 s — **32.0 s faster**), `0004` `0` (`max = +1.790`), `0002` `0` (`max = −0.982`).
- **Dec 17 real flights over loud on-site diesel generator:** `R004` **21/121 hits @ 6.5 s**, `R008` **6/125 hits @ 32.5 s**, `R010` **28/39 hits @ 6.0 s** (`R009` `0`, `max = +0.034`; `R012` `0`, `max = −0.624`; Hybrid detects both and logs in parallel).

### 26 extended real multi-array recordings (Nov 11 – Dec 17)

| Real session group | Split | SkyEar v5 results (hits / windows, first alert, top permutation-bank class) |
|---|---|---|
| Dec 17 loud-generator flights (`R002`, `R003`, `R005`, `R011`) | `dec17_real` | `R002` **115/118 @ 3.0 s (`heavy`)**, `R003` **96/120 @ 2.5 s (`heavy`)**, `R005` **69/119 @ 5.0 s (`heavy`)**, `R011` **137/343 @ 2.5 s (`heavy`)** |
| Nov 11 held-out flights (`0010`, `0011`) | `val_or_heldout` | `0010` **66/67 @ 2.5 s (`heavy`)**, `0011` **43/52 @ 2.5 s (`mini`)** |
| Dec 6 held-out flight (`0001`) | `val_or_heldout` | `0001` **144/147 @ 2.5 s (`quad`)** |
| Nov 11 (`0002..0009`) & Dec 5 (`0001..0002`) flights | `train_pool` | **10/10 detected** (`55–94` hits, first `2.5–13.5 s`, bank matches `quad`/`mini`/`heavy`) |
| Dec 4 (`0001..0002`) & Dec 5 (`0001..0006`) real backgrounds | `val_or_heldout` / `train_pool` | **8/8 at 0 false alerts** (`0/239` to `0/592`, max scores `−3.279` to `−0.161`) |
| Dec 6 real background (`0001_bg_frontyard_190328`) | `val_or_heldout` | `13/370` late alerts starting at `108.5 s` (`max = +0.877`, bank `mini`) |

See [bpf_results.json](bpf_results.json) for full machine-readable metrics and SHA-256 digests (`app/bpf.json`: `4d937732d5bcf32755551b6f6fd85f16b51732c8d39281f1d0794836a3b695cf`, `app/lr_net.pt`: `43839ec58a5d3e527464dfea4a55d4fa6eef9bcdb6e8c1152d4ca9b17b752f6b`). Use `python training/score_field_log.py path/to/live_skyear8_session.jsonl` to score marked field runs.
