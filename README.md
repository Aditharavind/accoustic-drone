# SkyEar v5 (9.5.0) · 8,640-Permutation Drone Math Engine, 12-Lakh 500 m & Universal Noisy-World Detection

Acoustic detection of one or more drones with three 128-microphone plates. The display reports drone presence, audio health, top matched drone-permutation hypothesis, and the direction of the dominant harmonic sound. It does not identify a specific aircraft make, estimate how many are present, or measure range.

**This is a supervised field-trial build.** Combining a **parametric 8,640-permutation multi-drone math engine** (`app/drone_bank.py`), **1,200,000 (12 lakh) unique physically domain-randomized windows** (private HF dataset: [Aditharavind/skyear-v5-12lakh-dataset](https://huggingface.co/datasets/Aditharavind/skyear-v5-12lakh-dataset)), 1.0 Hz `LRNet v4`, and live 384-mic steered beamforming, **SkyEar v5** cuts overall false alerts by **78%** across 1,720 strictly held-out scenes (`303 → 67`, **3.89%** vs 17.6%) while lifting faint detections **+86%** and strong detections **+64%** — including **9.0× faint** (`2 → 18`) and **2.47× strong** (`38 → 94`) at **500 m** (`range500`, 240 scenes, FP `32 → 9`). Across **41 real archived multi-array recordings**, SkyEar v5 stays at **0 FP on 13/15 real backgrounds** and detects **22/26 real flights**. Quiet flights can still be missed and **physical 400–500 m and crowded-street field validation remains required**.

[Full architecture and data generation](#end-to-end-architecture) · [Measured results](#measurements) · [SkyEar v5 500 m & Permutation Bank report](docs/BPF.md) · [Reproduction](#reproduce-the-work)

## Install locally

Each archive includes the model weights, CPU runtime, browser UI, temperature control and two synthetic self-tests. No model download or SSH connection is required during use. The links require access to this private repository.

| Device | Package | Start |
| --- | --- | --- |
| Windows x64 | [Windows ZIP](https://github.com/Aditharavind/accoustic-drone/releases/download/v8.4.0/SkyEar8_Hybrid_Windows_x64.zip) | Extract All, run `Check_model.bat`, then `SkyEar360.bat` |
| Ubuntu x86-64 | [Ubuntu archive](https://github.com/Aditharavind/accoustic-drone/releases/download/v8.4.0/SkyEar8_Hybrid_Ubuntu_x86_64.tar.gz) | Extract, run `bash check_model.sh`, then `bash run_ui.sh` |
| Jetson ARM64 | [Jetson archive](https://github.com/Aditharavind/accoustic-drone/releases/download/v8.4.0/SkyEar8_Hybrid_Jetson_ARM64.tar.gz) | Same Linux commands. CPU inference, intended for Ubuntu 22.04 or newer. Verify on-device speed. |

[Release and checksums](https://github.com/Aditharavind/accoustic-drone/releases/tag/v8.4.0) · [Windows instructions](app/README_WINDOWS.txt) · [Linux instructions](app/README_LINUX.md) · [Model weights](https://huggingface.co/Aditharavind/SkyEar8/tree/main/v8.4.0) · [Feature dataset](https://huggingface.co/datasets/Aditharavind/skyear360-drone-dataset)

## SkyEar v5 (9.5.0) · 8,640-Permutation Math Engine, 12-Lakh 500 m & Universal Engine

Use **SkyEar 8 BPF** for the **SkyEar v5** engine (`windows_v5.zip`, `ubuntu_v5.tar.gz`, `jetson_v5.tar.gz`): parametric 8,640-permutation multi-drone math engine (`app/drone_bank.py`), live 384-mic steered narrowband beamformer (`app/beam384.py`), 1.0 Hz `[10, 1536]` coherent/sharpness/spread tensors, 0.125 Hz sub-68 Hz generator peeling, 68–920 Hz FPV tracking, 389K-param Residual SE `LRNet v4` trained on 1,200,000 unique domain-randomized windows ([Aditharavind/skyear-v5-12lakh-dataset](https://huggingface.co/datasets/Aditharavind/skyear-v5-12lakh-dataset)), and 4.5 s causal Noisy-OR voting (`153` joint features). See [docs/BPF.md](docs/BPF.md) and [docs/bpf_results.json](docs/bpf_results.json) for all 10 held-out test splits, 500 m breakdown, and all **41 real archived field-recording replays**.

| Held-out benchmark (`FP / faint / strong`) | SkyEar 8 Ref | SkyEar 8 Hybrid | v8.6 Universal | **SkyEar v5** |
|---|---:|---:|---:|---:|
| Mixed urban (`hybrid/test`, 480) | 63 / 39 / 168 | 64 / 48 / 194 | 25 / 104 / 270 | **21 / 117 / 275** |
| People talking & crowds (`speech_crowd`, 100) | 19 / 22 / 40 | 27 / 28 / 36 | 6 / 19 / 41 | **2 / 29 / 57** |
| Real urban street (`urban_real`, 100) | 10 / 11 / 36 | 12 / 13 / 37 | 5 / 21 / 36 | **4 / 21 / 47** |
| Bikes, scooters & cars (`bikes_cars`, 100) | 14 / 7 / 30 | 16 / 12 / 38 | 5 / 17 / 42 | **5 / 19 / 51** |
| Simultaneous noisy chaos (`noisy_chaos`, 100) | 26 / 8 / 27 | 36 / 11 / 22 | 9 / 11 / 38 | **9 / 16 / 45** |
| 400 m propagation (`field400/range400`, 240) | 29 / 7 / 36 | 30 / 9 / 49 | 14 / 11 / 89 | **4 / 28 / 99** |
| Generator (`confirm/generator`, 120) | 44 / 25 / 45 | 49 / 33 / 48 | 1 / 38 / 79 | **5 / 52 / 89** |
| 400 m confirm (`confirm/range400`, 120) | 17 / 4 / 19 | 17 / 4 / 24 | 5 / 8 / 57 | **2 / 6 / 43** |
| Unseen generators (`stress/unseen_gen`, 120) | 17 / 14 / 32 | 20 / 20 / 35 | 4 / 30 / 54 | **6 / 28 / 56** |
| **Official 500 m urban (`range500`, 240)** | 30 / 2 / 34 | 32 / 2 / 38 | — | **9 / 18 / 94** |
| **TOTAL (1,720 held-out scenes)** | **269 / 139 / 467** | **303 / 180 / 521** | — | **67 / 334 / 856** |

## Previous Field trial

The [new architecture, array setup and matched results](docs/FIELD_TRIAL.md) cover the 6,720 additional sequences, including the fresh generator and simulated 400 m comparisons. Hybrid stays the default. Field logs a paired comparison and can suppress weak alerts. Both models missed many faint examples and still alerted on generator mixtures.

## First run

1. Open the extracted `SkyEar360` folder. Run the check first. Leave the launcher open. The app uses [a local browser window](http://127.0.0.1:7864). Audio and model inference stay on the device.
2. In **Replay a sample**, try **Rotor demo** to check presence and **Angle check** to see 060° azimuth and +20° elevation. The rotor demo has reduced channel data and gives no direction. Stop the replay before changing sources.
3. Open **ARRAY LAYOUT**. Enter plate centres in metres and yaw, tilt and roll in degrees. Preview and **Save for next run**. Restart capture after any layout change. Check against a known sound on site.
4. Connect A8, B2 and C9 to Ethernet and close other receivers. See the platform instructions for static addresses. Choose **Live arrays** and **All active**. Enter the air temperature measured near the array. Use **Apply °C** to update it while live.
5. Press **Start**. Wait for **LIVE**, **3/3** and **OK**. An unavailable signal means no valid decision. Verify a known direction and a quiet background first. Compare supervised flight passes and matched traffic-only periods. Use **Mark current scene** for verified conditions and distances. Mark uncertain intervals as unknown.

## Choosing a preset

- **SkyEar 8 Hybrid** is the default. It keeps reference detections and can add a confirmed alert from learned evidence over time. The whine field alone is insufficient to identify a drone.
- **SkyEar 8 BPF** uses the **SkyEar v5 (9.5.0)** 8,640-permutation multi-drone math engine + 12-lakh domain-randomized 1.0 Hz `LRNet v4` + live 384-mic steered beamforming engine (speech, crowds, urban streets, vehicles, generators, and 400–500 m range). Recommended for all field sites and long-range trials. Both Hybrid and BPF log both decisions for comparison.
- **SkyEar 8 Field** combines the original Hybrid score with a new boosted classifier. It is experimental. Both Field and Hybrid write both decisions to the same local log.
- **SkyEar 8 Traffic** checks for extra acoustic support on noisy roads. It reduced nuisance alerts in the simulated challenge but also delayed some real signals.
- **SkyEar 8** is the original eight-network reference used in the December array trials. It remains available for comparison with the same geometry, UI and manual temperature.

## Measurements

[Traffic delay investigation](docs/DETECTION_DELAY.md) explains the 21-second replay delay and a tested one-second bypass, including its increased false alerts.

Each row used the same 480 simulated backgrounds and matched mixtures of 24 recorded drone events with traffic, construction, phone music and outdoor noise. A positive counts only when the matched background did not alert. The same recordings appear under multiple conditions.

| Preset | False-alert scenes | Detections at −10 dB | Detections at 0 dB |
| --- | ---: | ---: | ---: |
| Original SkyEar 8 | 63/480 | 39/480 | 168/480 |
| Hybrid | 64/480 | 48/480 | 194/480 |
| Traffic | 55/480 | 54/480 | 199/480 |

On nine archived drone-labelled sessions, all three versions alerted at least once on eight. Traffic delayed one recording's first alert from 39.5 to 60.5 seconds. On a 240-scene atmospheric propagation check at 500 m, the default received credit on 2 scenes with the lower assumed source level and 38 at the higher level, with 32 background alerts. See the [architecture and evaluation](docs/ARCHITECTURE.md) for assumptions, tradeoffs and audit files.

## End-to-end architecture

SkyEar 8 Hybrid combines recorded sound, procedural acoustic simulation, an existing detector ensemble and newly trained whine and temporal fusion models. The original Hybrid stages below remain in v8.3.0. The [Field extension](docs/FIELD_TRIAL.md) covers the new data and tree-based fusion. Training and generation run separately from the application. The field application contains the resulting weights and runs locally on CPU.

[Data generation](#how-we-generated-the-data) · [Dataset sizes](#dataset-layout-and-splits) · [Training](#how-we-trained-the-models) · [Live inference](#live-detection-and-direction) · [Reproduction](#reproduce-the-work)

```mermaid
flowchart TD
    A["Recorded array backgrounds and drone audio"] --> C["Assign source recordings and noise folds to splits"]
    B["ESC-50 environmental audio"] --> C
    C --> D["Render matched acoustic scenes"]
    E["Procedural rotors, vehicles, machinery and phone playback"] --> D
    F["Temperature, humidity, propagation, reflections and source variation"] --> D
    D --> G["Background / faint drone / louder drone"]
    G --> H["Two-second spectral features"]
    H --> I["Train and validate whine CNN"]
    D --> J["Separate five- or seven-second matched sequences"]
    I --> K["Frozen component inference"]
    L["Previously trained SkyEar 8 reference and change networks"] --> K
    J --> K
    K --> M["Train temporal fusion and calibrate votes"]
    M --> N["Matched-scene tests, ablations and recorded-session replay"]
    N --> O["Package models, runtime and local UI"]
    H --> P["Private Hugging Face feature export"]
    K --> P
    O --> Q["Windows / Ubuntu / Jetson CPU"]
```

### How we generated the data

**1. Assemble source audio and allocate splits.** The generators read recordings from the three array plates, cached field backgrounds, recorded drone events and an ESC-50 noise bank. Procedural audio supplies additional rotor, engine, machinery and phone sounds. The spectral generation scripts assign background recordings, recorded drone IDs and environmental-noise folds to training, validation or test before rendering mixtures. They assert that these source lists do not overlap across those splits. Random seeds make the generated scenes reproducible.

The initial and harder spectral generators use different background days and ESC-50 folds 1–3 for training, 4 for validation and 5 for test. The harder set also uses a separate traffic recording as its test background. The extra motor set adds training examples over a generator recording. Source splitting applies to these generation stages. Some recordings and the public drone pool were reused in earlier development and later sequence experiments, so the final evaluation is a development benchmark. See [evaluation scope](docs/ARCHITECTURE.md#experiments-and-limitations).

**2. Build the background.** Start with a recorded ambient segment, then add selected interfering sources. Every matched group retains the same background across its three variants.

| Source family | Variations in the generator |
| --- | --- |
| Road traffic | Auto-rickshaw, motorcycle, scooter, car, truck and bus, with changing engine rate, throttle, harmonic content and motion envelopes |
| Construction and machinery | Procedural machinery, stationary motors and generator backgrounds, with mechanical tones and transient components |
| Phone playback | Generated melodies, chords, ringing, dance-like rhythms and percussion, with small-speaker filtering and saturation |
| Environment | Recorded environmental clips, outdoor backgrounds and low-frequency wind |
| Combined interference | Mixtures of road, phone, machinery and ambient sources at varied levels |

Phone melodies are generated procedurally. The dataset also contains recorded environmental audio. Each nuisance type can occur in both the negative and positive variants, so hearing a vehicle or melody alone cannot supply the intended drone label.

**3. Render drone sources.** Mix one, two or three sources using recorded drone segments or procedural rotor sound. Rotor synthesis varies tuning, blade-passage frequency, harmonic structure and modulation. Source envelopes include gradual entry or exit. Positive labels indicate that at least one drone source was inserted. The model is trained for binary presence and does not learn a drone count from these labels.

**4. Apply acoustic variation.** Spectral scenes span 10–50 °C and 15–95% relative humidity. Rendering applies frequency-dependent atmospheric attenuation, temperature-dependent propagation delays, an early reflection and plate-to-plate gain variation. The sequence generator additionally varies the spatial rendering and generates streams for the reference detector's per-plate features.

| Variable | Role in generation | Interpretation |
| --- | --- | --- |
| Temperature | Sound speed and frequency-dependent propagation | Covers the requested cold-to-hot scenarios, including 10 and 45 °C |
| Relative humidity | Atmospheric absorption | A sampled simulation input |
| Propagation path | Frequency-dependent attenuation, with paths reaching 500 m | A recipe parameter, without a measured field-range guarantee |
| Signal-to-noise ratio, or SNR | Controls source strength relative to the matched background | Allows a faint and a louder variant of the same scene |
| Reflection, delay and gain | Varies the sound received by different plates | Approximates some site and array variability |
| Source count and tuning | Changes rotor mixtures and spectral patterns | Supports presence training across multiple acoustic signatures |

For the whine dataset, source and background levels are normalized and then mixed at a selected SNR. Distance shapes the spectrum before that level adjustment. The chronological fusion scenes also set a final SNR after rendering. These examples teach acoustic variation at controlled audibility. The separate [500 m challenge](training/runs/sky8v2/range_check.py) assumes a source level at 10 m and applies propagation to 500 m without restoring the final SNR. Its results appear in [the range report](docs/range.json).

**5. Create matched labels.** A group contains the following three variants, with shared nuisance audio and a common final gain to control clipping.

```mermaid
flowchart LR
    B["Recorded background + nuisance sounds"] --> N["Background only, label 0"]
    B --> W["Same background + faint rotor mixture, label 1"]
    B --> S["Same background + louder rotor mixture, label 1"]
    R["One to three recorded or procedural rotor sources"] --> W
    R --> S
    N --> G["Keep all three variants in the same split"]
    W --> G
    S --> G
```

The two-second spectral generators choose faint SNRs from −18 to −7 dB and louder SNRs from −5 to +8 dB. In chronological fusion training, these intervals are −18 to −6 dB and −5 to +6 dB. Fusion validation and test use fixed −10 and 0 dB levels for comparison.

### Dataset layout and splits

The earlier `million/` collection remains in the [private Hugging Face dataset](https://huggingface.co/datasets/Aditharavind/skyear360-drone-dataset). The following tables count the additions for the whine and fusion stages. Feature windows and rendered scenes share source material, so their counts do not represent independent flights.

| Spectral generation stage | Training groups | Validation groups | Test groups | Purpose |
| --- | ---: | ---: | ---: | --- |
| Initial scenes | 19,200 | 1,920 | 1,920 | Broad rotor, weather and interference coverage |
| Harder scenes | 9,600 | 1,280 | 1,280 | Added mechanical interference and changed nuisance conditions |
| Extra motor scenes | 3,200 | 0 | 0 | Training over generator noise |
| **Total groups** | **32,000** | **3,200** | **3,200** | **38,400 matched triplets** |
| **Total labelled examples** | **96,000** | **9,600** | **9,600** | **115,200 examples** |

Each source shard contains 80 groups. The exporter combines up to eight source shards per file into **60 NPZ files** under `sky8v2/`. Each group has shape `[3 variants, 6 features, 896 frequency bins]`, stored as float16. The six feature channels describe relative spectrum, narrow and broad spectral contrast, tonal persistence, temporal variability and spectral change. Extraction uses two seconds at 16 kHz, 4,000-sample Hann frames and 2,000-sample frame steps. The same [feature extractor](app/whine_features.py) runs during training and inference.

The [spectral audit](docs/full_audit.json) checks counts, seeds and temperature/nuisance balance. The training set includes 9,634 groups with multiple rotor sources and 12,860 with phone audio. The export strips recording identities and retains selected recipe metadata. Original source identity cannot be independently recovered from those exported attributes.

| Chronological fusion dataset | Training | Calibration | Test | Total |
| --- | ---: | ---: | ---: | ---: |
| Matched scene groups | 1,200 | 400 | 480 | **2,080** |
| Three variants per group | 3,600 | 1,200 | 1,440 | **6,240 sequences** |

These scenes last five seconds with immediate entry or seven seconds with entry at three seconds. Two-second windows advance by 0.5 seconds, producing seven or eleven updates. The export stores one NPZ file per split under `hybrid/`, with `z` shaped `[groups, 3 variants, 11 steps, 21 columns]`. Short scenes have zero padding. Four columns contain time, input health, traffic veto and reference alert. The remaining 17 are fusion inputs. The loader removes padding before training.

Both exports include SHA-256 manifests. [Pinned dataset revision 83f4992](https://huggingface.co/datasets/Aditharavind/skyear360-drone-dataset/tree/83f4992357917b74bb9ff120908fdcdaebeea739) contains both additions. The [restoration script](training/restore_features.py) checks the hashes before rebuilding the training layout.

### How we trained the models

```mermaid
flowchart TD
    A["Earlier compact features and recorded array windows"] --> B["Physics-aware MLP and feature transformer training"]
    B --> C["Frozen SkyEar 8 reference ensemble"]
    D["115,200 matched spectral examples"] --> E["Whine CNN training"]
    E --> F["Validation checkpoint and threshold selection"]
    C --> G["Run frozen components on chronological scenes"]
    F --> G
    H["Two existing spectral change CNNs"] --> G
    G --> I["17 acoustic features per update"]
    I --> J["Train regularized linear fusion on training scenes"]
    J --> K["Select threshold and repeated votes on calibration scenes"]
    K --> L["Select optional Traffic support threshold"]
    L --> M["Test scenes, whine ablation and field replay"]
    M --> N["Export weights, coefficients and configuration"]
```

**Reference ensemble.** The original eight networks comprise a feature MLP, a feature transformer, three road-noise heads, two fine-spectral CNNs and a four-class nuisance CNN. Additional components include a spatial model, a tree ensemble for spectral changes, calibrated fusion, temporal votes and Kalman smoothing. Those reference components were kept fixed while fitting this release's new whine and fusion layers. Earlier compact training combines the `night_1218`, `physics`, `traffic_1218`, `climate_1218` and `million_1218` feature families with session-weighted real array windows. Their existing `million/` export is retained alongside the new datasets.

The earlier MLP and transformer [training objective](training/runs/million_1218/src/fit.py) combines classification, a penalty on high-scoring negative examples, background-to-drone separation and near/far ordering. Its ordering margin uses measured mixture SNR and the geometric-spreading term `20 log10(r_far / r_near)`. The margin is clipped and weighted by estimated audibility. This is the physics-aware training component used by the reference.

**Whine model.** The [20,081-parameter CNN](app/whine_net.py) combines a spectral branch with a branch sampling up to eight harmonics of candidate pitches. It pools both branches and produces a continuous score. [Training](training/runs/sky8v2/train_motor.py) uses weighted binary classification, pairwise background/drone ranking, a penalty when the faint score exceeds the louder score, and score regularization. Shared feature masking, offsets, gain perturbation and noise augment all three variants in a group equally. AdamW trains for up to 26 epochs with checkpoint recovery. Validation selects the checkpoint and threshold. The released checkpoint was selected at epoch 17. The standalone whine indicator requires three consecutive high scores, while its continuous score also enters fusion.

**Temporal fusion.** Frozen component inference produces 11 current quantities and six trailing changes. The current quantities are three reference component scores, the smoothed reference score, traffic margin, whine logit, two agreement features, two spectral-change scores and a change-availability flag. The six trailing changes compare the first six quantities with their value up to one second earlier. Every quantity uses current or past audio.

The [fusion trainer](training/runs/sky8v2/train_hybrid.py) fits feature standardization on training data, clips standardized features to ±4, then fits 17 coefficients and a bias using L-BFGS-B. Its objective combines weighted logistic classification, within-scene positive/background ranking and L2 regularization. Calibration selects the decision threshold and vote rule. The [Traffic refinement](training/runs/sky8v2/refine.py) selects an additional support threshold on calibration data. Fusion uses acoustic scores and ranking supervision. Its loss has no direct temperature or distance residual.

### Live detection and direction

```mermaid
flowchart TD
    A["A8 + B2 + C9, each with 128 microphones"] --> B["Local UDP capture and packet health"]
    B --> C["Two-second rolling windows, 0.5-second updates"]
    C --> D["Plate mean and selected microphone features"]
    D --> E["Eight-network reference ensemble"]
    E --> F["Reference fusion, Kalman smoothing, votes and traffic veto"]
    C --> G["Whine spectral features and CNN"]
    D --> H["Two spectral change CNNs with past-window history"]
    F --> I["17-feature temporal fusion"]
    G --> I
    H --> I
    I --> J["Repeated evidence and preset decision"]
    I --> BP["BPF preset, tracked harmonic patterns plus Hybrid"]
    C --> BP
    BP --> J
    I --> N["Field only, 100 trees blended with Hybrid"]
    N --> J
    P["Saved plate orientation"] --> K
    F --> J
    A --> K["Full-channel mathematical direction and original DSP"]
    T["Manual air temperature from UI"] --> K
    K --> L["Azimuth, elevation and acoustic review"]
    J --> M["Local UI, event history and logs"]
    L --> M
```

The presence path uses each plate's mean and eight selected microphone channels. The whine branch takes one physical microphone from each available plate. Direction processing can use all 384 microphones and the supplied geometry. Both direction estimators use `c(T) = 331.3 × sqrt(1 + T/273.15)` m/s. Applying a temperature change rebuilds the direction processors and clears stale angle output while they update. The radar indicates the dominant harmonic sound relative to the saved forward axis. The original DSP review requires factory geometry. Multiple drone sources can yield a presence alert without separate bearings for each source.

| Preset | Runtime decision |
| --- | --- |
| SkyEar 8 | Original reference output |
| SkyEar 8 Hybrid | Keeps reference alerts and can add an alert from two of the last three fusion votes, including the current vote |
| SkyEar 8 Field | Uses a blended score for extra votes and can suppress a weak reference alert |
| SkyEar 8 Traffic | Adds the same fusion evidence and can suppress reference alerts with weak recent acoustic support |

Traffic rejection clears the fusion votes. Invalid input and discontinuous timing reset auxiliary history. Health checks expose degraded or unavailable input, and missing decisions remain unknown. A high whine score alone is insufficient for the final presence decision. The fusion score is uncalibrated.

The desktop launcher starts a worker from its own runtime and sends audio through a local process pipe. Model checksums are checked before reference inference. The UI binds to `127.0.0.1`. Offline packages include Python, CPU libraries, all model weights and synthetic smoke tests. The three plates still require Ethernet for live sound. Windows and Ubuntu passed native launcher and detector checks. The Jetson archive was checked for ARM64 format and model integrity. On-board timing and live flight validation remain outstanding.

### Implementation map

| Stage | Main source files |
| --- | --- |
| Source loading and baseline mixtures | [any_mix.py](training/code/any_mix.py), [night_mix.py](training/code/night_mix.py), [eval_public.py](training/code/eval_public.py) |
| Rotor tuning, propagation and spatial rendering | [tuning5.py](training/runs/presence_1218/src/tuning5.py), [expand.py](training/runs/presence_1218/src/expand.py), [climate_paths.py](training/runs/presence_1218/src/climate_paths.py), [render.py](training/runs/presence_1218/src/render.py) |
| Spectral data generation | [generate_v2.py](training/runs/sky8v2/generate_v2.py), [generate_hard.py](training/runs/sky8v2/generate_hard.py), [generate_motor.py](training/runs/sky8v2/generate_motor.py) |
| Audit and private export | [full_audit.py](training/runs/sky8v2/full_audit.py), [export_features.py](training/runs/sky8v2/export_features.py), [export_sequences.py](training/runs/sky8v2/export_sequences.py) |
| Whine training | [train_motor.py](training/runs/sky8v2/train_motor.py), [robust_net.py](training/runs/sky8v2/robust_net.py) |
| Field simulation and calibration | [field_scenes.py](training/runs/sky8v2/field_scenes.py), [train_field.py](training/runs/sky8v2/train_field.py), [blend_field.py](training/runs/sky8v2/blend_field.py) |
| Sequence generation and fusion training | [generate_hybrid.py](training/runs/sky8v2/generate_hybrid.py), [train_hybrid.py](training/runs/sky8v2/train_hybrid.py), [refine.py](training/runs/sky8v2/refine.py) |
| Local inference and direction | [presence_worker.py](app/presence_worker.py), [hybrid.py](app/hybrid.py), [math_engine.py](app/math_engine.py), [acoustics.py](app/acoustics.py) |
| Device packaging and verification | [packaging](packaging), [workflows](.github/workflows), [tests](tests) |

The [detailed architecture](docs/ARCHITECTURE.md) includes evaluation assumptions and the separate 500 m simulation results. The [training guide](training/README.md) gives commands and required source-cache layouts. The [model card](https://huggingface.co/Aditharavind/SkyEar8/tree/main/v8.4.0) identifies the reference used in array trials and the new Hybrid and Traffic presets.

## Reproduce the work

- [Training and data generation](training/README.md) describes restoration of the private feature shards, training, generation from source recordings, and archived experiments.
- [Application source](app) includes the three presets and their weights. With Python 3.12 and the CPU build of PyTorch, install `requirements.txt`, then run `python app/check_model.py` and `python app/app.py`. Install training requirements before running `python tests/test_fusion.py`.
- [Offline packaging](packaging/README.md) documents the three targets, smoke checks and release workflow.

Original recording rights and dependency licenses remain with their owners. This repository is private. No raw flight recordings, authentication tokens or end-user logs are included.
