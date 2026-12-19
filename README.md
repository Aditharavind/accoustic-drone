# SkyEar 8 Hybrid

Acoustic detection of one or more drones with three 128-microphone plates. The display reports drone presence, audio health and the direction of the dominant harmonic sound. It does not identify a drone type, estimate how many are present or measure range.

**This is a supervised field-trial build.** Quiet flights can be missed and traffic and music can cause false alerts. Reliable 500 m detection has not been demonstrated.

## Install locally

Each archive includes the model weights, CPU runtime, browser UI, temperature control and two synthetic self-tests. No model download or SSH connection is required during use. The links require access to this private repository.

| Device | Package | Start |
| --- | --- | --- |
| Windows x64 | [Windows ZIP](https://github.com/Aditharavind/accoustic-drone/releases/download/v8.2.0/SkyEar8_Hybrid_Windows_x64.zip) | Extract All, run `Check_model.bat`, then `SkyEar360.bat` |
| Ubuntu x86-64 | [Ubuntu archive](https://github.com/Aditharavind/accoustic-drone/releases/download/v8.2.0/SkyEar8_Hybrid_Ubuntu_x86_64.tar.gz) | Extract, run `bash check_model.sh`, then `bash run_ui.sh` |
| Jetson ARM64 | [Jetson archive](https://github.com/Aditharavind/accoustic-drone/releases/download/v8.2.0/SkyEar8_Hybrid_Jetson_ARM64.tar.gz) | Same Linux commands. CPU inference, intended for Ubuntu 22.04 or newer. Verify on-device speed. |

[Release and checksums](https://github.com/Aditharavind/accoustic-drone/releases/tag/v8.2.0) · [Windows instructions](app/README_WINDOWS.txt) · [Linux instructions](app/README_LINUX.md) · [Model weights](https://huggingface.co/Aditharavind/SkyEar8) · [Feature dataset](https://huggingface.co/datasets/Aditharavind/skyear360-drone-dataset)

## First run

1. Open the extracted `SkyEar360` folder. Run the check first. Leave the launcher open. The app uses [a local browser window](http://127.0.0.1:7864). Audio and model inference stay on the device.
2. In **Replay a sample**, try **Rotor demo** to check presence and **Angle check** to see 060° azimuth and +20° elevation. The rotor demo has reduced channel data and gives no direction. Stop the replay before changing sources.
3. Connect A8, B2 and C9 to Ethernet and close other receivers. See the platform instructions for static addresses. Choose **Live arrays** and **All active**. Enter the air temperature measured near the array. Use **Apply °C** to update it while live.
4. Press **Start**. Wait for **LIVE**, **3/3** and **OK**. An unavailable signal means no valid decision. Verify a known direction and a quiet background first. Compare supervised flight passes and matched traffic-only periods. Use **Mark current scene** for verified conditions and distances. Mark uncertain intervals as unknown.

## Choosing a preset

- **SkyEar 8 Hybrid** is the default. It keeps reference detections and can add a confirmed alert from learned evidence over time. The whine field alone is insufficient to identify a drone.
- **SkyEar 8 Traffic** checks for extra acoustic support on noisy roads. It reduced nuisance alerts in the simulated challenge but also delayed some real signals.
- **SkyEar 8** is the original eight-network reference used in the December array trials. It remains available for comparison with the same geometry, UI and manual temperature.

## Measurements

Each row used the same 480 simulated backgrounds and matched mixtures of 24 recorded drone events with traffic, construction, phone music and outdoor noise. A positive counts only when the matched background did not alert. The same recordings appear under multiple conditions.

| Preset | False-alert scenes | Detections at −10 dB | Detections at 0 dB |
| --- | ---: | ---: | ---: |
| Original SkyEar 8 | 63/480 | 39/480 | 168/480 |
| Hybrid | 64/480 | 48/480 | 194/480 |
| Traffic | 55/480 | 54/480 | 199/480 |

On nine archived drone-labelled sessions, all three versions alerted at least once on eight. Traffic delayed one recording's first alert from 39.5 to 60.5 seconds. On a 240-scene atmospheric propagation check at 500 m, the default received credit on 2 scenes with the lower assumed source level and 38 at the higher level, with 32 background alerts. See the [architecture and evaluation](docs/ARCHITECTURE.md) for assumptions, tradeoffs and audit files.

## Reproduce the work

- [Training and data generation](training/README.md) describes restoration of the private feature shards, training, generation from source recordings, and archived experiments.
- [Application source](app) includes the three presets and their weights. With Python 3.12 and the CPU build of PyTorch, install `requirements.txt`, then run `python app/check_model.py` and `python app/app.py`. Install training requirements before running `python tests/test_fusion.py`.
- [Offline packaging](packaging/README.md) documents the three targets, smoke checks and release workflow.

Original recording rights and dependency licenses remain with their owners. This repository is private. No raw flight recordings, authentication tokens or end-user logs are included.
