# How the detector decides

The [SkyEar v5 (9.5.0) 8,640-permutation multi-drone math engine & 12-lakh 500 m detector](BPF.md) adds a parametric 8,640-permutation drone matched-filter bank (`drone_bank.py`), live 384-microphone steered narrowband beamformer (`beam384.py`), 1.0 Hz coherent harmonic & sharpness tensors, sub-68 Hz stationary generator peeling, a 389K-param Residual SE `LRNet v4` CNN trained on 1,200,000 unique domain-randomized windows, and a 4.5-second causal two-expert Noisy-OR verifier alongside Hybrid.

The [v8.3.0 Field extension](FIELD_TRIAL.md) adds configurable orientation, a second fusion model and paired decision logging to the original architecture below.

The app opens an input stream on the local machine and launches a Python worker from its own package. A local pipe carries packet batches and manual temperature changes. The worker verifies the reference model manifest before loading its components. The only live audio endpoints needed are the three plates. All 384 microphones are available to the direction estimators, while the presence classifier uses each plate mean and eight microphone channels from that plate.

```mermaid
flowchart TD
    A["Three 128-microphone plates, 16 kHz"] --> B["Packet health and two-second rolling windows"]
    B --> C["Per-plate level, spectrum and spatial statistics"]
    C --> D["Physics MLP, feature transformer and three road heads"]
    B --> E["Spectral and harmonic CNNs"]
    D --> F["Calibrated fusion, uncertainty and Kalman smoothing"]
    E --> F
    F --> G["Reference vote, change classifier and traffic rejection CNN"]
    B --> H["Whine CNN and two spectral change CNNs"]
    G --> I["Reference decision and traffic veto"]
    I --> J["Causal acoustic fusion and repeated vote"]
    H --> J
    J --> K["Local alert, health and event history"]
    A --> L["Mathematical direction and original DSP"]
    M["Manual air temperature"] --> L
    L --> N["Azimuth, elevation and amber review"]
    N --> K
```

## Reference detector

The eight networks consist of a feature MLP, transformer, three vehicle heads, two fine-spectral heads and a four-class nuisance CNN. A linear spatial model, a tree ensemble for spectral changes, temporal voting and Kalman smoothing are also part of the reference. The traffic veto uses a rolling margin from the nuisance CNN. The reference configuration and checksums are under `app/release`. The frozen baseline is available in every run for comparison through the `baseline_present` log field.

The compact reference training loss uses observed SNR, a near/far ordering margin and an estimate from geometric spreading. These training-only quantities do not provide a runtime range estimate. See `training/runs/million_1218/src/fit.py`.

## Hybrid layer

1. The whine CNN uses two seconds from one microphone on each plate. Six channels of spectrum, local contrast, persistence and variation feed a spectral branch and a branch comparing up to eight multiples of candidate pitches. The network has 20,081 parameters. A sustained tone needs three consecutive high scores. The continuous score also enters the hybrid model.
2. Two change CNNs compare fine spectra separated by six half-second steps. They reuse the reference features. Until the earlier spectrum exists, both change scores are zero and a separate availability flag is false.
3. A regularized linear model uses 17 quantities including the reference component scores, smoothed score, traffic margin, whine logit, cross-model agreement, change scores, availability and six trailing changes. Standardization is fitted on training windows and limited to four standard deviations. The loss combines weighted logistic classification with within-scene ranking. The threshold and vote count are chosen on calibration scenes.
4. An additional alert requires two votes in the last three steps, including the current one. A traffic veto clears the votes. Missing, degraded, late or discontinuous audio resets the auxiliary history. The default can add to the reference. Traffic mode can also suppress weakly supported reference hits. Reference mode bypasses these extra networks. The learned score is not a probability.
5. The binary output is separate from the original DSP and the mathematical estimator. Repeated acoustic agreement can produce an amber review. A manual temperature change rebuilds direction processing asynchronously. During that interval the old angle is blank. The speed used by both estimators is 331.3 × √(1 + T/273.15) m/s. Angles refer to the dominant harmonic sound, clockwise from A8. The dial radius is fixed.

Implementation is in [hybrid.py](../app/hybrid.py), [presence_worker.py](../app/presence_worker.py) and [acoustics.py](../app/acoustics.py). Each update is due after half a second. Optional direction work has a shorter budget. Timeouts may remove direction or auxiliary evidence. Missing decisions are logged as null.

## Experiments and limitations

The 480-scene comparison uses ten conditions for each of 24 public audio events, with immediate and delayed entry. Each scene contains a control and two levels. The default hybrid gained nine matched faint detections and 26 net equal-level detections with one extra control alert. A retrained fusion model without whine features reached 40 and 172 respectively with 63 control alerts. In Traffic mode the control count fell to 55, but three previous equal-level hits lost credit. Rejecting a background can also make a paired positive eligible for credit. Higher credit alone does not guarantee more raw detections.

The field review used four background and four drone-labelled December 7 recordings, five other flight sessions, a later segment of the generator used during development and an additional noisy site excerpt. Session boundaries and exact flight times are uncertain. The measured result is occurrence of a cue anywhere in a recording. It does not establish recall, time on target, range, or false alarms per hour. No flight session was recovered by the new default. A generator or vehicle may dominate localization even when an aircraft is present.

The propagation challenge uses 240 fresh background mixtures, reusing the public source pool. The modeled source is either 20 dB or 30 dB above local ambient at 10 m, then attenuated by spreading and temperature-dependent spectral loss to 500 m. The source level is a scenario assumption. No source-level or microphone SPL calibration is available. A control alert disqualifies a paired hit.

| Preset | Control alerts | +20 dB reference at 10 m | +30 dB reference at 10 m |
| --- | ---: | ---: | ---: |
| Reference | 30/240 | 2/240 | 34/240 |
| Hybrid | 32/240 | 2/240 | 38/240 |
| Traffic | 27/240 | 4/240 | 41/240 |

Even the higher-level scenario missed most sources. Measure repeated flights at known distances with independent observers, new aircraft and simultaneous traffic before making any range claim. Keep background-only intervals long enough to estimate false alarms per hour.

[Default and ablation](results.json) · [Traffic comparison](screen.json) · [Replay results](field_results.json) · [Feature audit](full_audit.json) · [Whine experiments](comparison.json) · [500 m scenarios](range.json)
