# SkyEar 8.3 field trial

**The 400 m requirement remains open.** Keep SkyEar 8 Hybrid as the operational comparison. SkyEar 8 Field is a trial option. It did not consistently improve faint detection or remove generator interference. The December 20 log was reportedly collected within 50 m. Its 492 updates have no observer labels, raw audio or complete fusion inputs. A whine was frequent, and many valid angles pointed close to the horizon. That information cannot establish which alerts matched a flight. We excluded that log from training and accuracy claims.

## Field setup

1. Open **ARRAY LAYOUT**. Choose a common forward direction. Measure each plate centre relative to one origin, with right and forward positive in metres. Measure height above ground. Enter the direction each face points clockwise from forward, upward tilt and roll in degrees. Positive roll lowers the right edge when looking out from behind a plate. Check the preview. Click **Save for next run** and restart capture. To reset, load factory values and save.
2. Enter measured temperature. Use **Angle check** for the synthetic 060° / +20° signal. Check a known speaker from at least two measured directions before flight. The synthetic test cannot reveal a reversed plate or swapped physical cable.
3. Choose **Live arrays** and **All active**. Verify 3/3 healthy audio. Choose **SkyEar 8 Hybrid**. Either Hybrid or Field logs both decisions locally for paired evaluation. The displayed alarm follows the selected preset. The original DSP review runs only with the factory geometry. Custom installations use the mathematical estimator.
4. Mark independently verified **background** and **generator** periods. Mark **drone + generator** and **drone** separately. Use the measured range at each change. Include repeat passes near 50, 100, 200, 300 and 400 m if available. Mark **unknown** between conditions. Record missed flights as carefully as successful alerts. Repeat with different drone types, wind, orientations and sites.
5. Run `python training/score_field_log.py path/to/live_skyear8_run.jsonl` on the log. Compare paired healthy windows after a two-second transition allowance. Summarize per flight, time to first alert and false alerts per background hour. Count unavailable intervals separately. The overlapping half-second updates are correlated.

A repeated low bearing advisory appears when at least 7 of the last 12 updates point within 12° of the current azimuth and are within 6° of the horizon. It leaves the alarm active. Hovering aircraft and machinery can both produce steady bearings. A blank angle means the system lacks a fresh estimate. The radar follows the dominant harmonic sound, which can be unrelated to the alert.

## Architecture and data

```mermaid
flowchart LR
  A[Real background and rendered interference] --> M[Matched triples]
  B[Recorded or synthetic motors] --> M
  C[Drone pitch, load and propagation] --> M
  M --> D[Three plates and frozen acoustic models]
  D --> E[17 current and lagged features]
  E --> H[Hybrid linear score]
  E --> T[100 shallow boosted trees]
  H --> F[70 percent linear and 30 percent tree score]
  T --> F
  T --> G[Recent motor interference check]
  F --> V[Two of three votes including current]
  G --> R[Reference alert eligibility]
  R --> O[Field decision and paired log]
  V --> O
  P[Yaw, tilt, roll and temperature] --> Q[384-channel direction estimate]
  Q --> U[Radar and low bearing advisory]
```

The new [scene generator](../training/runs/sky8v2/field_scenes.py) adds 2,240 matched groups, or 6,720 sequences, including 240 final evaluation groups. Each contains the same background alone and with two levels of drone sound. Interference includes the original vehicle, machinery and phone mixtures plus additional stationary motors or portions of a recorded generator. The drone propagation draws 10–50°C and 15–95% relative humidity. At fixed levels it applies geometric spreading relative to 10 m and frequency-dependent absorption without restoring the signal level. Other trials set the received level relative to noise after propagation. These assumptions do not include measured aircraft source levels at this site.

The [trainer](../training/runs/sky8v2/train_field.py) combines 1,200 original and 1,200 added training groups. It weights very quiet, distant positives less to limit ambiguous labels. Only the fusion stage is retrained. The whine CNN and reference networks stay frozen. [Calibration](../training/runs/sky8v2/blend_field.py) uses 400 original and 320 new validation groups plus 240 generator development groups. The classifier blends the two scores, checks for a score above 2.75 twice within three consecutive valid updates including the current one, and resets on traffic veto or invalid inputs. A tree score at or below −1.5 across the available recent history can suppress the reference alert. Hybrid retains the original behavior. Field can miss a valid reference hit.

Each plate uses its own local microphone geometry. The worker rotates it according to the saved installation and recomputes sound speed on temperature changes. Independent plate clocks prevent using time offsets between plate centres. Locations and heights are saved and displayed for installation records. Changing those values alone cannot triangulate a distance. The direction calibration and drone decision operate separately.

## Measured tradeoffs

Results on fresh seeds after selecting the blend follow. A credited hit requires an alert after drone entry and no alert in its matched background. These repeated mixtures reuse 24 drone source excerpts and the generator recording. Counts describe simulated scenes and do not estimate field accuracy.

| Challenge | Preset | Background alerts | Weaker hits | Stronger hits |
|---|---|---:|---:|---:|
| Generator, −10 and 0 dB at receiver | Hybrid | 49/120 | 33/120 | 48/120 |
| Same | Field | 49/120 | 32/120 | 51/120 |
| Simulated 400 m, +20 and +30 dB at 10 m | Hybrid | 17/120 | 4/120 | 24/120 |
| Same | Field | 16/120 | 4/120 | 26/120 |

On the earlier 480 development comparisons, Field had 65 control alerts, 47 weak hits and 200 stronger hits. Hybrid had 64, 48 and 194. Both alerted on eight of nine archived drone sessions, with the same first alert times, and zero of six archived background sessions. Some recordings contributed source material, so these replays check regressions only. See the [final results](field400.json), [tree-only experiment](field400_tree_only.json), [model bundle](https://huggingface.co/Aditharavind/SkyEar8/tree/e1d6328b101845fa03203aa4c14da81927722f28/v8.3.0) and [feature tables](https://huggingface.co/datasets/Aditharavind/skyear360-drone-dataset/tree/b113fcb35fd5efce9254a83353fed721bbbd852b/field400).
