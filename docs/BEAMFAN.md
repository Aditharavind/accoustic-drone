# SkyEar 8 Beam (experimental)

The Beam preset adds three things to the existing pipeline: 81 steered beams on all 128 microphones of each plate, a background per beam, and tracking of up to three directions. It uses the same three LS8026F plates, the same packets and the same worker.

**Summary of the 17 Dec 2026 evaluation:**
- **Alarms.** They are Hybrid's. The beam fan was not more sensitive than Hybrid on this data.
- **Bearings.** These are what the beam fan adds. To 150 m, a beam track pointed at the hexa on 93 to 100% of updates. The existing direction finder pointed at the generator on the same data.
- **Off-axis.** Hybrid's detection drops sharply when the drone is not straight ahead of a plate. In a synthetic check at the 100 m level it went from 100% to 12% at 30° off-axis. The beam fan did not recover those cases yet, because the generator's back image and its coherence loss limit it at this site. Adaptive nulling is the next step.

## Why

The 17 Dec 2026 recordings (hexa over markers at 20 to 200 m, plate C9 facing the line, generator running) showed four things:

- **The plates are healthy.** No dead microphones, no clipping, no packet loss. Plate clocks run within 4 ppm of each other. Microphone level spread is 1.4 to 6.7 dB.
- **Gain is only useful above about 1.2 kHz.** A plate of 128 microphones gives 11 to 28 dB of array gain above 1.2 kHz but under 5 dB below 600 Hz. Below 800 Hz the hexa never rose above the generator, even at 20 m.
- **The hexa shows up as coherence at 1.6 to 6.4 kHz.** It rose 19 to 29 dB above background at 20 m and 2 to 7 dB at 200 m on C9.
- **The old processing used part of the array's gain.** Hybrid decides from a 9-channel reduced window: the 128-microphone mean (one beam straight ahead of each plate, about ±10 to 15° wide at 3 kHz) plus 8 single microphones. A source between two plates falls outside both of those beams.

The beam fan instead steers many beams per plate and looks for a source that stays in one direction over time.

## What it does

Every 0.5 s, for each healthy plate, `app/beamfan.py`:

1. Takes the last 8000 samples of all 128 microphones from the worker's ring buffer.
2. Applies optional per-microphone gains (`app/settings/mic_gains.json`).
3. Forms 27 beams: 9 azimuths from −60° to +60° around the plate's yaw, at 0°, 20° and 40° above its tilt. That makes 81 beams for the node. The beams use frequency-domain steering at 1.5 to 6.5 kHz with the geometry from `sound_direction.array_geometry`, so the layout and temperature settings apply.
4. Computes each beam's **coherence**: beam power divided by mean single-microphone power, in dB. About 0 dB means one source in that beam dominates. About −21 dB (1/128) means only uncorrelated noise.
5. Averages coherence over 2 s and 8 s.
6. Compares each beam with **its own background**:
   - **A background file.** A site file (`app/settings/beam_background.json`, built with `tools/beam_background.py`) is used if present.
   - **Learning at start.** Without a site file, the background is learned for the first 60 s (status LEARNING). During that time Hybrid decides.
   - **Adapting afterwards.** The background then falls with a 20 s time constant and rises with a 600 s one, and is never updated inside the active track's direction. A steady interferer such as a generator becomes background over about 10 minutes. A drone that hovers for a few minutes does not.
7. Marks a beam as a hit when either of these holds, and the coherence is at least −16 dB:
   - the 8 s coherence exceeds the beam's background by the larger of 6 dB or (that beam's p95 variability + 2 dB);
   - the 2 s coherence exceeds it by the larger of 9 dB or (that beam's 2 s variability + 2 dB).

   The variability term stops a beam that fluctuates from alarming on its own.
8. Removes **back images**:
   - **The ambiguity.** A flat plate cannot tell a direction from its mirror image behind the plate by time delays alone.
   - **Why images appear.** The board blocks sound from behind. On 17 Dec, the hexa at 20 m raised C9's per-microphone level by 5.5 to 12.5 dB and A8's and B2's by nothing measurable, at least 13 dB less. Even so, 128 microphones add about 21 dB of gain, so a source straight ahead of C9 still shows up faintly in A8's beam at 300° and B2's beam at 60°.
   - **The rule.** Each beam's mirror direction lies in front of another plate. A hit is dropped when the beam facing its mirror direction rose more.

`app/tracker.py` turns hits into tracks:
- **Confirm and release.** A direction is confirmed when it appears in at least 6 of the last 10 updates, within 25°. It is released below 3 of 10.
- **Up to three directions at once.** A steady ground source in one sector therefore cannot take the only track while a drone is in another. On 17 Dec, the source near 80° on B2 took a single-target tracker away from the hexa at 0°.
- **Primary track.** The first track shown is an elevated one if any, otherwise the most persistent. The others are listed as "Other beam tracks".
- **Low-fast label.** A track at 0° elevation whose bearing changes faster than 20°/s is labelled "low-fast (check traffic)". That label is advisory only.

### Decision

`BeamDecision` combines the tracks with Hybrid:

| Situation | Decision | `beam_support` |
|---|---|---|
| Beam fan LEARNING, WARMING, TIMEOUT or ERROR | Hybrid decides | (none) |
| Hybrid detects | Drone | "Hybrid" or "Hybrid + beam track" |
| Hybrid does not detect, beam track present | No drone (bearing shown) | "beam track only, no alarm" |
| Optional, off by default: a confirmed track at `SKYEAR_BEAM_MIN_ELEVATION` degrees or more | Drone | "elevated track" |

So today the Beam preset raises the same alarms as Hybrid. It adds bearings, and logs every track for evaluation. This follows from the 17 Dec results below:
- **No extra sensitivity.** The beam fan was not more sensitive than Hybrid.
- **It cannot classify.** It finds coherent sources and their direction, but does not know what they are.
- **Other coherent sources were common.** An intermittent ground source near 80° on B2 formed tracks even in the background recording.

Two rules were tried and removed:
- **Bridging.** Letting a low track bridge short Hybrid gaps credited unrelated tracks. In the synthetic test, the B2 ground source "bridged" for a source at 30°.
- **Elevated-track alarms by default.** At R008, 10 such alarms fired without Hybrid. They came from A8 (6), B2 (2) and C9 (2), and only C9 faces the hexa. Set `SKYEAR_BEAM_MIN_ELEVATION=10` to try them in a trial. The plates are 0.44 m tall, so elevation is coarse, especially at 1.5 kHz, and ground reflections can bias it.

Every row logs:
- `hybrid_decision`
- `beam_decision`
- `beam_support`: the reason, as in the table above
- `beam_tracks`: every confirmed track, with bearing, elevation, plate, persistence and score
- the primary track's bearing, elevation, plate, age, class and score
- `beam_ms`: processing time

The beam fan runs inside a 0.40 s guard. If it overruns, the row says TIMEOUT and Hybrid decides.

## Site setup

1. **Layout.** In **ARRAY LAYOUT**, enter the stand as built. The 17 Dec stand had C9 at 0°, B2 at 120° and A8 at 240°. That is the reverse of the factory file's order (A8 0°, B2 115°, C9 238°). **Load 17 Dec field stand** fills it in. The layout page now warns when a plate's yaw does not point away from the stand centre, which usually means plate names are swapped.
2. **Microphone gains (optional).** Record about 30 s with no drone, then run:
   ```
   python tools/calibrate_mics.py "<session folder>" --start 0 --end 30
   ```
   This writes `app/settings/mic_gains.json` and lists microphones that need more than 6 dB of correction. On 17 Dec, no microphone needed more than 6 dB.
3. **Site background (recommended).** With the stand in its final position, no drone flying and the usual site noise present, record at least 30 s, then run:
   ```
   python tools/beam_background.py "<session folder>" --layout saved --end 60
   ```
   With a background file, the Beam preset starts ready instead of learning for a minute. The file records the layout, and a background saved for another layout is ignored. `SKYEAR_BEAM_BACKGROUND` can point to another file.
4. **Geometry check (report only).** Run:
   ```
   python tools/geometry_check.py "<session folder>"
   ```
   This compares diffuse-noise coherence between microphone pairs with the two scales in the project: ×2.863 from `jetson/mic_geometry_LS8026F.csv`, marked "NOT YET VERIFIED", and ×3.00 from `jetson/calibration.json`, used by the app. On the 17 Dec background the fit was poor (r about 0.5 to 0.6), because a generator and wind make the field far from diffuse, so the result was inconclusive. A ruler measurement of one board is still needed.

## Results on 17 Dec 2026

Reproduce with:

```
python training/runs/beamfan/eval_1217.py --data "<folder with R0xx_* sessions>" --hybrid "<folder with R0xx_hybrid.jsonl>"
```

How the evaluation was set up:
- Layout: the 17 Dec field stand.
- Site background: R001 0 to 33 s.
- False alarms: measured on R001 from 33 s to the end.
- Hexa recordings: scored on every update after the first 8 s. Hybrid rows come from replaying each recording through the worker.

| Recording | Hexa | Hybrid (= Beam decision) | Updates with a beam track | Some track within 20° of the hexa | Primary track within 20° |
|---|---|---|---|---|---|
| R001 33 s+ | none | 0% | 54% (median bearing 80°, B2) | n/a | n/a |
| R002 | 20 m, 2 m high | 99% | 100% | 100% | 100% |
| R003 | 50 m, 2 m high | 100% | 100% | 100% | 93% |
| R004 | 100 m, 10 m high | 100% | 100% | 93% | 84% |
| R005 | 150 m, 10 m high | 99% | 100% | 100% | 54% |
| R008 | 200 m, 5 m high | 90% | 100% | 52% | 31% |
| R009 | 200 m, 10 m high | 100% | 100% | 54% | 39% |

How to read this:

- **Bearing.** To 150 m, some beam track pointed at the hexa (about 0°, on C9) on 93 to 100% of updates. This is new. Hybrid's direction finder pointed at the generator (about 282° in its frame) at every distance on the same data. The primary track, the one shown first, was right less often beyond 100 m. There, other sources in B2's sector (60 to 90°) persisted as long as the hexa, and there are 1.7 to 2.8 tracks per update. The UI lists every track.
- **Range.** The beam fan did not show more range than Hybrid on this data. At 200 m the hexa's track was present on only about half the updates.
- **Elevated-track alarms, if enabled.** They would have added 10 alarms at R008 and none elsewhere. Those alarms came from A8 (6), B2 (2) and C9 (2). Only C9 faces the hexa, which flew 1 to 3° high, so most of them were something else.
- **False alarms.** One 33 s held-out background is too short to measure a false-alarm rate. The beam tracks in it (54% of updates, median bearing 80°, on B2) show that the site had other coherent sources.
- **Background drift.** During the hexa recordings, beams away from the hexa cleared their thresholds on 90 to 100% of 8 s windows, against 12% in the held-out background. The site sound changed between the 12:59 background and the later flights, so a 33 s background does not carry over for long. Live, the background keeps adapting, rising with a 600 s time constant. Record the site background just before a trial.
- **Reused data.** R001 0 to 30 s trained Hybrid and Field. R004, R008 and R009 were used in their development, which favours Hybrid. Marker distances were planned, not measured, and heights were estimated by eye.
- **Processing time.** The beam fan took 110 to 190 ms per 0.5 s update on the development PC, on one CPU core, which is 20 to 40% of the update budget. It has not been timed on a Jetson.

## Synthetic off-axis check

How it was built:
- **Source.** The R002 hexa sound (20 m, C9's 128-microphone mean) re-radiated as a plane wave from 0°, 30° and 60° on the 17 Dec stand, at 5° elevation.
- **Level.** −14 dB and −20 dB. By spherical spreading alone, that is the level of the same hexa at about 100 m and 200 m.
- **Board shadow.** 13 dB from behind, the measured lower bound.
- **Background.** Mixed into the R001 background after 33 s, which the site background did not use.
- **Replay.** Each case was replayed through the real worker with the Beam preset, so the same run logs Hybrid.

| Source | Level | Hybrid (= Beam decision) | Some beam track within 20° of the source (of updates with a track) |
|---|---|---|---|
| 0°, straight ahead of C9 | −14 dB | 100% | 31% |
| 0° | −20 dB | 100% | 0% |
| 30° off C9 | −14 dB | 12% | 0% |
| 30° off C9 | −20 dB | 0% | 0% |
| 60°, between C9 and B2 | −14 dB | 24% | not attributable (see below) |
| 60°, between C9 and B2 | −20 dB | 4% | not attributable |

What it shows:
- **Hybrid depends on the source being straight ahead of a plate.** At the 100 m level it detected the source on 100% of updates straight ahead, 12% at 30° and 24% at 60°. This confirms the reason for the redesign. Hybrid listens through one fixed beam per plate (the 128-microphone mean), about ±10 to 15° wide at 3 kHz.
- **The beam fan did not recover the off-axis cases at these levels.**
  - At 30°, the source sat in a blind spot. The generator behind the stand (about 150°, seen on B2) forms a back image on C9 at exactly 30°. C9's 30° beam therefore has a background of about −8 dB coherence, against about −18 dB elsewhere.
  - At 0° and 60°, at −14 dB, the best beam toward the source stayed 1.0 and 2.3 dB under its threshold (median over 8 s windows).
  - At 60°, every track was the B2 ground source near 80°, which happens to lie within 20° of 60°, so the bearing figure says nothing about the source.
- **The level matching is approximate.** On the real 100 m recording (R004), the beam toward the hexa cleared its threshold on 87% of 8 s windows, against 22% for the synthetic 0° case at −14 dB. Why the synthetic case is harder is not established. The source signal is C9's 128-microphone mean of a hexa 2 m high, and the background segment differs. Treat the levels as rough.
- **A second beam statistic did not help.** Beam power over the plate's median beam power, which is less sensitive to a loud source in another direction, did worse on the real recordings at 100 to 200 m.
- **Strong coherent sources set the limit at this site.** They suppress coherence in every beam and create back-image blind spots. Adaptive beamforming that places a null on the generator (MVDR or interference-subspace projection) is the next step. Each plate has 128 microphones, so a few nulls cost little.

## What is still needed

1. **A drone-free hour at the site, with the generator, traffic and people as usual.** This measures the false-alarm rate per hour, which no recording so far allows.
2. **Flights at known positions between plates.** For example 60° and 180° on the 17 Dec stand, at 50 to 200 m, logged with GPS. This measures direction and off-axis range on real data.
3. **A ruler measurement of one board**, to settle ×2.863 against ×3.00.
4. **A Jetson timing run** with all three plates live.
5. **Adaptive nulling of the generator and other steady sources.** The site background covariance gives the interferer directions. Nulling them should remove the back-image blind spots and the coherence loss described above. Re-run `eval_1217.py` and the synthetic check afterwards.
6. **Elevated-track alarms.** Try `SKYEAR_BEAM_MIN_ELEVATION=10` during tests 1 and 2, and keep it off unless its alarms point at the drone.
