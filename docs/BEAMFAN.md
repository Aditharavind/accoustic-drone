# SkyEar 8 Beam (experimental)

The Beam preset adds four things to the existing pipeline:
- 81 steered beams on all 128 microphones of each plate;
- a background per beam;
- tracking of up to three directions;
- a second, steered model check on tracked directions.

It uses the same three LS8026F plates, the same packets and the same worker.

**Summary of the 17 Dec 2026 evaluation:**
- **Alarms.** Every Hybrid alarm is kept. The steered model check can add alarms for directions the beam fan has tracked.
  - On 17 Dec it added one update at 20 m and one at 200 m.
  - It raised no false alarms on the drone-free recording, from a cold start or with a saved site background.
- **Bearings.** These are what the beam fan adds. To 150 m, a beam track pointed at the hexa on 93 to 100% of updates. The existing direction finder pointed at the generator on the same data.
- **Off-axis.** Hybrid's detection drops sharply when the drone is not straight ahead of a plate. In a synthetic check at the 100 m level it went from 100% to 12% at 30° off-axis.
  - The beam fan has not recovered those cases at this site. The generator's back image covers C9 from 15° to 60°, so no track forms there.
  - MVDR nulling cannot remove that image (see [MVDR](#mvdr-optional)).
  - Steering at the loudest beam without a track did detect the 60° case, but it also alarmed on 22% of the drone-free background and on all of it from a cold start (see [Steered model check](#steered-model-check)).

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
3. Forms 27 beams: 9 azimuths from −60° to +60° around the plate's yaw, at 0°, 20° and 40° above its tilt. That makes 81 beams for the node. The beams use frequency-domain delay-and-sum steering at 1.5 to 6.5 kHz with the geometry from `sound_direction.array_geometry`, so the layout and temperature settings apply. MVDR weights are optional (see [MVDR](#mvdr-optional)).
4. Computes each beam's **coherence**: beam power divided by mean single-microphone power, in dB. About 0 dB means one source in that beam dominates. About −21 dB (1/128) means only uncorrelated noise.
5. Averages coherence over 2 s and 8 s.
6. Compares each beam with **its own background**:
   - **A background file.** A site file (`app/settings/beam_background.json`, built with `tools/beam_background.py`) is used if present.
   - **Learning at start.** Without a site file, the background is learned for the first 60 s (status LEARNING). During that time Hybrid decides alone. Learning pauses while Hybrid has an alarm up, so a drone already flying at start is not learned as background. It finishes anyway after three times its length, so a site that never goes quiet cannot stall it.
   - **Background for another beam type.** A background file records whether it was measured with delay-and-sum or MVDR beams, whose levels differ by 10 to 15 dB. A file for the other beam type is ignored and the site is learned instead.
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
- **Smoothed bearing.** The reported bearing comes from a constant-velocity Kalman filter per track, which also gives `az_rate_deg_s`.
- **Low-fast label.** A track at 0° elevation whose bearing changes faster than 20°/s is labelled "low-fast (check traffic)". That label is advisory only. On the 21 Dec flight logs, bearing rates beyond 50 m stayed under 4°/s (p90) seen from the take-off point.

### Steered model check

Hybrid scores each plate through its 128-microphone mean, one fixed beam straight ahead. The steered check gives the same models the plate's steered beam instead:

1. **Which beams.** It uses the strongest confirmed track per plate when all of these hold:
   - the track has been confirmed for at least 2 s, about 5 s after its first hit;
   - its beam's background is less than 6 dB above the plate's median background, so the beam is not a known loud source such as a generator or its back image;
   - the beam fan is READY, not learning.
2. **What is scored.** The steered waveform of each such plate replaces that plate's channel 0. Plates without a target are left out, so the check is about the tracked directions only. The presence ensemble and the Hybrid fusion then score it with their own temporal state.
   - The whine model reads channel 1, which steering does not change, so the steered check reuses the broadside whine score.
   - The steered waveform is extended by 0.5 s each update instead of being re-steered over 2 s. It lags the raw audio by 28 ms.
3. **When it is skipped.** With no target the check does not run and costs nothing (`beam_steered_status` IDLE). It runs inside a 0.36 s guard (TIMEOUT).

How the rule was chosen. The first version (commit 1301415) steered every plate at its strongest beam on every update, including during learning, and alarmed on the steered result alone. Replayed through the worker:

| Case | Hybrid | First version | Fixed rule |
|---|---|---|---|
| R001 drone-free, saved site background | 0% | 22% false alarms | 0% |
| R001 drone-free, cold start | 0% | 100% false alarms | 0% |
| Synthetic 60°, −14 / −20 dB | 24% / 4% | 90% / 82% | 24% / 4% |
| Synthetic 30°, −14 / −20 dB | 12% / 0% | 24% / 20% | 12% / 0% |
| R002 to R009 hexa | 90 to 100% | +0 to 3.5 points | +0 to 1 point |

- **Why the first version alarmed.** Its steered beams locked onto the generator's back image on C9 (60°), the generator on A8 (180°) and the ground source on B2 (75 to 135°). The ensemble is known to alarm on generator noise, and steering raises it by about 21 dB.
- **Why the cold start never settled.** Its own steered alarms marked every update as not quiet, so the background never finished learning.
- **The 60° gain came from the same beam.** At 60° the first version steered C9's 60° beam, the one with the generator's back image, which also alarmed on 22% of the background alone. The 30° "detections" pointed at 60°, not 30°.
- **The fixed rule needs a track.** In the synthetic cases the only tracks were the B2 ground source near 80°. The steered check scored it on 21 of 50 updates and never alarmed. The exclusion of loud beams made no difference on these cases. Without it the results were identical.

### Decision

`BeamDecision` combines the tracks with Hybrid:

| Situation | Decision | `beam_support` |
|---|---|---|
| Beam fan LEARNING, WARMING, TIMEOUT or ERROR | Hybrid decides | (none) |
| Hybrid detects | Drone | "Hybrid" or "Hybrid + beam track" |
| Steered model check detects (READY only) | Drone | "Steered 360° Hybrid" or "Steered 360° Hybrid + beam track" |
| Hybrid does not detect, beam track present | No drone (bearing shown) | "beam track only, no alarm" |
| Optional, off by default: a confirmed track at `SKYEAR_BEAM_MIN_ELEVATION` degrees or more | Drone | "elevated track" |

So the Beam preset keeps every Hybrid alarm, adds steered alarms on tracked directions, adds bearings, and logs every track for evaluation. Beam tracks alone never alarm. This follows from the 17 Dec results below:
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
- `beam_steered_status`, `beam_steered_present`, `beam_steered_score`, `beam_steered_dirs` (the steered beams per plate) and `beam_steered_ms`
- `beam_mvdr`: whether MVDR weights are in use

The beam fan runs inside a 0.40 s guard. If it overruns, the row says TIMEOUT and Hybrid decides.

### MVDR (optional)

Set `SKYEAR_BEAM_MVDR=1` to replace the delay-and-sum weights at 1.5 to 6.5 kHz with MVDR weights from the site's background covariance (diagonal loading 0.05 of the mean microphone power).
- **Where the covariance comes from.** It is collected only on quiet updates during learning, and the background is then relearned for the new beams. A site background built with `tools/beam_background.py --mvdr` stores the weights next to the background file (`.mvdr.npz`).
- **No late fits.** A site background is never replaced by a fit made after start. That first version reset every beam to the prior level 30 s after start, even with a saved background, with no relearning.

It is off by default because on 17 Dec it did worse than delay-and-sum:
- **Bearings.** The primary track pointed within 20° of the hexa less often:

  | Recording | Delay-and-sum | MVDR |
  |---|---|---|
  | R001 drone-free: updates with any track | 54% | 82% |
  | R002, 20 m | 100% | 90% |
  | R003, 50 m | 93% | 83% |
  | R004, 100 m | 84% | 54% |
  | R005, 150 m | 54% | 44% |
  | R008, 200 m | 37% | 17% |
  | R009, 200 m | 39% | 43% |

- **Steered alarms in the wrong direction.** With MVDR beams the steered check added alarms at R008 (200 m) and in the synthetic 60° case, but they pointed at B2 120° and C9 60° (20° up), not at the source. It raised none on R001 drone-free.
- **The minimum coherence still matters.** Dropping the −16 dB minimum for MVDR beams, whose backgrounds sit near −30 to −35 dB, gave tracks on every update of R001 drone-free, and the primary track at 20 m never pointed at the hexa.
- **The back image cannot be nulled.** A flat plate has the same steering vector for a direction and its mirror behind the plate. Nulling the generator's back image on C9 at 30° would null 30° in front as well.
- **Possible cause.** MVDR cancels a source whose steering vector differs from the model. The microphone positions have not been measured (×2.863 against ×3.00 scale) and the stand was hand-built, so the main beam can partly cancel the drone itself. This is not established.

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
   With a background file, the Beam preset starts ready instead of learning for a minute. The file records the layout and the beam type, and a background saved for another layout or beam type is ignored. `SKYEAR_BEAM_BACKGROUND` can point to another file. Add `--mvdr` only when the app runs with `SKYEAR_BEAM_MVDR=1`.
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

| Recording | Hexa | Hybrid | Beam decision | Updates with a beam track | Some track within 20° of the hexa | Primary track within 20° |
|---|---|---|---|---|---|---|
| R001 33 s+ | none | 0% | 0% | 54% (median bearing 79°, B2) | n/a | n/a |
| R002 | 20 m, 2 m high | 99% | 100% | 100% | 100% | 100% |
| R003 | 50 m, 2 m high | 100% | 100% | 100% | 100% | 93% |
| R004 | 100 m, 10 m high | 100% | 100% | 100% | 93% | 84% |
| R005 | 150 m, 10 m high | 99% | 99% | 100% | 100% | 54% |
| R008 | 200 m, 5 m high | 90% | 91% | 100% | 62% | 37% |
| R009 | 200 m, 10 m high | 100% | 100% | 100% | 54% | 39% |

Bearings are the Kalman-smoothed ones (commit 780bf47). Before smoothing, R008's figures were 52% and 31%. The Beam decision column comes from replaying each recording through the worker with a delay-and-sum site background from R001 0 to 33 s. The steered check added one update at R002, steered at C9 0° (the hexa), and one at R008, steered at C9 315° (45° from the hexa).

How to read this:

- **Bearing.** To 150 m, some beam track pointed at the hexa (about 0°, on C9) on 93 to 100% of updates. This is new. Hybrid's direction finder pointed at the generator (about 282° in its frame) at every distance on the same data. The primary track, the one shown first, was right less often beyond 100 m. There, other sources in B2's sector (60 to 90°) persisted as long as the hexa, and there are 1.7 to 2.8 tracks per update. The UI lists every track.
- **Range.** The beam fan did not show more range than Hybrid on this data. At 200 m the hexa's track was present on 54 to 62% of updates.
- **Elevated-track alarms, if enabled.** They would have added 10 alarms at R008 and none elsewhere. Those alarms came from A8 (6), B2 (2) and C9 (2). Only C9 faces the hexa, which flew 1 to 3° high, so most of them were something else.
- **False alarms.** One 33 s held-out background is too short to measure a false-alarm rate. The beam tracks in it (54% of updates, median bearing 80°, on B2) show that the site had other coherent sources.
- **Background drift.** During the hexa recordings, beams away from the hexa cleared their thresholds on 90 to 100% of 8 s windows, against 12% in the held-out background. The site sound changed between the 12:59 background and the later flights, so a 33 s background does not carry over for long. Live, the background keeps adapting, rising with a 600 s time constant. Record the site background just before a trial.
- **Reused data.** R001 0 to 30 s trained Hybrid and Field. R004, R008 and R009 were used in their development, which favours Hybrid. Marker distances were planned, not measured, and heights were estimated by eye.
- **Processing time.** On the development PC, on one CPU core:
  - the beam fan took 73 to 111 ms per 0.5 s update (median), at most 195 ms;
  - the steered check, when it ran, took 47 to 108 ms (median), at most 376 ms with three plates steered;
  - a full replay with the Beam preset took 2.7 times as long as with Hybrid, against 4.5 times for the first steered version;
  - none of it has been timed on a Jetson.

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
- **Strong coherent sources set the limit at this site.** They suppress coherence in every beam and create back-image blind spots.
  - MVDR nulling was tried (see [MVDR](#mvdr-optional)). It cannot remove a back image, and it made bearings worse.
  - The practical fix is at the site: a quieter or more distant generator, or battery power.

## What is still needed

1. **A drone-free hour at the site, with the generator, traffic and people as usual.** This measures the false-alarm rate per hour, which no recording so far allows.
2. **Flights at known positions between plates.** For example 60° and 180° on the 17 Dec stand, at 50 to 200 m, logged with GPS. This measures direction and off-axis range on real data.
3. **A ruler measurement of one board**, to settle ×2.863 against ×3.00.
4. **A Jetson timing run** with all three plates live.
5. **A trial with the generator far away or off**, to measure how much of C9's 15 to 60° blind sector it causes. Moving the generator is cheaper than any processing.
6. **Audio for the 21 Dec flights.** The AXL30KIT and F400 flight logs (GPS, altitude) cover hovers at 40 to 55 m, 175 m and 200 m. With the matching recordings, the array position and the PC clock offset, they become a labelled range test.
7. **Elevated-track alarms.** Try `SKYEAR_BEAM_MIN_ELEVATION=10` during tests 1 and 2, and keep it off unless its alarms point at the drone. Beyond 200 m the 21 Dec drones flew only 7 to 9° above the horizon, so elevation is unlikely to help at range.
