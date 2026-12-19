# Traffic filtering and detection delay

The archived flight `20261207_line__drone__0003_drone_180419` first triggers the reference at 39.5 seconds. Its recent fusion support is approximately −1.249, below the Traffic support floor of approximately zero. Traffic rejects those early reference alerts and first triggers at 60.5 seconds. The additional 21 seconds come from acoustic rejection. The processing window and network transport do not account for that difference. Exact aircraft entry time is uncertain, so these values measure differences between presets on the same audio.

## Bounded suppression experiment

[analyze_delay.py](../training/runs/sky8v2/analyze_delay.py) uses frozen chronological model outputs. It evaluates 16 bypass rules using waits of 0.5, 1.0, 1.5 and 2.0 seconds, combined with four minimum-support settings. A bypass requires uninterrupted reference alerts on healthy audio with no traffic veto. Any invalid input, reference interruption or veto resets that run. The experiment uses the stored half-second score cadence. Live code would also need to reset on a timestamp gap, as the existing worker does.

Candidate selection uses the 400 calibration scenes and requires no increase in false-control scenes or lost matched reference detections. It minimizes average added delay, clipped to five seconds with five seconds assigned to a removed reference detection. The cap is used only for this selection statistic. Recorded-session first-alert times are reported without a cap. No candidate met the requirements while improving that delay statistic.

A fixed one-second bypass was then evaluated as an illustrative tradeoff on the 480 test scenes and stored flight outputs. It was specified before looking at those results and was not selected as an accepted candidate.

| Measurement | Released Traffic | One-second bypass |
| --- | ---: | ---: |
| Delayed flight first alert | 60.5 s | 40.5 s |
| Extra delay relative to reference in that flight | 21.0 s | 1.0 s |
| Test background scenes with an alert | 55/480 | 63/480 |
| Matched detections at −10 dB | 54/480 | 49/480 |
| Matched detections at 0 dB | 199/480 | 194/480 |

The rule recovers the early flight cue but restores eight background alerts. The matched detection count can fall when newly accepted background alerts disqualify the paired positive. These are reused acoustic sources and development recordings. They do not establish field latency or false alerts per hour.

## Current recommendation

Use the existing **SkyEar 8 Hybrid** preset when prompt acceptance of reference alerts is the priority. It accepts every reference alert without the optional Traffic support filter and already alerts at 39.5 seconds in this recording. It can also add alerts from confirmed auxiliary evidence. The released scene benchmark has 64/480 background alerts for Hybrid and 55/480 for Traffic.

The measured bypass remains an experiment. Runtime rules, weights, the live app and the v8.2.0 archives were not changed. A follow-up training run should include onset-sensitive calibration, independently labelled flight entry and exit times, and sustained traffic-only captures. Improving the nuisance model would let early rotor evidence pass with less dependence on a waiting rule. A timeout cannot distinguish sustained machinery from a sustained aircraft.

[Complete analysis](delay_analysis.json) contains every calibration candidate, test counts and recorded-session results. Reproduce on the training host after restoring the hybrid features with `source runs/sky8v2/env.sh` and `python "$v/analyze_delay.py"`. Recorded-session checks additionally require the private `hybrid/recorded_scores.npz` cache.
