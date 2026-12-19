#!/usr/bin/env python3
"""SkyEar360 drone detector: one command for recordings or live UDP.

Recording folder (A8.pkt, B2.pkt, C9.pkt):
  python skyear_detect.py --preset v3 --session samples/0004_drone_181344_20s
  python skyear_detect.py --preset v4 --session DIR --out result.jsonl
Site calibration (record 3-5 min of background with NO drone at the venue first):
  python skyear_detect.py --preset v3 --session VENUE_BG --calibrate venue_thr.json
  python skyear_detect.py --preset v3 --session DIR --thr_file venue_thr.json
Live from the arrays (one UDP port per array):
  python skyear_detect.py --preset v3 --live --ports A8=5001,B2=5002,C9=5003 --thr_file venue_thr.json
All presets must be present locally.

Presets (CNN ensembles; --with_tree adds the gradient-boosted tree, which raised false alarms on real
site backgrounds in our tests, so it is off by default):
  v3        2 v3 CNNs (each trained with one drone held out). Session-tested; see results/.
  v3_final  3 CNNs, v3 settings, trained on ALL real data (the pipeline's final set). No held-out score.
  v4        2 v4 CNNs (realistic renderer + ESC-50 noise). About half the false alarms on noise clips,
            slightly lower drone-time coverage than v3/hybrid. Challenger, not promoted.
The bundled thresholds were calibrated on one Dec 7 frontyard background. Recalibrate at every new site.
"""
import argparse
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
PRESETS = {
    "v3": dict(models=["p2c_syn_s0.pt", "c2p_syn_s0.pt"], tree="tree_p2c_syn.pkl", thr="thr.json"),
    "v3_final": dict(models=["all_s0.pt", "all_s1.pt", "all_s2.pt"], tree="tree_all.pkl", thr="thr.json",
                     thr_tree="thr_with_tree.json"),
    "v4": dict(models=["p2c_v4_s0.pt", "c2p_v4_s0.pt"], tree="tree_p2c_v4.pkl", thr="thr.json"),
    # v3_final settings + Dec 17 field data. Much more sensitive (hexa 200 m, FPV_B) but 2 false alarms on the
    # Dec 17 generator background: optional, not the default (reports V5_RESULTS.md)
    "v5": dict(models=["all_v5_s0.pt", "all_v5_s1.pt"], tree=None, thr="thr.json"),
    # single-checkpoint versions (faster; bundled threshold is the ensemble's, so calibrate / use the slider)
    "v5_1": dict(models=["all_v5_s0.pt"], tree=None, thr="thr.json"),
    "v3_final_1": dict(models=["all_s0.pt"], tree=None, thr="thr.json"),
}


def mpath(preset, name):
    return os.path.join(ROOT, "models", preset, name)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", choices=sorted(PRESETS))
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--session", help="recording folder with A8.pkt, B2.pkt, C9.pkt")
    src.add_argument("--live", action="store_true", help="receive UDP from the arrays")
    ap.add_argument("--ports", default="A8=5001,B2=5002,C9=5003", help="live: one port per array")
    ap.add_argument("--duration", type=float, default=0.0, help="live: stop after N seconds (0 = forever)")
    ap.add_argument("--with_tree", action="store_true")
    ap.add_argument("--thr_file", help="threshold json from --calibrate (default: the preset's bundled one)")
    ap.add_argument("--calibrate", metavar="OUT_JSON", help="write a site threshold from a NO-drone recording")
    ap.add_argument("--hardened", action="store_true", help="alarm only if >=2 arrays agree on rotor f0")
    ap.add_argument("--out", help="also save every 0.5 s update as JSON lines")
    ap.add_argument("--quiet", action="store_true", help="print only alarm onsets and the summary")
    a = ap.parse_args()
    if not a.preset or not (a.session or a.live):
        ap.error("need --preset and one of --session / --live")
    p = PRESETS[a.preset]
    if a.with_tree:
        import numpy
        if int(numpy.__version__.split(".")[0]) < 2:
            sys.exit(f"ERROR: --with_tree needs numpy>=2 and scikit-learn>=1.9 (the trees were saved with them); "
                     f"this Python has numpy {numpy.__version__}. Use the CNN presets without --with_tree, or a "
                     "separate env: pip install -r requirements.txt")
    need = [mpath(a.preset, m) for m in p["models"]] + ([mpath(a.preset, p["tree"])] if a.with_tree else [])
    if not all(os.path.exists(f) for f in need):
        ap.error("Missing bundled weights. Extract the offline package again.")
    cmd_args = ["--model"] + [mpath(a.preset, m) for m in p["models"]]
    if a.with_tree:
        cmd_args += ["--tree", mpath(a.preset, p["tree"])]
    if a.hardened:
        cmd_args += ["--f0_consensus", "1"]

    if a.calibrate:
        if a.live:
            cmd = [sys.executable, os.path.join(ROOT, "code", "live.py"), *cmd_args, "--ports", a.ports,
                   "--calibrate", a.calibrate, "--duration", str(a.duration or 180)]
        else:
            cmd = [sys.executable, os.path.join(ROOT, "code", "infer.py"), *cmd_args, "--session", a.session,
                   "--calibrate", a.calibrate]
        print("calibrating (there must be NO drone in this recording) ...", file=sys.stderr)
        return subprocess.call(cmd)

    thr = a.thr_file
    if not thr:
        key = "thr_tree" if a.with_tree else "thr"
        if key not in p:
            sys.exit(f"ERROR: preset {a.preset} has no bundled threshold with --with_tree; run --calibrate first "
                     "and pass --thr_file")
        thr = mpath(a.preset, p[key])
        print(f"NOTE: using the bundled threshold {os.path.relpath(thr, ROOT)} (one Dec 7 frontyard background). "
              "Recalibrate at a new site.", file=sys.stderr)
    cmd_args += ["--thr_file", thr]
    if a.live:
        cmd = [sys.executable, os.path.join(ROOT, "code", "live.py"), *cmd_args, "--ports", a.ports]
        if a.duration:
            cmd += ["--duration", str(a.duration)]
    else:
        cmd = [sys.executable, os.path.join(ROOT, "code", "infer.py"), *cmd_args, "--session", a.session]

    out = open(a.out, "w") if a.out else None
    n = n_alarm = onsets = 0
    first = None
    states = {}
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True, bufsize=1)
    try:
        for line in proc.stdout:
            line = line.strip()
            if not line.startswith("{"):
                print(line)
                continue
            m = json.loads(line)
            if out:
                out.write(line + "\n")
            if "t_s" not in m:
                print(line)
                continue
            n += 1
            states[m["state"]] = states.get(m["state"], 0) + 1
            if m["alarm"]:
                n_alarm += 1
                first = m["t_avail_s"] if first is None else first
            if m["alarm_onset"]:
                onsets += 1
            if not a.quiet or m["alarm_onset"]:
                f0 = ", ".join(f"{d['f0_hz'][0]:.0f} Hz" for d in m["drones"] if d["f0_hz"])
                prob = f"{m['prob']:.2f}" if m["prob"] is not None else " -- "
                tag = ("DRONE ALARM" + (" (new)" if m["alarm_onset"] else "")) if m["alarm"] else "clear"
                print(f"t={m['t_avail_s']:7.2f}s  p={prob}  {tag:17s} state={m['state']:8s} "
                      f"wind={m['wind_index_db']:5.1f} dB" + (f"  count={m['drone_count']} f0: {f0}" if m["alarm"] and m["drone_count"] else ""),
                      flush=True)
    except KeyboardInterrupt:
        proc.terminate()
    rc = proc.wait()
    if out:
        out.close()
    if n:
        print(f"\nSUMMARY preset={a.preset}{' +tree' if a.with_tree else ''}: {n} updates ({n * 0.5:.1f} s), "
              f"alarm {n_alarm} updates ({100.0 * n_alarm / n:.1f}%), {onsets} alarm onset(s), "
              f"first alarm at {first if first is not None else '-'} s, states {states}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
