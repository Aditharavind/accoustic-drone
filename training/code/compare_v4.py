"""Session-level v4 vs smoothed V3 vs supervisor hybrid (CONTEXT.md sec. 12/13 promotion rule).

Reads runs/session_eval/*.json (made by post_v4.sh) and reports/hybrid_comparison.json (supervisor, read-only).
Writes reports/V4_SESSION_COMPARISON.md and .json. The decision is PROVISIONAL: a person reviews it.
"""
import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SE = os.path.join(ROOT, "runs", "session_eval")
HYB = os.path.join(ROOT, "reports", "hybrid_comparison.json")
FOLD_KEY = {"phantom_to_chinese": "p2c", "chinese_to_phantom": "c2p", "synth_to_real": "s2r"}


def load_ours(path):
    d = json.load(open(path))
    pv = (d.get("results") or {}).get("pooled_val")
    if not pv:
        return None
    s = pv["summary"]
    dr, bg = s["drones"], s["background"]
    if dr.get("pooled_window_coverage_frac") is None:  # older session_eval output without coverage fields
        return None
    bgr = [r for r in pv["sessions"] if r["label"] == "background" and not r["no_data"]]
    w = sum(r["bg_minutes_observed"] for r in bgr)
    fp = sum((r["frac_windows_above_thr"] or 0) * r["bg_minutes_observed"] for r in bgr) / w if w else None
    blind_pos = sum(round(r["blind_frac"] * r["n_steps"]) for r in pv["sessions"]
                    if r["label"] == "drone" and not r["no_data"])
    return dict(name=os.path.basename(path)[:-5], fold=FOLD_KEY[d["meta"]["fold"]],
                detector=d["meta"]["detector"], models=[m.get("path", m) if isinstance(m, dict) else m
                                                         for m in (d["meta"]["models"] or [])],
                thr=pv["thr_logit"], calib=d["split"]["val_background"],
                sessions_detected=dr["n_detected"], drone_sessions=dr["n_sessions"],
                alarm_coverage=dr.get("pooled_window_coverage_frac"), coverage_str=dr.get("pooled_window_coverage"),
                equal_weight=dr.get("session_equal_weight_coverage"), positive_blind=blind_pos,
                t_first_med_s=dr["median_time_to_first_alarm_s"],
                missed=sum((g["missed"] for g in dr["per_model"].values()), []),
                fa_onsets=bg["total_alarm_onsets"], fa_seconds=bg.get("false_alarm_seconds"),
                bg_minutes=round(bg["hours_observed"] * 60, 2), fp_frac=fp)


def main():
    hyb = json.load(open(HYB)) if os.path.exists(HYB) else {}
    ours = [o for o in (load_ours(p) for p in sorted(glob.glob(os.path.join(SE, "*.json")))) if o]
    L = ["# v4 session-level comparison (PROVISIONAL)", "",
         "Fixed thresholds from background-only calibration sessions. For p2c/c2p the calibration sessions are the "
         "ones in `reports/hybrid_comparison.json`. Window counts are overlapping 2 s windows at a 0.5 s hop, not "
         "independent trials, and are not comparable with clip-level F1. Coverage = alarm windows / all drone "
         "windows, unavailable windows included in the denominator.", ""]
    decision = {}
    for fk in ("p2c", "c2p", "s2r"):
        rows = [o for o in ours if o["fold"] == fk]
        ref = (hyb.get(fk) or {}).get("metrics") or {}
        if not rows and not ref:
            continue
        L += [f"## {fk}", "",
              "| detector | sessions | coverage | equal-weight | blind pos. | median first alarm | FA onsets | "
              "FA seconds | bg FP frac | bg min |", "|---|---|---|---|---|---|---|---|---|---|"]
        for k in ("v3", "v3_smoothed", "hybrid"):
            m = ref.get(k)
            if m:
                L.append(f"| {k} (supervisor) | {m['sessions_detected']}/{m['drone_sessions']} | "
                         f"{m['alarm_coverage']:.3f} ({m['positive_windows']} win) | - | {m['positive_blind']} | - | "
                         f"{m['false_alarm_onsets']} | - | {m['false_positive_fraction']:.4f} | "
                         f"{m['background_valid_minutes']:.2f} |")
        for o in rows:
            L.append(f"| {o['name']} | {o['sessions_detected']}/{o['drone_sessions']} | "
                     f"{o['alarm_coverage']:.3f} ({o['coverage_str']}) | {o['equal_weight']} | {o['positive_blind']} | "
                     f"{o['t_first_med_s']} s | {o['fa_onsets']} | {o['fa_seconds']} | "
                     f"{(o['fp_frac'] if o['fp_frac'] is not None else float('nan')):.4f} | {o['bg_minutes']} |")
        for o in rows:
            if o["missed"]:
                L.append(f"- {o['name']} missed: {', '.join(o['missed'])}")
        L.append("")
        v4 = [o for o in rows if o["name"].startswith("v4_")]
        comp = [ref[k] for k in ("v3_smoothed", "hybrid") if k in ref]
        if fk in ("p2c", "c2p") and v4 and comp:
            res = {}
            for o in v4:
                ok = (o["sessions_detected"] >= max(c["sessions_detected"] for c in comp)
                      and o["alarm_coverage"] > max(c["alarm_coverage"] for c in comp)
                      and o["fa_onsets"] <= min(c["false_alarm_onsets"] for c in comp)
                      and o["fp_frac"] is not None
                      and o["fp_frac"] <= min(c["false_positive_fraction"] for c in comp) + 0.002)
                res[o["name"]] = ok
                L.append(f"- rule check {o['name']}: {'BEATS' if ok else 'does not beat'} smoothed V3 and hybrid "
                         "(sessions >=, coverage >, FA onsets <=, bg FP frac <= +0.002)")
            decision[fk] = res
            L.append("")
    c2p_ok = [n for n, ok in decision.get("c2p", {}).items() if ok]
    p2c_ok = set(n.replace("c2p", "p2c") for n in c2p_ok) & {n for n, ok in decision.get("p2c", {}).items() if ok}
    if not decision.get("c2p"):
        verdict = "INCOMPLETE: no v4 c2p session evaluation found. Keep the supervisor hybrid as the demo detector."
    elif p2c_ok:
        verdict = (f"CANDIDATE FOR PROMOTION (provisional, needs human review): {sorted(p2c_ok)} beat smoothed V3 "
                   "and the hybrid on both directions. These test sessions were also used to choose, so they are "
                   "not an unbiased final claim. Check the ESC fold-5 confuser results from the pipeline before demoing.")
    elif c2p_ok:
        verdict = (f"MIXED: {c2p_ok} beat both on the Phantom (c2p) direction only. Keep the hybrid as primary; "
                   "v4 stays the challenger.")
    else:
        verdict = "NOT PROMOTED: v4 does not beat smoothed V3 and the hybrid on the Phantom (c2p) sessions. Keep the hybrid."
    L += ["## Verdict", "", verdict, ""]
    md = os.path.join(ROOT, "reports", "V4_SESSION_COMPARISON.md")
    open(md, "w").write("\n".join(L))
    json.dump(dict(rows=ours, decision=decision, verdict=verdict),
              open(md[:-3] + ".json", "w"), indent=1)
    print(verdict)
    return 0


if __name__ == "__main__":
    sys.exit(main())
