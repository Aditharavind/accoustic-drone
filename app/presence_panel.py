"""Presence and acoustic direction views shared by the live and recording tabs."""
import html
import json
import os
import time
from pathlib import Path

from bearing_view import CSS as RADAR_CSS, degrees, radar
from presence_client import ANGLE_DEMO, PRESET, PRESETS, SERVER, DEMO, Session, validate_route

DEMOS = [DEMO, ANGLE_DEMO]
LABELS = ["unknown", "background", "car", "bus", "truck", "motorcycle", "scooter", "auto-rickshaw", "phone music", "machinery", "generator", "drone + generator", "drone", "multi"]
NOTE = ("SkyEar 8 runs locally. Hybrid adds whine and spectral change. Field tests a new classifier trained with generator noise. Beam (experimental) adds bearings from 81 steered beams and a second model check on tracked directions. Hybrid and Field use repeated confirmation, traffic filtering and "
        "Kalman smoothing. Angles describe sound relative to the saved forward axis. The original DSP and math engine can request review without raising an alarm.")
HEAD = """
<script>
(() => {
 let previous = '', seen = 0;
 setInterval(() => {
   const panel = document.querySelector('[data-sk-update]');
   const dial = document.querySelector('[data-bearing-time]');
   if (dial && dial.dataset.bearingTime) {
     const stale = !panel || (panel.dataset.skUpdate===previous && Date.now()-seen>2300);
     dial.classList.toggle('sky-stale',stale);
   }
   if (!panel) { previous = ''; return; }
   if (panel.dataset.skUpdate !== previous) {
     previous = panel.dataset.skUpdate;
     seen = Date.now();
     panel.querySelector('.sk-decision').style.display='block';
     panel.querySelector('.sk-lost').style.display='none';
   } else if (Date.now() - seen > 2300) {
     panel.querySelector('.sk-decision').style.display='none';
     panel.querySelector('.sk-lost').style.display='block';
   }
 },250);
})();
</script>
"""
CSS = RADAR_CSS + """
#sky-setup, #sky-setup .sk-setup-card, .sk-main-grid .sk-panel {gap:4px!important}
#sky-setup .sk-setup-card {padding:3px 6px!important}
#sky-setup .html-container, .sk-main-grid .html-container {padding:4px!important}
#sky-setup .sk-h {margin:0!important}
#sky-setup .sk-setup-card .wrap {padding:0!important}
#sk-hdr .sector-card .sec-top {white-space:normal;line-height:1.3;font-size:11px}
.sk-main-grid .sk-arr-card {flex-wrap:wrap;gap:4px;}
.sk-main-grid .sk-arr-st {font-size:10px}

.sk8-message {border-radius:8px;margin:4px 0 8px;padding:16px 12px;text-align:center;border:1px solid var(--tone);background:color-mix(in srgb,var(--tone) 8%,#09120f)}
.sk8-message b {font:700 clamp(21px,2.1vw,34px)/1.25 'Chakra Petch',sans-serif;color:var(--tone);display:block;letter-spacing:.04em}
.sk8-message small {display:block;color:#c9d6cc;font-size:14px;margin-top:5px}
.sk8-run {font:600 12px/1.4 monospace;letter-spacing:.06em;color:#bad1bf;display:flex;gap:8px;flex-wrap:wrap;justify-content:space-between}
.sk8-strip {display:flex;gap:2px;height:38px;width:100%;margin:9px 0;border-radius:4px;overflow:hidden}
.sk8-strip span {flex:1;min-width:1px}
.sk8-info {color:#bccbbe;font-size:14px;margin:6px 0 10px;line-height:1.55}
.sk8-lbl {font:600 13px monospace;color:#a9c2b1;letter-spacing:.08em}
"""
COLORS = {True:"#ff6568",False:"#43d780",None:"#e4b05a"}


def color(row):
    return "#f6ae4a" if row.get("acoustic_review") else ("#859288" if row["drone_present"] is None else COLORS[row["drone_present"]])


def card(title, message, alert=None):
    return (f'<div class="sk8-message" style="--tone:{COLORS[alert]}">'
            f'<b>{html.escape(title)}</b><small>{html.escape(message)}</small></div>')


def standby(msg="Connect the arrays and press Start, or select a sample to replay.",preset=PRESET):
    return card(preset.upper()+"  ·  STANDBY", msg)


def banner(row):
    flag = row["drone_present"]
    mode = "REPLAY" if row["source"]=="replay" else "LIVE"
    if flag is None:
        title = "SIGNAL UNAVAILABLE"
        message = row.get("reason") or "Waiting for two seconds of usable audio."
        if any(b["status"]=="WARMING" for b in row["boards"].values()):
            message = "Filling the two-second audio window…"
    else:
        title = "DRONE DETECTED" if flag else "NO DRONE DETECTED"
        message = "Verify the sound source." if flag else "No active alert. Faint drones may be missed."
        if mode == "REPLAY":
            message = "Replay audio only."
    review = row.get("acoustic_review") and flag is False
    if flag and row.get("check_traffic"):
        message = "Strong low-angle sound. Check for engines or generators."
    if review:
        title = "POSSIBLE DRONE · REVIEW"
        message = "Acoustic checks agree. No SkyEar alarm. Verify the source."
    if row.get("hybrid_suppressed"):
        message = "Noise filter active. Check visually for quiet drones."
    if row.get("additional_detection"):
        message = "Additional model alert. Check the sound source."
    elif row.get("hybrid_status") == "ERROR":
        message = "SkyEar 8 only. Hybrid offline. " + message
    if row.get('steady_low_bearing'):
        message="Repeated low bearing. Verify the source before using this direction."
    beam = row.get("beam_status")
    if beam == "LEARNING":
        message = "Beam fan learning the site background, Hybrid decides meanwhile · " + message
    elif beam in ("ERROR", "TIMEOUT"):
        message = f"Beam fan {beam.lower()}, Hybrid decides · " + message
    if row.get("beam_track"):
        message = (f"Beam track {row['beam_azimuth_deg']:.0f}° · elevation {row['beam_elevation_deg']:.0f}° · "
                   f"{row['beam_plate']} · {row['beam_track_s']:.0f} s · {row.get('beam_support') or row['beam_class']} · ") + message
        others = [t for t in row.get("beam_tracks") or [] if t["azimuth_deg"] != row["beam_azimuth_deg"]]
        if others:
            message = "Other beam tracks " + ", ".join(f"{t['azimuth_deg']:.0f}°" for t in others) + " · " + message
    if row["state"]=="DEGRADED":
        message = "Reduced coverage · " + message
    detail = f'{mode} · {row["arrays_used"]}/3 arrays · {row["state"]} · {message}'
    if mode == "REPLAY":
        title = "REPLAY · "+title
    return (f'<div data-sk-update="{html.escape(row["utc"])}"><div class="sk-decision">'
            +card(title, detail, None if review or (row["state"]=="DEGRADED" and not flag) else flag)
            +'</div><div class="sk-lost" style="display:none">'
            +card("SIGNAL UNAVAILABLE","Updates stopped. Check the connection and restart.")
            +'</div></div>')


def timeline(rows, label="unknown", current=None):
    hist = list(rows)[-120:]
    colors = ["#23352b"]*(120-len(hist))+[color(r) for r in hist]
    bars = "".join(f'<span style="background:{c}"></span>' for c in colors)
    latency = f'{hist[-1]["proc_ms"]:.0f} ms processing' if hist else "Waiting"
    return (radar(current)+f'<div class="sk8-run"><span>PAST 60 SECONDS</span><span>{latency}</span></div>'
            f'<div class="sk8-strip">{bars}</div><div class="sk8-run">'
            '<span style="color:#ff777b">● Detected</span><span style="color:#43d780">● No alert</span>'
            '<span style="color:#f6ae4a">● Review</span><span style="color:#acb6af">● Unavailable</span></div>'
            f'<div class="sk8-info">Observer label · {html.escape(label)}</div>')


def summary(rows):
    usable = [r for r in rows if r["drone_present"] is not None]
    positive = [r for r in usable if r["drone_present"]]
    if not usable:
        verdict = "Signal unavailable"
    elif positive:
        verdict = f"Drone detected · first alert at {positive[0]['t_s']:.1f} s"
    else:
        verdict = "No drone detected"
    reviews = sum(bool(r.get("acoustic_review")) for r in usable)
    directions = [r for r in usable if r.get("spatial_valid")]
    if reviews and not positive:
        verdict = "Possible drone · acoustic review only"
    location = ""
    if directions:
        az, el = degrees(directions[-1])
        location = f" · Last sound at {directions[-1]['t_s']:.1f} s · azimuth {az} · elevation {el}"
    monitored = [r for r in usable if r.get("whine_score") is not None]
    if monitored:
        count=sum(r["whine_status"]=="PERSISTENT" for r in monitored)
        added=sum(bool(r.get('additional_detection')) for r in monitored)
        location+=f" · Sustained tone on {count}/{len(monitored)} updates · {added} extra hybrid updates"
    beamed = [r for r in usable if r.get("beam_status") == "READY"]
    if beamed:
        tracks = [r for r in beamed if r.get("beam_track")]
        agree = sum(bool(r.get("beam_decision")) == bool(r.get("hybrid_decision")) for r in beamed)
        location += f" · Beam track on {len(tracks)}/{len(beamed)} ready updates · Hybrid agrees on {agree}/{len(beamed)}"
        extra = sum(bool(r.get("beam_decision")) and not r.get("hybrid_decision") for r in beamed)
        if extra:
            location += f" · Beam alerts without Hybrid on {extra}/{len(beamed)}"
        if tracks:
            location += f" · last beam bearing {tracks[-1]['beam_azimuth_deg']:.0f}°"
    starts = sum(r["alarm_onset"] for r in usable)
    return (f"### {verdict}\n\n{len(positive)}/{len(usable)} usable updates active · "
            f"{starts} alert start{'s' if starts != 1 else ''} · {len(rows)-len(usable)} unavailable updates · {reviews} review updates{location}")


def table(rows):
    return [[r["t_s"],"—","REVIEW" if r.get("acoustic_review") else "ALERT · CHECK TRAFFIC" if r.get("check_traffic") else {True:"DETECTED",False:"No alert",None:"Unavailable"}[r["drone_present"]],
             r["state"],*degrees(r),"—","—",r.get("tone_hz") or "—","—"] for r in rows]


def update_event(events, row):
    review = row.get("acoustic_review",False)
    if not row["drone_present"] and not review:
        return
    clock = time.strftime("%I:%M:%S %p")
    reason = row.get("preset",PRESET)+" · "+row["source"]+(" · review only" if review else "")
    if (row["alarm_onset"] or not events or events[-1].get("why") != reason
            or events[-1].get("last_update") != row["t_s"]-.5):
        events.append(dict(start=clock, t0=row["t_s"], why=reason))
    current = events[-1]
    if row.get("spatial_valid"):
        az, el = degrees(row)
        current.update(az=az.rstrip("°"), el=el.rstrip("°"), tone=row.get("tone_hz"))
    current.update(last_update=row["t_s"],end=clock, dur=round(row["t_s"]-current["t0"]+.5,1))


def log_file(folder, source):
    path = Path(folder)/f"{source}_skyear8_{time.strftime('%Y%m%d_%H%M%S')}_{time.time_ns()%1000000:06d}.jsonl"
    fd = os.open(path, os.O_WRONLY|os.O_CREAT|os.O_EXCL, 0o600)
    return path, os.fdopen(fd,"w",buffering=1)


def log(f, row):
    f.write(json.dumps(row,allow_nan=False,separators=(",",":"))+"\n")


def chart(rows, plt):
    fig, ax = plt.subplots(figsize=(10,2.3))
    fig.patch.set_facecolor("#121b14")
    ax.set_facecolor("#0e1610")
    t=[r["t_s"] for r in rows]
    ax.scatter(t,[-1 if r["drone_present"] is None else .5 if r.get("acoustic_review") else int(r["drone_present"]) for r in rows],
               c=[color(r) for r in rows],s=14,marker="s")
    ax.set_yticks([-1,0,.5,1],["Unavailable","No alert","Review","Detected"])
    ax.set_ylim(-1.45,1.45)
    ax.tick_params(colors="#c5d9cb")
    ax.set_xlabel("Recording time (s)",color="#c5d9cb")
    ax.grid(alpha=.12)
    fig.tight_layout()
    plt.close(fig)
    return fig
