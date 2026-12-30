#!/usr/bin/env python3
"""SkyEar360 tactical UI (local only). Start with SkyEar360.bat and open http://127.0.0.1:7864

Tabs: Live monitor | Test recording | Calibrate from recording | Event history | System settings.
SkyEar 8 runs on this PC. Other presets use the original local detector.
"""
import base64
import contextlib
import collections
import glob
import json
import math
import os
import signal
import subprocess
import sys
import threading
import time
import urllib.parse
import zipfile

os.environ["GRADIO_ANALYTICS_ENABLED"]="False"
os.environ["HF_HUB_OFFLINE"]="1"
os.environ["SKYEAR_NO_BROWSER"]="1"
import gradio as gr
import presence_panel as pp
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402
from matplotlib.offsetbox import AnnotationBbox, OffsetImage  # noqa: E402

TACTICAL_CMAP = LinearSegmentedColormap.from_list(
    "tactical_spec",
    ["#0c1a22", "#132e3c", "#1c4d59", "#287469", "#4ea363", "#b8d044", "#f5c231", "#f08c24"],
)

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from skyear_detect import PRESETS, mpath  # noqa: E402

CAL_DIR = os.path.join(ROOT, "calibrations")
os.makedirs(CAL_DIR, exist_ok=True)
PY = sys.executable
BUNDLED = "bundled (frontyard, Dec 17; recalibrate at a new site)"

# Tactical dark-olive palette
INK, INK2, GRID, AXIS = "#d7e4d9", "#839989", "#223127", "#364a3b"
PANEL_BG = "#121b14"
PLOT_BG = "#0e1610"
plt.rcParams.update({
    "figure.facecolor": PANEL_BG,
    "axes.facecolor": PLOT_BG,
    "savefig.facecolor": PANEL_BG,
    "text.color": INK,
    "axes.labelcolor": INK2,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "font.family": "sans-serif",
})

# Configurable header metadata
ORG = os.environ.get("SKYEAR_ORG", "LOCAL ACOUSTIC MONITOR")
SITE = os.environ.get("SKYEAR_SITE", "FIELD TEST")
NODE = os.environ.get("SKYEAR_NODE", "ARRAY 01")
CMD_CODE = os.environ.get("SKYEAR_CMD", "OFFLINE")
CMD_FRONT = os.environ.get("SKYEAR_FRONT", "LOCAL CPU")
STATE_NODE = os.environ.get("SKYEAR_STATE_NODE", "A8 / B2 / C9")

SERIES = {"A8": "#4ea1ff", "B2": "#f5a524", "C9": "#30e86c"}
PROB = "#30e86c"
CRIT, BLIND_GRAY = "#e5484d", "#8d9991"
START_TIME_STR = time.strftime("%I:%M %p")


# ------------------------------------------------------------------ tactical SVG assets
ASSETS_DIR = os.path.join(ROOT, "assets")
EXPORT_DIR = os.path.join(ROOT, "logs", "exports")
os.makedirs(EXPORT_DIR, exist_ok=True)


def _img_data_uri(path: str) -> str:
    if not os.path.exists(path):
        return ""
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("ascii")
    ext = os.path.splitext(path)[1].lstrip(".").lower() or "png"
    return f"data:image/{ext};base64,{b64}"


IHUB_LOGO_PATH = os.path.join(ASSETS_DIR, "ihub_logo_dark.png")
DRONE_ICON_PATH = os.path.join(ASSETS_DIR, "drone_detected_icon.png")
IHUB_LOGO_URI = _img_data_uri(IHUB_LOGO_PATH)
DRONE_ICON_URI = _img_data_uri(DRONE_ICON_PATH)
DRONE_ICON_ARR = plt.imread(DRONE_ICON_PATH) if os.path.exists(DRONE_ICON_PATH) else None


def _svg_data_uri(svg: str) -> str:
    return "data:image/svg+xml;utf8," + urllib.parse.quote(svg.strip(), safe="")


# Seamless pixelated digital woodland military camouflage tile
_CAMO_SVG = """<svg xmlns="http://www.w3.org/2000/svg" width="96" height="64" viewBox="0 0 96 64" shape-rendering="crispEdges">
<rect width="96" height="64" fill="#233020"/>
<rect x="0" y="0" width="16" height="8" fill="#172116"/><rect x="16" y="4" width="12" height="8" fill="#3b4b31"/>
<rect x="28" y="0" width="20" height="8" fill="#1a2418"/><rect x="48" y="0" width="16" height="12" fill="#4f5c3d"/>
<rect x="64" y="4" width="12" height="8" fill="#2c3b26"/><rect x="76" y="0" width="20" height="8" fill="#172116"/>
<rect x="8" y="8" width="16" height="12" fill="#5b6645"/><rect x="24" y="12" width="16" height="8" fill="#182217"/>
<rect x="40" y="8" width="12" height="12" fill="#32422b"/><rect x="56" y="12" width="20" height="8" fill="#686d4d"/>
<rect x="76" y="8" width="16" height="12" fill="#394930"/><rect x="0" y="16" width="12" height="12" fill="#2d3c27"/>
<rect x="12" y="20" width="20" height="8" fill="#162016"/><rect x="32" y="20" width="16" height="12" fill="#525f40"/>
<rect x="48" y="20" width="12" height="8" fill="#1a2519"/><rect x="60" y="20" width="16" height="12" fill="#2d3d28"/>
<rect x="76" y="20" width="20" height="8" fill="#182217"/><rect x="4" y="28" width="16" height="8" fill="#485639"/>
<rect x="20" y="28" width="12" height="12" fill="#2c3a25"/><rect x="36" y="32" width="20" height="8" fill="#162016"/>
<rect x="56" y="28" width="12" height="12" fill="#63694a"/><rect x="68" y="32" width="16" height="8" fill="#3b4c32"/>
<rect x="84" y="28" width="12" height="12" fill="#4c593b"/><rect x="0" y="36" width="16" height="12" fill="#172116"/>
<rect x="16" y="40" width="16" height="8" fill="#676c4d"/><rect x="32" y="40" width="12" height="12" fill="#2e3e29"/>
<rect x="44" y="40" width="16" height="8" fill="#415135"/><rect x="60" y="40" width="20" height="12" fill="#182217"/>
<rect x="80" y="40" width="16" height="8" fill="#33432c"/><rect x="8" y="48" width="20" height="8" fill="#38482f"/>
<rect x="28" y="48" width="16" height="12" fill="#162016"/><rect x="44" y="48" width="16" height="8" fill="#5d6747"/>
<rect x="60" y="52" width="16" height="12" fill="#3e4e34"/><rect x="76" y="48" width="20" height="8" fill="#283723"/>
<rect x="0" y="56" width="16" height="8" fill="#4a583a"/><rect x="16" y="56" width="16" height="8" fill="#2a3924"/>
<rect x="40" y="56" width="20" height="8" fill="#172116"/><rect x="76" y="56" width="20" height="8" fill="#525e40"/>
</svg>"""
CAMO_URI = _svg_data_uri(_CAMO_SVG)


def _flag_svg(cls="sk-flag") -> str:
    spokes = "".join(
        f'<line x1="45" y1="30" x2="{45 + 7.2 * math.cos(i * math.pi / 12):.2f}" '
        f'y2="{30 + 7.2 * math.sin(i * math.pi / 12):.2f}" stroke="#0a2472" stroke-width="0.65"/>'
        for i in range(24)
    )
    return (
        f'<svg class="{cls}" viewBox="0 0 90 60" xmlns="http://www.w3.org/2000/svg">'
        f'<rect width="90" height="20" y="0" fill="#FF9933"/>'
        f'<rect width="90" height="20" y="20" fill="#FFFFFF"/>'
        f'<rect width="90" height="20" y="40" fill="#138808"/>'
        f'<circle cx="45" cy="30" r="7.5" fill="none" stroke="#0a2472" stroke-width="1.15"/>'
        f'<circle cx="45" cy="30" r="1.4" fill="#0a2472"/>{spokes}</svg>'
    )


EMBLEM_SVG = """<svg class="sk-emblem" viewBox="0 0 80 80" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <linearGradient id="goldg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#e3cf94"/>
      <stop offset="50%" stop-color="#bfa360"/>
      <stop offset="100%" stop-color="#876f3a"/>
    </linearGradient>
  </defs>
  <!-- Crossed swords -->
  <g stroke="url(#goldg)" stroke-linecap="round" fill="none">
    <path d="M16 64 L64 16" stroke-width="2.8"/>
    <path d="M64 64 L16 16" stroke-width="2.8"/>
    <path d="M12 58 L22 68" stroke-width="2.4"/>
    <path d="M68 58 L58 68" stroke-width="2.4"/>
  </g>
  <!-- Laurel wreath / wings -->
  <path d="M22 52 C14 42 15 28 26 20 M58 52 C66 42 65 28 54 20" fill="none" stroke="url(#goldg)" stroke-width="2.2" stroke-dasharray="3 2"/>
  <!-- Shield + Ashoka-inspired crest -->
  <path d="M40 16 L52 22 L50 42 C49 50 40 57 40 57 C40 57 31 50 30 42 L28 22 Z" fill="#1a241b" stroke="url(#goldg)" stroke-width="2"/>
  <!-- Crown / Capital -->
  <path d="M33 22 L35 12 L40 15 L45 12 L47 22 Z" fill="url(#goldg)"/>
  <!-- Radar arcs inside shield -->
  <circle cx="40" cy="36" r="3" fill="url(#goldg)"/>
  <path d="M33 36 A7 7 0 0 1 47 36" fill="none" stroke="url(#goldg)" stroke-width="1.5"/>
  <path d="M30 33 A11 11 0 0 1 50 33" fill="none" stroke="url(#goldg)" stroke-width="1.3" opacity=".8"/>
  <!-- Ribbon -->
  <path d="M24 62 Q40 69 56 62" fill="none" stroke="url(#goldg)" stroke-width="2.4"/>
</svg>"""

# Crisp purpose-built inline tactical SVG icons
ICO_RADIO = '<svg class="sk-ico" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.4"><circle cx="8" cy="8" r="1.5" fill="currentColor"/><path d="M5.2 5.2a4 4 0 0 0 0 5.6M10.8 5.2a4 4 0 0 1 0 5.6M3 3a7 7 0 0 0 0 10M13 3a7 7 0 0 1 0 10"/></svg>'
ICO_ARR_OK = '<svg class="sk-ico-md" viewBox="0 0 20 20" fill="none" stroke="#39ec75" stroke-width="1.5" stroke-linecap="round"><rect x="7.5" y="4" width="5" height="8" rx="2.5" fill="rgba(57,236,117,.18)"/><path d="M5 10.5a5 5 0 0 0 10 0M10 15.5v2.5M7.5 18h5"/><path d="M3.2 5.5a7.5 7.5 0 0 0 0 7M16.8 5.5a7.5 7.5 0 0 1 0 7" opacity=".85"/></svg>'
ICO_ARR_OFF = '<svg class="sk-ico-md" viewBox="0 0 20 20" fill="none" stroke="#ff5a5f" stroke-width="1.5" stroke-linecap="round"><rect x="7.5" y="4" width="5" height="8" rx="2.5" fill="rgba(255,90,95,.14)"/><path d="M5 10.5a5 5 0 0 0 10 0M10 15.5v2.5M7.5 18h5" opacity=".55"/><path d="M3 17 17 3" stroke="#ff5a5f" stroke-width="1.9"/></svg>'
ICO_WARN = '<svg class="sk-ico" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5"><path d="M8 2.2 14.2 13H1.8L8 2.2Z"/><path d="M8 6.2v3.3M8 11.4v.4"/></svg>'
ICO_CLOCK = '<svg class="sk-ico" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.4"><circle cx="8" cy="8" r="6"/><path d="M8 4.6V8l2.4 1.5"/></svg>'
ICO_STATUS = '<svg class="sk-ico" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.4"><circle cx="8" cy="8" r="6"/><path d="M4.5 8h2l1.2-2.5L9.2 10l1.1-2h1.7"/></svg>'
ICO_WARN_LG = '<svg style="width:36px;height:36px;vertical-align:-6px;margin-right:10px" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linejoin="round"><path d="M12 3 22 20H2L12 3Z"/><path d="M12 9.5v4.5"/><circle cx="12" cy="17" r=".8" fill="currentColor"/></svg>'
ICO_SHIELD_OK = '<svg style="width:36px;height:36px;vertical-align:-7px;margin-right:10px" viewBox="0 0 24 24" fill="none" stroke="#39ec75" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 2.5 20 6v6c0 5-3.4 8.5-8 9.8C7.4 20.5 4 17 4 12V6l8-3.5Z" fill="rgba(57,236,117,.14)"/><path d="m8.5 12.2 2.4 2.4 4.8-5.2"/></svg>'
ICO_FREQ = '<svg class="sk-ico" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.4"><path d="M2 8h2l1.5-4 2 8 2-6 1.5 2H14"/></svg>'
ICO_COMPASS = '<svg class="sk-ico" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.35"><circle cx="8" cy="8" r="6"/><polygon points="8,3.6 9.8,8.2 8,12.4 6.2,8.2" fill="currentColor" opacity=".8"/></svg>'
ICO_ELEV = '<svg class="sk-ico" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round"><path d="M3 13h10M3 13V3"/><path d="M3 13 11.5 5.5"/><path d="M7.5 13a4.5 4.5 0 0 0-1.3-3.2"/></svg>'
ICO_SETUP_MODEL = '<svg class="sk-ico" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.35"><rect x="4.5" y="4.5" width="7" height="7" rx="1.2"/><path d="M6.5 2v2.5M9.5 2v2.5M6.5 11.5V14M9.5 11.5V14M2 6.5h2.5M2 9.5h2.5M11.5 6.5H14M11.5 9.5H14"/></svg>'
ICO_SETUP_CPU = '<svg class="sk-ico" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.35"><rect x="3" y="3" width="10" height="10" rx="2"/><circle cx="8" cy="8" r="2.2"/><path d="M8 3v1.5M8 11.5V13M3 8h1.5M11.5 8H13"/></svg>'
ICO_SETUP_SRC = '<svg class="sk-ico" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.35"><circle cx="8" cy="8" r="6"/><polygon points="6.6,5.2 11.2,8 6.6,10.8" fill="currentColor"/></svg>'
ICO_SETUP_ARRAYS = '<svg class="sk-ico" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.35"><circle cx="8" cy="3.2" r="1.7"/><circle cx="3.5" cy="12" r="1.7"/><circle cx="12.5" cy="12" r="1.7"/><path d="M7 4.7 4.4 10.4M9 4.7l2.6 5.7M5.2 12h5.6" opacity=".75"/></svg>'
ICO_SETUP_REPLAY = '<svg class="sk-ico" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.35" stroke-linecap="round"><path d="M3.5 8a4.5 4.5 0 1 1 1.3 3.2"/><path d="M2.5 5.5v3h3"/></svg>'
ICO_DL_RAW = '<svg class="sk-ico" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.35" stroke-linecap="round"><path d="M2 8h2l1.2-3 1.8 6 1.6-4 1.2 1H14"/><path d="M8 10.5v4M6 12.8 8 14.8l2-2"/></svg>'
ICO_DL_LOG = '<svg class="sk-ico" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.35" stroke-linecap="round"><path d="M4 2.2h5.5L12.5 5v8.8H4z"/><path d="M6 7.5h4.5M6 10h3.5"/></svg>'


def _lbl(ico: str, text: str) -> str:
    return f'<div class="sk-field-lbl">{ico}<span>{text}</span></div>'


# ------------------------------------------------------------------ helpers
def sessions():
    out = []
    for d in sorted(glob.glob(os.path.join(ROOT, "samples", "*"))) + sorted(glob.glob(os.path.join(ROOT, "venue", "*"))):
        if all(os.path.exists(os.path.join(d, f"{a}.pkt")) for a in ("A8", "B2", "C9")):
            out.append(os.path.relpath(d, ROOT))
    return out


def cal_files():
    return [BUNDLED] + sorted(os.path.basename(f) for f in glob.glob(os.path.join(CAL_DIR, "*.json")))


def resolve_session(choice, custom):
    p = (custom or "").strip() or (choice or "")
    if not p or p.startswith("None"):
        raise gr.Error("Pick a sample or type a recording folder path.")
    p = p if os.path.isabs(p) else os.path.join(ROOT, p)
    p = os.path.expanduser(p)
    missing = [a for a in ("A8", "B2", "C9") if not os.path.exists(os.path.join(p, f"{a}.pkt"))]
    if len(missing) == 3:
        raise gr.Error(f"No A8.pkt / B2.pkt / C9.pkt in {p}")
    return p, missing


def model_args(preset, with_tree, hardened):
    p = PRESETS[preset]
    if with_tree and not p.get("tree"):
        raise gr.Error(f"Preset {preset} has no tree model. Untick the tree option.")
    need = [mpath(preset, m) for m in p["models"]] + ([mpath(preset, p["tree"])] if with_tree else [])
    if not all(os.path.exists(f) for f in need):
        raise gr.Error("Incomplete model files. Extract the entire offline package again.")
    args = ["--model"] + [mpath(preset, m) for m in p["models"]]
    if with_tree:
        args += ["--tree", mpath(preset, p["tree"])]
    if hardened:
        args += ["--f0_consensus", "1"]
    return args


def thr_path(preset, with_tree, cal):
    """Return (path, warning). A threshold only fits the model set it was calibrated with."""
    if cal and cal != BUNDLED:
        f = os.path.join(CAL_DIR, cal)
        meta = json.load(open(f))
        w = ""
        if meta.get("preset") and (meta["preset"] != preset or bool(meta.get("with_tree")) != bool(with_tree)):
            w = (f"WARNING: {cal} was calibrated for preset {meta['preset']}{' +tree' if meta.get('with_tree') else ''}, "
                 f"not {preset}{' +tree' if with_tree else ''}. The false-alarm rate will be wrong.")
        return f, w
    key = "thr_tree" if with_tree else "thr"
    if key not in PRESETS[preset]:
        raise gr.Error(f"Preset {preset} has no bundled threshold with trees. Calibrate first (tab 2).")
    return mpath(preset, PRESETS[preset][key]), ""


def sigmoid(x):
    return 1 / (1 + math.exp(-x))


def spans(ts, flags, hop=0.5):
    out, start = [], None
    for t, f in zip(ts, flags):
        if f and start is None:
            start = t - hop
        if not f and start is not None:
            out.append((start, t - hop))
            start = None
    if start is not None:
        out.append((start, ts[-1]))
    return out


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=8.5)
    ax.grid(axis="y", color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)


def plot_prob(rows, thr_logit, title):
    fig, ax = plt.subplots(figsize=(10, 3.0), dpi=110)
    _style(ax)
    if rows:
        t = [r["t_avail_s"] for r in rows]
        p = [r["prob"] if r["prob"] is not None else float("nan") for r in rows]
        for a, b in spans(t, [r["alarm"] for r in rows]):
            ax.axvspan(a, b, color=CRIT, alpha=0.14, linewidth=0)
        for a, b in spans(t, [r["state"] == "BLIND" for r in rows]):
            ax.axvspan(a, b, color=BLIND_GRAY, alpha=0.25, linewidth=0, hatch="//")
        ax.plot(t, p, color=PROB, linewidth=2, label="drone probability (3 arrays fused)")
        ax.set_xlim(0, max(t[-1], 1))
    if thr_logit is not None:
        pt = sigmoid(thr_logit)
        ax.axhline(pt, color=INK2, linewidth=1.2, linestyle=(0, (4, 3)))
        ax.text(ax.get_xlim()[1], pt, f" threshold {pt:.2f}", va="center", ha="left", color=INK2, fontsize=9)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("probability", color=INK2, fontsize=9)
    ax.set_xlabel("time (s)", color=INK2, fontsize=9)
    ax.set_title(title, loc="left", color=INK, fontsize=10.5)
    from matplotlib.patches import Patch
    h = [plt.Line2D([], [], color=PROB, linewidth=2, label="drone probability"),
         Patch(facecolor=CRIT, alpha=0.25, label="ALARM"),
         Patch(facecolor=BLIND_GRAY, alpha=0.35, hatch="//", label="BLIND (no data)")]
    ax.legend(handles=h, loc="upper left", bbox_to_anchor=(0, -0.24), ncol=3, frameon=False, fontsize=8.5,
              labelcolor=INK2)
    fig.tight_layout()
    return fig


def plot_arrays(rows):
    fig, ax = plt.subplots(figsize=(10, 2.6), dpi=110)
    _style(ax)
    if rows:
        t = [r["t_avail_s"] for r in rows]
        for arr, col in SERIES.items():
            y = [sigmoid(r["per_array"][arr]) if r.get("per_array", {}).get(arr) is not None else float("nan")
                 for r in rows]
            if all(v != v for v in y):
                continue
            ax.plot(t, y, color=col, linewidth=2, label=arr)
            last = next((v for v in reversed(y) if v == v), None)
            if last is not None:
                ax.text(t[-1], last, f" {arr}", color=INK, fontsize=9, va="center")
        ax.set_xlim(0, max(t[-1], 1))
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("probability", color=INK2, fontsize=9)
    ax.set_xlabel("time (s)", color=INK2, fontsize=9)
    ax.set_title("Per array", loc="left", color=INK, fontsize=10.5)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.26), ncol=3, frameon=False, fontsize=8.5, labelcolor=INK2)
    fig.tight_layout()
    return fig


def _standby_spectrogram():
    """Deterministic low-level tactical noise-floor preview shown before START is pressed."""
    rng = np.random.default_rng(360)
    ny, nx = 96, 120
    y = np.linspace(0, 1, ny)[:, None]
    x = np.linspace(0, 1, nx)[None, :]
    base = 1.8 * np.exp(-3.2 * y) + rng.normal(0, 0.7, (ny, nx))
    # Subtle horizontal ambient bands + faint vertical transients matching tactical waterfall look
    for f_pos, amp in [(0.04, 8.0), (0.14, 3.2), (0.28, 2.8), (0.44, 2.2), (0.61, 1.6)]:
        base += amp * np.exp(-((y - f_pos) / 0.014) ** 2) * (0.65 + 0.35 * np.sin(x * 9 + f_pos * 20))
    for t_pos, w, h in [(0.24, 0.012, 5.2), (0.37, 0.015, 6.4), (0.49, 0.018, 5.8), (0.63, 0.014, 4.4)]:
        base += h * np.exp(-((x - t_pos) / w) ** 2) * np.exp(-1.6 * y)
    return np.clip(base, 0, 15)


def plot_acoustic_panel(rows=None, now=None):
    """3-part tactical display: Spectrogram/Waterfall + 360-deg Azimuth Polar Radar + 0-90 deg Elevation Arc."""
    fig = plt.figure(figsize=(11.8, 5.4), dpi=115, facecolor=PANEL_BG)
    gs = GridSpec(1, 3, width_ratios=[.88, 1.52, .57], wspace=0.16, left=0.075, right=0.975, top=0.89, bottom=0.15)

    # --- 1. Left: Acoustic Spectrogram / Waterfall
    ax = fig.add_subplot(gs[0, 0])
    ax.set_facecolor(PLOT_BG)
    for sp in ("top", "right"):
        ax.spines[sp].set_color("#223127")
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=7.5, length=3)

    rr = [r for r in (rows or [])[-120:] if r.get("spec")]
    if rr:
        lo, hi = rr[-1].get("spec_range", (20.0, 7000.0))
        nb = len(rr[-1]["spec"])
        S = np.array([r["spec"] if len(r["spec"]) == nb else [np.nan] * nb for r in rr]).T
        fe = np.geomspace(lo, hi, nb + 1)
        te = np.arange(-len(rr), 1) * 0.5
        ax.pcolormesh(te, fe, S, cmap=TACTICAL_CMAP, vmin=0, vmax=14, shading="flat")
        ax.set_yscale("log")
        ax.set_yticks([50, 200, 500, 1000, 2000, 5000])
        ax.set_yticklabels(["50 Hz", "200 Hz", "500 Hz", "1 kHz", "2 kHz", "5 kHz"])
        ax.set_xlim(te[0], 0)
        ax.set_xlabel("seconds ago", color=INK2, fontsize=7.5)
    else:
        S = _standby_spectrogram()
        ax.imshow(S, origin="lower", aspect="auto", cmap=TACTICAL_CMAP, vmin=0, vmax=13, extent=[0, 20, 0, 20])
        ax.set_yticks([0, 5, 10, 15, 20])
        ax.set_yticklabels(["0 kHz", "5 kHz", "10 kHz", "15 kHz", "20 kHz"])
        ax.set_xticks([0, 5, 10, 15, 20])
        ax.set_xticklabels(["0", "5 kHz", "10 kHz", "15 kHz", "20 kHz"])
        ax.grid(color="#2a3d30", alpha=0.35, linewidth=0.5)

    # --- 2. Middle: 360-deg Polar Azimuth Radar + Array Nodes + Detected Drone Target Icon
    axp = fig.add_subplot(gs[0, 1], projection="polar")
    axp.set_facecolor(PLOT_BG)
    axp.set_theta_zero_location("N")
    axp.set_theta_direction(-1)
    angles_deg = list(range(0, 360, 30))
    axp.set_thetagrids(angles_deg, labels=[f"{a}°" for a in angles_deg], fontsize=7, color="#8fa696")
    axp.set_ylim(0, 1.0)
    axp.set_yticks([0.25, 0.5, 0.75, 1.0])
    axp.set_yticklabels(["", "", "", ""])
    axp.grid(color="#293b2e", linewidth=0.75, linestyle="-")
    axp.spines["polar"].set_color("#364a3b")
    axp.spines["polar"].set_linewidth(1.0)

    axp.text(math.radians(96), 0.28, "-45 dB", color="#839989", fontsize=6, ha="center", va="center")
    axp.text(math.radians(96), 0.62, "-15 dB", color="#839989", fontsize=6, ha="center", va="center")
    axp.text(math.radians(96), 0.94, "0 dB", color="#839989", fontsize=6, ha="center", va="center")

    alive = set((now or {}).get("arrays_alive") or [])
    per_arr = (now or {}).get("per_array") or {}
    nov_arr = (now or {}).get("novelty_per_array") or {}
    nodes = [
        ("A8", "ARRAY 1 (A8)", 0, 0.54, (0, 12)),
        ("B2", "ARRAY 2 (B2)", 120, 0.54, (0, -12)),
        ("C9", "ARRAY 3 (C9)", 240, 0.54, (0, -12)),
    ]
    for key, label, deg, rad, offset in nodes:
        th = math.radians(deg)
        ok = (key in alive) if now is not None else bool(ARRAY_LINK_STATE.get(key))
        lg = per_arr.get(key)
        nv = nov_arr.get(key)
        hot = (nv is not None and nv > LIVE.get("nov_thr", 3.2)) or (lg is not None and sigmoid(lg) > LIVE.get("thr", 0.98))
        ring_col = "#ff5a5f" if hot else ("#30e86c" if ok else "#c94a4f")
        fill_col = "#3a1618" if hot else ("#163d23" if ok else "#261516")

        if ok or hot:
            axp.scatter([th], [rad], s=220, color=ring_col, alpha=0.18, zorder=4)
        axp.scatter([th], [rad], s=80, facecolor=fill_col, edgecolor=ring_col, linewidth=1.5, zorder=5)
        axp.scatter([th], [rad], s=14, color=ring_col, zorder=6)

        sub = f"\n{sigmoid(lg):.2f}" if lg is not None else ("\nCONNECTED" if ok else "\nNOT DETECTED")
        axp.annotate(
            f"{label}{sub}",
            xy=(th, rad),
            xytext=offset,
            textcoords="offset points",
            ha="center",
            va="center",
            fontsize=6.3,
            fontweight="bold",
            color="#d7e4d9" if ok else "#d98285",
            zorder=7,
        )

    alarm_on = bool((now or {}).get("alarm"))
    az_deg = (now or {}).get("azimuth_deg")
    el_deg = (now or {}).get("elevation_deg")
    loc_conf = (now or {}).get("loc_confidence") or 0.0

    # Plot bearing vector & Nano Banana drone icon on polar radar when drone detected
    if alarm_on and az_deg is not None:
        az_rad = math.radians(az_deg)
        # Radial distance: closer to center for high elevation (overhead), outer ring for low horizon
        r_target = max(0.28, min(0.86, 0.86 - 0.52 * ((el_deg if el_deg is not None else 25.0) / 90.0)))
        axp.plot([az_rad, az_rad], [0.0, r_target], color="#ff4d52", linewidth=2.0, alpha=0.85, zorder=8)
        # Subtle wedge highlight around bearing
        wedge = np.linspace(az_rad - math.radians(10), az_rad + math.radians(10), 16)
        axp.fill_between(wedge, 0.0, 0.96, color="#ff4d52", alpha=0.12, zorder=3)
        if DRONE_ICON_ARR is not None:
            im = OffsetImage(DRONE_ICON_ARR, zoom=0.25)
            ab = AnnotationBbox(im, (az_rad, r_target), frameon=False, zorder=10)
            axp.add_artist(ab)
        else:
            axp.scatter([az_rad], [r_target], s=160, color="#ff4d52", marker="X", zorder=10)
        axp.annotate(
            f"DRONE {az_deg:.0f}°",
            xy=(az_rad, r_target),
            xytext=(0, -19),
            textcoords="offset points",
            ha="center",
            va="top",
            fontsize=6.8,
            fontweight="bold",
            color="#ff8588",
            bbox=dict(boxstyle="round,pad=0.2", fc="#2a0d0f", ec="#ff4d52", lw=0.8),
            zorder=11,
        )
    elif az_deg is not None and now is not None:
        # Subtle passive bearing tick while listening
        az_rad = math.radians(az_deg)
        axp.plot([az_rad, az_rad], [0.0, 0.92], color="#30e86c", linewidth=1.0, linestyle="--", alpha=0.35, zorder=3)

    # --- 3. Right: 0-90 deg Elevation Quarter-Arc Gauge
    axe = fig.add_subplot(gs[0, 2])
    axe.set_facecolor(PLOT_BG)
    axe.set_xlim(-0.08, 1.18)
    axe.set_ylim(-0.14, 1.18)
    axe.set_aspect("equal")
    for sp in axe.spines.values():
        sp.set_visible(False)
    axe.set_xticks([])
    axe.set_yticks([])

    theta_arc = np.linspace(0, math.pi / 2, 60)
    for r_ring in (0.33, 0.66, 1.0):
        axe.plot(r_ring * np.cos(theta_arc), r_ring * np.sin(theta_arc), color="#293b2e", lw=0.85)
    for deg_tick in (0, 30, 60, 90):
        tr = math.radians(deg_tick)
        axe.plot([0, math.cos(tr)], [0, math.sin(tr)], color="#293b2e", lw=0.85)
        lx, ly = 1.11 * math.cos(tr), 1.11 * math.sin(tr)
        axe.text(lx, ly, f"{deg_tick}°", color="#8fa696", fontsize=7, ha="center", va="center")
    axe.text(0.5, -0.10, "ELEVATION (0–90°)", color="#9fb3a4", fontsize=7, fontweight="bold", ha="center")
    axe.scatter([0], [0], s=32, color="#30e86c", zorder=5)

    if alarm_on and el_deg is not None:
        er = math.radians(max(0.0, min(90.0, el_deg)))
        r_el = 0.78
        ex, ey = r_el * math.cos(er), r_el * math.sin(er)
        axe.plot([0, ex], [0, ey], color="#ff4d52", lw=2.0, zorder=7)
        # Shaded elevation sector
        e_arc = np.linspace(0, er, 30)
        axe.fill(np.concatenate([[0], r_el * np.cos(e_arc), [0]]),
                 np.concatenate([[0], r_el * np.sin(e_arc), [0]]),
                 color="#ff4d52", alpha=0.14, zorder=3)
        if DRONE_ICON_ARR is not None:
            im_e = OffsetImage(DRONE_ICON_ARR, zoom=0.22)
            axe.add_artist(AnnotationBbox(im_e, (ex, ey), frameon=False, zorder=10))
        else:
            axe.scatter([ex], [ey], s=120, color="#ff4d52", marker="X", zorder=10)
        axe.text(
            0.55, 0.14, f"EL {el_deg:.0f}°",
            color="#ff8588", fontsize=8, fontweight="bold", ha="center",
            bbox=dict(boxstyle="round,pad=0.22", fc="#2a0d0f", ec="#ff4d52", lw=0.9),
            zorder=11,
        )
    elif el_deg is not None and now is not None:
        er = math.radians(max(0.0, min(90.0, el_deg)))
        axe.plot([0, 0.85 * math.cos(er)], [0, 0.85 * math.sin(er)],
                 color="#30e86c", lw=1.1, linestyle="--", alpha=0.45, zorder=4)
        axe.text(0.58, 0.12, f"{el_deg:.0f}°", color="#8fa696", fontsize=7.5, ha="center")
    else:
        axe.text(0.52, 0.28, "STANDBY", color="#607365", fontsize=7.5, fontweight="bold", ha="center")

    return fig


def table(rows, last=None):
    rr = rows[-last:] if last else rows
    out = []
    for r in rr:
        f0 = ", ".join(f"{d['f0_hz'][0]:.0f}" for d in r.get("drones", []) if d.get("f0_hz"))
        out.append([
            r["t_avail_s"],
            r["prob"],
            "ALARM" if r["alarm"] else "",
            r["state"],
            f"{r['azimuth_deg']:.0f}°" if r.get("azimuth_deg") is not None else "—",
            f"{r['elevation_deg']:.0f}°" if r.get("elevation_deg") is not None else "—",
            r.get("wind_index_db"),
            r.get("drone_count", 0) if r["alarm"] else "",
            f0,
            ", ".join(f"{k} {v:.0f}" for k, v in (r.get("f0_per_array") or {}).items() if v is not None),
        ])
    return out


COLS = ["t (s)", "probability", "alarm", "state", "az (°)", "el (°)", "wind (dB)", "count", "rotor f0 (Hz)", "f0 per array (Hz)"]


def verdict(rows, live=False):
    if not rows:
        return ""
    n_al = sum(r["alarm"] for r in rows)
    on = sum(r["alarm_onset"] for r in rows)
    st = {}
    for r in rows:
        st[r["state"]] = st.get(r["state"], 0) + 1
    first = next((r["t_avail_s"] for r in rows if r["alarm"]), None)
    now = rows[-1]
    if live:
        head = ("## 🔴 DRONE ALARM" if now["alarm"] else "## 🟢 Clear") + f"  ·  state **{now['state']}**"
    else:
        head = (f"## 🔴 DRONE DETECTED (first alarm at {first:.1f} s)" if first is not None
                else "## 🟢 No drone alarm")
    return (f"{head}\n\n{len(rows)} updates ({len(rows) * 0.5:.1f} s) · alarm {100.0 * n_al / len(rows):.0f}% of the time · "
            f"{on} separate alarm(s) · states " + ", ".join(f"{k} {v}" for k, v in st.items()))


# ------------------------------------------------------------------ tab 1: recording
def run_recording(choice, custom, preset, with_tree, hardened, cal, temperature=32.):
    if preset in pp.PRESETS:
        yield from presence_recording(choice, custom, temperature,preset)
        return
    sess, missing = resolve_session(choice, custom)
    thr, warn = thr_path(preset, with_tree, cal)
    thr_logit = json.load(open(thr))["thr_logit"]
    cmd = [PY, os.path.join(ROOT, "code", "infer.py"), *model_args(preset, with_tree, hardened),
           "--session", sess, "--thr_file", thr]
    note = []
    if warn:
        note.append(warn)
    if missing:
        note.append(f"Missing array files: {', '.join(missing)} (runs with the others; state DEGRADED).")
    title = f"{os.path.basename(sess)} · preset {preset}{' +tree' if with_tree else ''}{' · hardened' if hardened else ''}"
    rows, err = [], []
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)
    threading.Thread(target=lambda: err.extend(proc.stderr.readlines()), daemon=True).start()
    yield "### Loading models and reading the recording ...", None, None, [], "\n".join(note)
    t0 = time.time()
    for line in proc.stdout:
        if not line.startswith("{"):
            continue
        m = json.loads(line)
        if "t_s" in m:
            rows.append(m)
        if time.time() - t0 > 1.5:
            t0 = time.time()
            yield f"### Running ... {len(rows) * 0.5:.0f} s processed", None, None, [], "\n".join(note)
    rc = proc.wait()
    if rc != 0:
        tail = "".join(e for e in err if "pynvml" not in e and "FutureWarning" not in e)[-1500:]
        raise gr.Error(f"infer.py failed (exit {rc}): {tail}")
    yield verdict(rows), plot_prob(rows, thr_logit, title), plot_arrays(rows), table(rows), "\n".join(note)


# ------------------------------------------------------------------ tab 2: calibrate
def run_calibrate(choice, custom, preset, with_tree, name):
    sess, _ = resolve_session(choice, custom)
    name = "".join(c for c in (name or "venue") if c.isalnum() or c in "-_") or "venue"
    out = os.path.join(CAL_DIR, f"{name}_{preset}{'_tree' if with_tree else ''}.json")
    cmd = [PY, os.path.join(ROOT, "code", "infer.py"), *model_args(preset, with_tree, False),
           "--session", sess, "--calibrate", out]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or not os.path.exists(out):
        raise gr.Error(f"calibration failed: {r.stderr[-1500:]}")
    d = json.load(open(out))
    d.update(preset=preset, with_tree=bool(with_tree), created=time.strftime("%Y-%m-%d %I:%M %p"))
    json.dump(d, open(out, "w"), indent=1)
    msg = (f"Saved **{os.path.basename(out)}**: threshold logit {d['thr_logit']:.3f} "
           f"(probability {sigmoid(d['thr_logit']):.2f}) from {d['n_windows']} windows of `{os.path.basename(sess)}`.\n\n"
           "Use it only with the same preset and tree setting. The recording must have had **no drone**.")
    if d["n_windows"] < 400:
        msg += f"\n\nNote: only {d['n_windows']} windows. 3–5 minutes of background (600+ windows) gives a steadier threshold."
    upd = gr.update(choices=cal_files(), value=os.path.basename(out))
    return msg, upd, upd


# ------------------------------------------------------------------ live (real arrays or replay)
LIVE = dict(proc=None, replay=None, stop=False, last_now=None, preset=pp.PRESET, presence=None)

# ---- optional GPT-6.3 audio second opinion (display only, never changes the alarm)
CLIP_DIR = os.path.join(ROOT, "logs", "clips")
sys.path.insert(0, os.path.join(ROOT, "code"))
from local_offline import MODEL as GPT_MODEL, GptChecker  # noqa: E402

GPT = GptChecker(CLIP_DIR, LIVE, every_s=5.0)


def gpt_toggle(on, key):
    GPT.set_key(key or "")
    GPT.set_on(on)
    return gpt_html()


def gpt_html():
    r = GPT.result
    v = r.get("verdict", "OFF")
    sty = {"DRONE": ("#e5484d", "#3a0d0f", "🚁 DRONE"), "NO DRONE": ("#3ddc67", "#0f2617", "✓ NO DRONE"),
           "UNCLEAR": ("#f5a524", "#241c07", "? UNCLEAR"), "ERROR": ("#f5a524", "#241c07", "⚠ ERROR"),
           "WAITING": ("#8fa394", "#141f17", "… WAITING"), "OFF": ("#6b7a70", "#141f17", "OFF")}[v]
    age = f" · {time.time() - r['t']:.0f} s ago" if r.get("t") else ""
    det = (f"array {r.get('array')} · reply in {r.get('latency')} s · {r.get('clock')}{age}" if v in ("DRONE", "NO DRONE", "UNCLEAR")
           else r.get("error", "toggle on to ask the model every 5 s"))
    return (f'<div style="border:2px solid {sty[0]};background:{sty[1]};border-radius:10px;padding:12px 16px;'
            f'display:flex;align-items:center;justify-content:space-between;gap:12px">'
            f'<div><div style="font-size:12px;letter-spacing:1.5px;color:#8fa394;text-transform:uppercase">'
            f'{GPT_MODEL} · is it a drone?</div><div style="font-size:30px;font-weight:800;letter-spacing:1px;'
            f'color:{sty[0]}">{sty[2]}</div></div><div style="font-size:12px;color:#8fa394;text-align:right">{det}</div></div>'
            + (f'<div style="font-size:13px;color:#c9d6cc;margin-top:6px;font-style:italic">“{r["text"]}”</div>'
               if r.get("text") and v in ("DRONE", "NO DRONE", "UNCLEAR") else ""))
ARRAY_IPS = {"A8": "192.168.0.8", "B2": "192.168.0.2", "C9": "192.168.0.9"}
ARRAY_LABELS = {"A8": "ARRAY 1 (A8)", "B2": "ARRAY 2 (B2)", "C9": "ARRAY 3 (C9)"}
ARRAY_LINK_STATE = {k: False for k in ARRAY_IPS}


def _probe_one_ip(name: str, ip: str):
    try:
        r = subprocess.run((["ping", "-n", "1", "-w", "900", ip] if os.name == "nt" else ["ping", "-c", "1", "-W", "1", ip]), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=2, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        ARRAY_LINK_STATE[name] = (r.returncode == 0)
    except Exception:
        ARRAY_LINK_STATE[name] = False


def _probe_all_arrays_bg():
    """Background daemon that probes array IPs every 4 s when not actively streaming."""
    while True:
        if not LIVE.get("presence") and (LIVE.get("proc") is None or LIVE["proc"].poll() is not None):
            threads = [threading.Thread(target=_probe_one_ip, args=(k, ip), daemon=True) for k, ip in ARRAY_IPS.items()]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=1.6)
        time.sleep(4.0)


threading.Thread(target=_probe_all_arrays_bg, daemon=True).start()
ARRAY_CHOICES = [
    "All active",
    "A8 + B2",
    "A8 + C9",
    "B2 + C9",
    "A8 only",
    "B2 only",
    "C9 only",
]
REPLAY_PORTS = "A8=5101,B2=5102,C9=5103"
LOG_DIR = os.path.join(ROOT, "logs")
os.makedirs(LOG_DIR, exist_ok=True)
# GPU python (Linux lab PC has a separate CUDA env); anywhere else use this python (CUDA if its torch has it)
GPU_PY = PY
HAS_GPU = False
PRESET_NOTE = {
    pp.PRESET: pp.NOTE,
    "SkyEar 8 BPF": "SkyEar v5: 12-lakh domain-randomized 1.0 Hz LRNet v4 + 8,640-permutation multi-drone math bank + live 384-mic steered beamforming (speech, crowds, urban, bikes/cars, generators, 400-500 m). Recommended for all field sites.",
    "SkyEar 8 Field": "Trial preset trained on motor noise and weak signals. Can suppress weak alerts. Mark verified flight distances.",
    "SkyEar 8": "Original tested ensemble. Extra hybrid scoring is off.",
    "SkyEar 8 Traffic": "Stricter filtering for noisy roads. It may delay or miss a real flight.",
    "v5": "latest (Dec 17 field data): most sensitive, 2 false alarms on the Dec 17 generator background",
    "v3_final": "default (promotion rule): 0 false alarms on the Dec 17 generator background, less range",
    "v3": "older fold models",
    "v4": "challenger (noise-trained), weaker at 200 m",
    "v5_1": "latest, ONE model (v5 seed 0)",
    "v3_final_1": "default set, ONE model (seed 0)",
}


def _kill(p):
    if p and p.poll() is None and os.name == "nt":  # Windows: no process groups / killpg
        try:
            p.terminate()
            p.wait(timeout=5)
        except Exception:
            try:
                p.kill()
            except Exception:
                pass
        return
    if p and p.poll() is None:
        try:
            os.killpg(p.pid, signal.SIGINT)
            p.wait(timeout=5)
        except Exception:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except Exception:
                pass


def stop_live():
    LIVE["stop"] = True
    session = LIVE.get("presence")
    LIVE["presence"] = None
    if session is not None:
        session.close()
    _kill(LIVE["proc"])
    _kill(LIVE["replay"])
    LIVE["proc"] = LIVE["replay"] = LIVE["last_now"] = None
    return pp.standby(preset=LIVE.get("preset")) if LIVE.get("preset") in pp.PRESETS else banner_html(None, "NOT RUNNING")


def _parse_arrays(arrays):
    if isinstance(arrays, (list, tuple)):
        return [a for a in arrays if a in ARRAY_IPS]
    s = str(arrays or "")
    if "All" in s:
        return list(ARRAY_IPS)
    return [a for a in ARRAY_IPS if a in s]


def live_cmd(preset, source, arrays, replay_choice, extra, device="GPU"):
    if str(source).startswith(("Real", "Live")):
        sel = _parse_arrays(arrays)
        if not sel:
            raise gr.Error("Select at least one array.")
        ips = ",".join(f"{a}={ARRAY_IPS[a]}" for a in sel)
        src = ["--port", "8088", "--ips", ips, "--handshake"]
    else:
        if not replay_choice or str(replay_choice).startswith("None"):
            raise gr.Error("Pick a sample to replay in 'Sample (replay only)'.")
        src = ["--ports", REPLAY_PORTS]
    gpu = str(device).startswith("GPU") and HAS_GPU
    return [GPU_PY if gpu else PY, "-u", os.path.join(ROOT, "code", "live.py"), *model_args(preset, False, False),
            *src, "--device", "cuda" if gpu else "cpu", "--status_s", "0", "--fusion", "max", *extra]


def start_replay(source, replay_choice):
    if str(source).startswith(("Real", "Live")):
        return
    time.sleep(4)
    LIVE["replay"] = subprocess.Popen(
        [PY, os.path.join(ROOT, "code", "replay_udp.py"), "--session", os.path.join(ROOT, replay_choice),
         "--ports", REPLAY_PORTS, "--loop"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        start_new_session=True)


# ------------------------------------------------------------------ CSS & Head
HEAD_HTML = """
<meta name="viewport" content="width=device-width, initial-scale=1, maximum-scale=1, user-scalable=no">
"""

CSS = f"""
:root, .dark {{
  --sk-bg: #0c120e;
  --sk-bg2: #101812;
  --sk-panel: #131c15;
  --sk-panel-in: #0f1711;
  --sk-line: #2a3a2d;
  --sk-line-hi: #4b6150;
  --sk-green: #2ee86c;
  --sk-green-dim: #1c5931;
  --sk-amber: #f3a424;
  --sk-amber-bg: #3b2a09;
  --sk-red: #e5484d;
  --sk-ink: #e5eee7;
  --sk-ink2: #879c8c;
  --body-background-fill: #0c120e !important;
  --background-fill-primary: #131c15 !important;
  --background-fill-secondary: #0f1711 !important;
  --block-background-fill: transparent !important;
  --block-border-width: 0px !important;
  --panel-background-fill: #131c15 !important;
}}
* {{ box-sizing: border-box; }}
html, body, .gradio-container {{
  background: var(--sk-bg) !important;
  color: var(--sk-ink) !important;
  font-family: "Inter", "Barlow Semi Condensed", "Segoe UI", sans-serif !important;
}}
.gradio-container {{
  max-width: 1580px !important;
  margin: 0 auto !important;
  padding: 0 18px 24px !important;
}}
footer, .built-with {{ display: none !important; }}
.prose, .md {{ color: var(--sk-ink) !important; }}

/* ---- Top Tactical Header ---- */
#sk-topwrap {{
  margin: 0 -18px 8px -18px;
  border-bottom: 1px solid #223025;
  background: linear-gradient(180deg, #141e17 0%, #0f1712 100%);
}}
#sk-hdr {{
  display: flex;
  align-items: center;
  gap: 18px;
  padding: 10px 0 10px 22px;
  position: relative;
  min-height: 76px;
  overflow: hidden;
}}
.sk-flag {{
  width: 68px;
  height: 45px;
  border-radius: 2px;
  box-shadow: 0 1px 6px rgba(0,0,0,.55);
  border: 1px solid rgba(255,255,255,.12);
  flex: none;
}}
.sk-flag-sm {{
  width: 18px;
  height: 12px;
  border-radius: 1px;
  vertical-align: -1px;
  margin-right: 6px;
  flex: none;
}}
.sk-emblem {{
  width: 54px;
  height: 54px;
  flex: none;
  filter: drop-shadow(0 2px 4px rgba(0,0,0,.6));
}}
#sk-hdr .ttl {{
  display: flex;
  flex-direction: column;
  gap: 1px;
  margin-left: 4px;
}}
#sk-hdr .ttl .org {{
  color: #a6b9ab;
  font-family: "Barlow Semi Condensed", sans-serif;
  font-size: 12px;
  font-weight: 600;
  letter-spacing: 1.8px;
  text-transform: uppercase;
}}
#sk-hdr .ttl h1 {{
  margin: 0;
  font-family: "Chakra Petch", "Barlow Semi Condensed", sans-serif;
  font-size: 27px;
  font-weight: 700;
  letter-spacing: 2px;
  line-height: 1.08;
  color: #f4f8f5;
}}
#sk-hdr .ttl .tag {{
  color: #7d9283;
  font-size: 10.5px;
  font-weight: 500;
  letter-spacing: 1.3px;
  text-transform: uppercase;
}}
#sk-hdr .stamp {{
  margin-left: auto;
  margin-right: 14px;
  transform: rotate(-5.5deg);
  border: 1.5px solid rgba(155, 175, 160, 0.42);
  border-radius: 3px;
  padding: 5px 12px;
  text-align: center;
  background: rgba(14, 22, 16, 0.55);
  color: rgba(182, 198, 186, 0.78);
  font-family: "Chakra Petch", monospace;
  line-height: 1.12;
  letter-spacing: 1.2px;
  user-select: none;
  flex: none;
}}
#sk-hdr .stamp .st-sm {{ font-size: 8.5px; opacity: .82; }}
#sk-hdr .stamp .st-lg {{ font-size: 15px; font-weight: 700; letter-spacing: 2px; margin: 1px 0; }}
#sk-hdr .sector-zone {{
  width: 300px;
  align-self: stretch;
  margin: -10px 0;
  padding: 12px 18px;
  display: flex;
  align-items: center;
  justify-content: center;
  background-image: url("{CAMO_URI}");
  background-size: 96px 64px;
  border-left: 1px solid #2b3c2f;
  position: relative;
  flex: none;
}}
#sk-hdr .sector-zone::before {{
  content: "";
  position: absolute;
  inset: 0;
  background: linear-gradient(90deg, rgba(16,25,18,.65) 0%, rgba(16,25,18,.18) 30%, rgba(16,25,18,.28) 100%);
}}
#sk-hdr .sector-card {{
  position: relative;
  z-index: 1;
  width: 100%;
  background: rgba(12, 20, 14, 0.76);
  border: 1px solid rgba(125, 152, 132, 0.35);
  border-radius: 4px;
  padding: 8px 12px;
  backdrop-filter: blur(2px);
}}
#sk-hdr .sector-card .sec-top {{
  display: flex;
  align-items: center;
  font-family: "Barlow Semi Condensed", sans-serif;
  font-size: 12.5px;
  font-weight: 700;
  letter-spacing: 0.9px;
  color: #f1f7f2;
  white-space: nowrap;
}}
#sk-hdr .sector-card .sec-sub {{
  margin-top: 2px;
  font-size: 10.5px;
  letter-spacing: 1px;
  color: #9fb3a4;
  text-transform: uppercase;
}}

/* ---- Sub-status Strip ---- */
#sk-strip {{
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
  padding: 7px 22px;
  background: #101812;
  border-top: 1px solid #212f24;
}}
.sk-live-badge {{
  display: inline-flex;
  align-items: center;
  gap: 6px;
  border: 1px solid #24783f;
  background: rgba(46, 232, 108, 0.12);
  color: #39ec75;
  border-radius: 4px;
  padding: 3px 9px;
  font-family: "Chakra Petch", sans-serif;
  font-size: 11.5px;
  font-weight: 700;
  letter-spacing: 1.2px;
  text-transform: uppercase;
}}
.sk-live-dot {{
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: #39ec75;
  box-shadow: 0 0 8px #39ec75;
}}
.sk-strip-desc {{
  color: #b5c6b9;
  font-size: 12.5px;
  margin-left: 4px;
  margin-right: auto;
}}
.sk-pill {{
  display: inline-flex;
  align-items: center;
  gap: 5px;
  border: 1px solid #2a3a2d;
  border-radius: 4px;
  padding: 3px 9px;
  font-family: "Barlow Semi Condensed", sans-serif;
  font-size: 11.5px;
  font-weight: 600;
  letter-spacing: 0.9px;
  text-transform: uppercase;
  color: #b7c7bb;
  background: #131d16;
}}
.sk-pill.ok {{ border-color: #267841; color: #39ec75; background: rgba(46,232,108,.08); }}
.sk-pill.warn {{ border-color: #a67119; color: #f3a424; background: rgba(243,164,36,.1); }}
.sk-ico {{ width: 13px; height: 13px; flex: none; opacity: .92; }}
.sk-ico-md {{ width: 19px; height: 19px; flex: none; }}
.sk-field-lbl {{
  display: flex;
  align-items: center;
  gap: 6px;
  color: #9bb0a0;
  font-size: 11.5px;
  font-weight: 600;
  letter-spacing: 0.4px;
  margin-bottom: 4px;
}}

/* ---- Tactical Corner-Bracketed Tabs ---- */
.tabs > .tab-nav, div[role="tablist"] {{
  border-bottom: 1px solid #223025 !important;
  padding: 4px 0 8px 0 !important;
  gap: 10px !important;
  background: transparent !important;
}}
button[role="tab"] {{
  position: relative !important;
  font-family: "Chakra Petch", "Barlow Semi Condensed", sans-serif !important;
  font-size: 12px !important;
  font-weight: 600 !important;
  letter-spacing: 1.3px !important;
  text-transform: uppercase !important;
  color: #93a798 !important;
  background:
    linear-gradient(#425747, #425747) top left / 7px 1px no-repeat,
    linear-gradient(#425747, #425747) top left / 1px 7px no-repeat,
    linear-gradient(#425747, #425747) top right / 7px 1px no-repeat,
    linear-gradient(#425747, #425747) top right / 1px 7px no-repeat,
    linear-gradient(#425747, #425747) bottom left / 7px 1px no-repeat,
    linear-gradient(#425747, #425747) bottom left / 1px 7px no-repeat,
    linear-gradient(#425747, #425747) bottom right / 7px 1px no-repeat,
    linear-gradient(#425747, #425747) bottom right / 1px 7px no-repeat,
    transparent !important;
  border: none !important;
  border-radius: 0 !important;
  padding: 6px 14px !important;
  margin: 0 !important;
  transition: color .15s ease;
}}
button[role="tab"]:hover {{
  color: #d9e7dc !important;
}}
button[role="tab"][aria-selected="true"] {{
  color: #39ec75 !important;
  background:
    linear-gradient(#39ec75, #39ec75) top left / 8px 1.5px no-repeat,
    linear-gradient(#39ec75, #39ec75) top left / 1.5px 8px no-repeat,
    linear-gradient(#39ec75, #39ec75) top right / 8px 1.5px no-repeat,
    linear-gradient(#39ec75, #39ec75) top right / 1.5px 8px no-repeat,
    linear-gradient(#39ec75, #39ec75) bottom left / 8px 1.5px no-repeat,
    linear-gradient(#39ec75, #39ec75) bottom left / 1.5px 8px no-repeat,
    linear-gradient(#39ec75, #39ec75) bottom right / 8px 1.5px no-repeat,
    linear-gradient(#39ec75, #39ec75) bottom right / 1.5px 8px no-repeat,
    rgba(46, 232, 108, 0.06) !important;
  box-shadow: 0 3px 0 -1px #2ee86c !important;
}}
.tabitem {{ padding: 10px 0 0 0 !important; border: none !important; background: transparent !important; }}

/* ---- Tactical Panels with Corner Ticks + Angled Camo Accent ---- */
.sk-panel {{
  background: linear-gradient(180deg, #141e17 0%, #111913 100%) !important;
  border: 1px solid #2b3c2f !important;
  border-radius: 6px !important;
  padding: 14px 16px !important;
  position: relative !important;
  overflow: hidden !important;
  box-shadow: inset 0 1px 0 rgba(255,255,255,.03), 0 4px 16px rgba(0,0,0,.28);
}}
.sk-panel::before {{
  content: "";
  position: absolute;
  top: 0;
  right: 0;
  width: 175px;
  height: 17px;
  background-image: url("{CAMO_URI}");
  background-size: 72px 48px;
  clip-path: polygon(16px 0, 100% 0, 100% 100%, 0 100%);
  opacity: 0.78;
  pointer-events: none;
  z-index: 2;
}}
.sk-panel::after {{
  content: "";
  position: absolute;
  inset: 0;
  border-radius: 6px;
  pointer-events: none;
  background:
    linear-gradient(#5a7060, #5a7060) top left / 14px 2px no-repeat,
    linear-gradient(#5a7060, #5a7060) top left / 2px 14px no-repeat,
    linear-gradient(#5a7060, #5a7060) bottom left / 14px 2px no-repeat,
    linear-gradient(#5a7060, #5a7060) bottom left / 2px 14px no-repeat,
    linear-gradient(#5a7060, #5a7060) bottom right / 14px 2px no-repeat,
    linear-gradient(#5a7060, #5a7060) bottom right / 2px 14px no-repeat;
}}
.sk-panel > .block, .sk-panel .form {{
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
  padding: 0 !important;
}}
.sk-h {{
  font-family: "Chakra Petch", "Barlow Semi Condensed", sans-serif;
  font-size: 13px;
  font-weight: 700;
  letter-spacing: 1.4px;
  text-transform: uppercase;
  color: #dce7de;
  margin-bottom: 2px;
  padding-right: 170px;
}}
.sk-sub {{
  color: #829888;
  font-size: 12px;
  margin-bottom: 8px;
}}

/* ---- Action Buttons ---- */
#startbtn {{
  background: linear-gradient(180deg, #3df279 0%, #24d45e 100%) !important;
  color: #041d0c !important;
  font-family: "Chakra Petch", sans-serif !important;
  font-size: 17px !important;
  font-weight: 700 !important;
  letter-spacing: 1.8px !important;
  min-height: 46px !important;
  border: 1px solid #59ff90 !important;
  border-radius: 5px !important;
  box-shadow: 0 0 20px rgba(46, 232, 108, 0.35) !important;
}}
#startbtn:hover {{
  filter: brightness(1.06);
  box-shadow: 0 0 26px rgba(46, 232, 108, 0.5) !important;
}}
#stopbtn {{
  background: linear-gradient(180deg, #253329 0%, #1c2720 100%) !important;
  color: #c5d5c9 !important;
  font-family: "Chakra Petch", sans-serif !important;
  font-size: 15px !important;
  font-weight: 700 !important;
  letter-spacing: 1.6px !important;
  min-height: 46px !important;
  border: 1px solid #3c4f41 !important;
  border-radius: 5px !important;
}}
#stopbtn:hover {{ background: #2c3c31 !important; color: #f0f7f2 !important; }}

#calbtn {{
  position: relative !important;
  overflow: hidden !important;
  background: linear-gradient(180deg, #3e2d0b 0%, #2d2007 100%) !important;
  color: #f3a424 !important;
  font-family: "Chakra Petch", sans-serif !important;
  font-size: 13px !important;
  font-weight: 700 !important;
  letter-spacing: 1.4px !important;
  text-transform: uppercase !important;
  min-height: 40px !important;
  border: 1px solid #c9861a !important;
  border-radius: 5px !important;
  padding: 0 26px !important;
}}
#calbtn::before, #calbtn::after {{
  content: "";
  position: absolute;
  top: 0;
  bottom: 0;
  width: 16px;
  background: repeating-linear-gradient(-45deg, #c9861a 0 6px, #2b1f07 6px 12px);
  opacity: 0.9;
}}
#calbtn::before {{ left: 0; }}
#calbtn::after {{ right: 0; }}
#calbtn:hover {{ filter: brightness(1.1); }}

/* ---- Sliders (exact green tactical style) ---- */
.sk-panel input[type="range"] {{
  accent-color: #2ee86c !important;
  height: 5px !important;
}}
.sk-panel input[type="number"] {{
  background: #17231a !important;
  border: 1px solid #2e4033 !important;
  color: #39ec75 !important;
  font-family: "Chakra Petch", monospace !important;
  font-weight: 700 !important;
  font-size: 14px !important;
  border-radius: 4px !important;
  text-align: center !important;
}}
.sk-panel .wrap-inner, .sk-panel select, .sk-panel input[type="text"] {{
  background: #152018 !important;
  border: 1px solid #2d3f32 !important;
  color: #e4ede6 !important;
  border-radius: 5px !important;
}}
.sk-panel span[data-testid="block-info"] {{
  color: #7d9283 !important;
  font-size: 11.5px !important;
}}
.sk-panel label > span, .sk-panel .label-wrap span {{
  color: #dce7de !important;
  font-size: 13px !important;
  font-weight: 600 !important;
}}

/* ---- Telemetry Chips under Spectrogram ---- */
.sk-chips-row {{
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin-top: 6px;
}}
.sk-chip {{
  display: inline-flex;
  align-items: center;
  gap: 7px;
  border: 1px solid #2a3b2e;
  border-radius: 4px;
  padding: 5px 11px;
  font-size: 12px;
  font-weight: 500;
  color: #c9d8cd;
  background: #0e1610;
}}
.sk-dot {{ width: 8px; height: 8px; border-radius: 50%; display: inline-block; }}
.sk-arr-grid {{
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 8px;
  margin-top: 8px;
}}
.sk-arr-card {{
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
  padding: 6px 10px;
  border-radius: 5px;
  border: 1px solid #2a3b2e;
  background: #0e1610;
  font-size: 11.5px;
}}
.sk-arr-card.ok {{
  border-color: #267841;
  background: rgba(46, 232, 108, 0.07);
}}
.sk-arr-card.bad {{
  border-color: #7d2b2e;
  background: rgba(229, 72, 77, 0.08);
}}
.sk-arr-name {{
  font-family: "Chakra Petch", sans-serif;
  font-weight: 700;
  color: #e6efe8;
  letter-spacing: 0.6px;
}}
.sk-arr-ip {{
  font-size: 10px;
  color: #829888;
}}
.sk-arr-st {{
  font-family: "Chakra Petch", sans-serif;
  font-size: 10.5px;
  font-weight: 700;
  letter-spacing: 0.8px;
  text-transform: uppercase;
  white-space: nowrap;
}}
.sk-arr-st.ok {{ color: #39ec75; }}
.sk-arr-st.bad {{ color: #ff6b6f; }}
@media (max-width: 720px) {{
  .sk-arr-grid {{ grid-template-columns: 1fr; }}
}}

/* ---- Bottom 5-card Setup Strip ---- */
.sk-setup-card {{
  background: #101913 !important;
  border: 1px solid #27372b !important;
  border-radius: 6px !important;
  padding: 8px 10px !important;
}}
.sk-setup-card > .block {{
  background: transparent !important;
  border: none !important;
  padding: 0 !important;
}}

/* ---- Plot container cleanup ---- */
.sk-plot-wrap .plot-container, .sk-plot-wrap .block {{
  background: transparent !important;
  border: none !important;
  padding: 0 !important;
}}
.sk-company-wrap {{
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 5px 14px;
  margin-left: 14px;
  border-left: 1px solid #2a3b2e;
  border-right: 1px solid #2a3b2e;
  background: rgba(12, 20, 14, 0.42);
  border-radius: 4px;
  flex: none;
}}
.sk-company-logo {{
  height: 36px;
  width: auto;
  display: block;
  filter: drop-shadow(0 1px 4px rgba(0,0,0,.5));
}}
.sk-dl-btn {{
  background: linear-gradient(180deg, #1b2c20 0%, #142118 100%) !important;
  border: 1px solid #32543b !important;
  color: #cfe4d4 !important;
  font-family: "Chakra Petch", sans-serif !important;
  font-size: 12.5px !important;
  font-weight: 700 !important;
  letter-spacing: 1px !important;
  min-height: 40px !important;
  border-radius: 5px !important;
}}
.sk-dl-btn:hover {{
  border-color: #2ee86c !important;
  color: #39ec75 !important;
}}
button, input[type="range"], select {{
  touch-action: manipulation;
}}
.sk-setup-row {{
  display: flex !important;
  flex-wrap: wrap !important;
  gap: 8px !important;
}}
.sk-setup-row > .sk-setup-card {{
  flex: 1 1 175px !important;
  min-width: 165px !important;
}}

/* ---- Responsive Optimization: 14" Laptops (1280-1440px) & 12" Tablets (1024-1279px) ---- */
@media (max-width: 1420px) {{
  .gradio-container {{ padding: 0 12px 18px !important; }}
  #sk-topwrap {{ margin: 0 -12px 6px -12px; }}
  #sk-hdr {{ gap: 12px; padding: 8px 0 8px 14px; min-height: 64px; }}
  .sk-flag {{ width: 54px; height: 36px; }}
  .sk-emblem {{ width: 44px; height: 44px; }}
  #sk-hdr .ttl .org {{ font-size: 11px; letter-spacing: 1.4px; }}
  #sk-hdr .ttl h1 {{ font-size: 23px; letter-spacing: 1.6px; }}
  #sk-hdr .ttl .tag {{ font-size: 9.5px; letter-spacing: 1px; }}
  .sk-company-wrap {{ padding: 4px 10px; margin-left: 6px; }}
  .sk-company-logo {{ height: 28px; }}
  #sk-hdr .stamp {{ margin-right: 8px; padding: 4px 9px; }}
  #sk-hdr .stamp .st-lg {{ font-size: 13px; }}
  #sk-hdr .sector-zone {{ width: 245px; padding: 8px 12px; }}
  #sk-hdr .sector-card {{ padding: 6px 10px; }}
  #sk-hdr .sector-card .sec-top {{ font-size: 11px; }}
  #sk-hdr .sector-card .sec-sub {{ font-size: 9.5px; }}
  #sk-strip {{ padding: 5px 14px; gap: 6px; }}
  .sk-strip-desc {{ font-size: 11.5px; }}
  .sk-pill {{ font-size: 10.5px; padding: 3px 7px; }}
  .sk-panel {{ padding: 11px 13px !important; }}
  .sk-panel::before {{ width: 135px; height: 14px; }}
  .sk-h {{ font-size: 12px; padding-right: 130px; }}
  #startbtn, #stopbtn {{ min-height: 42px !important; font-size: 15px !important; }}
  #calbtn {{ min-height: 38px !important; font-size: 12px !important; }}
  button[role="tab"] {{ font-size: 11px !important; padding: 6px 11px !important; }}
}}

/* 12" Tablet Landscape (1024px - 1220px) */
@media (max-width: 1220px) {{
  #sk-hdr .stamp {{ display: none; }}
  #sk-hdr .ttl .tag {{ display: none; }}
  #sk-hdr .sector-zone {{ width: 215px; margin-left: auto; }}
  .sk-strip-desc {{ display: none; }}
  #sk-strip {{ justify-content: space-between; }}
  .sk-panel input[type="range"] {{ height: 8px !important; }}
  #startbtn, #stopbtn, #calbtn, .sk-dl-btn {{ min-height: 44px !important; }}
  button[role="tab"] {{ min-height: 38px !important; padding: 6px 10px !important; }}
  .sk-chip {{ font-size: 11px; padding: 4px 8px; }}
}}

/* 12" Tablet Portrait & Compact Screens (<= 900px) */
@media (max-width: 900px) {{
  #sk-hdr {{ flex-wrap: wrap; padding: 8px 12px; gap: 8px; }}
  #sk-hdr .sector-zone {{
    width: 100%;
    margin: 4px 0 -8px 0;
    border-left: none;
    border-top: 1px solid #2b3c2f;
    padding: 8px 10px;
  }}
  .sk-company-wrap {{ margin-left: auto; border-right: none; }}
  .sk-main-grid {{ flex-direction: column !important; }}
  .sk-setup-row > .sk-setup-card {{ flex: 1 1 46% !important; min-width: 140px !important; }}
  .tabs > .tab-nav, div[role="tablist"] {{
    overflow-x: auto !important;
    flex-wrap: nowrap !important;
    -webkit-overflow-scrolling: touch;
  }}
  button[role="tab"] {{ white-space: nowrap !important; flex: none !important; }}
}}

@keyframes skyear-pulse {{
  0% {{ box-shadow: 0 0 0 0 rgba(229,72,77,.75); }}
  70% {{ box-shadow: 0 0 0 22px rgba(229,72,77,0); }}
  100% {{ box-shadow: 0 0 0 0 rgba(229,72,77,0); }}
}}
.sk-alarm {{ animation: skyear-pulse 1.1s infinite; }}
"""


def _array_connected_map(now=None) -> dict[str, bool]:
    """Return {A8, B2, C9 -> True/False} from live UDP stream when running, else network probe."""
    if now is not None:
        alive = set(now.get("arrays_alive") or [])
        return {k: (k in alive) for k in ARRAY_IPS}
    return {k: bool(ARRAY_LINK_STATE.get(k)) for k in ARRAY_IPS}


def array_status_html(now=None):
    """Per-array connection status cards showing CONNECTED vs NOT DETECTED for each array."""
    conn = _array_connected_map(now)
    per_arr = (now or {}).get("per_array") or {}
    cards = []
    for k, ip in ARRAY_IPS.items():
        ok = conn[k]
        cls = "ok" if ok else "bad"
        ico = ICO_ARR_OK if ok else ICO_ARR_OFF
        address = "Recorded audio" if (now or {}).get("source")=="replay" else f"{ip} :8088"
        lg = per_arr.get(k)
        st_txt = (f"CONNECTED · {sigmoid(lg):.2f}" if (ok and lg is not None) else ("CONNECTED" if ok else "NOT DETECTED"))
        if now is not None and "boards" in now:
            status = now["boards"][k]
            st_txt = status["status"]
            if st_txt in ("OK", "LOSSY"):
                st_txt += f" · {status.get('gap_pct',0):.1f}% gaps"
        cards.append(
            f'<div class="sk-arr-card {cls}">'
            f'  <div style="display:flex;align-items:center;gap:8px">'
            f'    {ico}'
            f'    <div>'
            f'      <div class="sk-arr-name">{ARRAY_LABELS[k]}</div>'
            f'      <div class="sk-arr-ip">{address}</div>'
            f'    </div>'
            f'  </div>'
            f'  <span class="sk-arr-st {cls}">{st_txt}</span>'
            f'</div>'
        )
    return f'<div class="sk-arr-grid">{"".join(cards)}</div>'


def header_html(now=None):
    gpu = HAS_GPU
    gpu_pill = (
        f'<span class="sk-pill ok">{ICO_STATUS} GPU</span>'
        if gpu else
        f'<span class="sk-pill warn">{ICO_WARN} CPU</span>'
    )
    conn = _array_connected_map(now)
    n_ok = sum(conn.values())
    missing = [k for k, ok in conn.items() if not ok]
    if n_ok == len(ARRAY_IPS):
        arr_pill = f'<span class="sk-pill ok">{ICO_RADIO} ARRAYS: 3/3 CONNECTED (A8 · B2 · C9)</span>'
    elif n_ok > 0:
        ok_names = ", ".join(k for k, ok in conn.items() if ok)
        arr_pill = f'<span class="sk-pill warn">{ICO_RADIO} CONNECTED: {ok_names} · NOT DETECTED: {", ".join(missing)}</span>'
    else:
        arr_pill = f'<span class="sk-pill warn" style="border-color:#c94a4f;color:#ff787b;background:rgba(229,72,77,.12)">{ICO_RADIO} ARRAYS: NOT DETECTED (A8 · B2 · C9)</span>'
    is_presence = LIVE.get("preset") in pp.PRESETS
    strip = LIVE["preset"]+" · presence and sound direction" if is_presence else "Three 128 mic arrays · local detection"
    badge = "REPLAY" if (now or {}).get("source")=="replay" else ("LIVE" if now else "IDLE")
    if badge == "REPLAY":
        arr_pill = f'<span class="sk-pill warn">RECORDED INPUT · {n_ok}/3 USABLE</span>'
    if is_presence:
        gpu_pill = f'<span class="sk-pill">{ICO_STATUS} LOCAL · CPU</span>'
    run_status = (now.get("state", "ACTIVE") if now is not None else "STANDBY")
    st_cls = "ok" if now is not None else ""
    company_block = (
        f'<div class="sk-company-wrap"><img class="sk-company-logo" src="{IHUB_LOGO_URI}" alt="i HUB ROBOTICS"/></div>'
        if IHUB_LOGO_URI else ""
    )
    return (
        f'<div id="sk-topwrap">'
        f'  <div id="sk-hdr">'
        f'    {_flag_svg("sk-flag")}'
        f'    {EMBLEM_SVG}'
        f'    <div class="ttl">'
        f'      <div class="org">{ORG}</div>'
        f'      <h1>SKY-EAR 360</h1>'
        f'      <div class="tag">ACOUSTIC DRONE PRESENCE · 3 × 128 MICROPHONES</div>'
        f'    </div>'
        f'    {company_block}'
        f'    <div class="stamp">'
        f'      <div class="st-sm">INFERENCE</div>'
        f'      <div class="st-lg">{CMD_CODE}</div>'
        f'      <div class="st-sm">[{CMD_FRONT}]</div>'
        f'    </div>'
        f'    <div class="sector-zone">'
        f'      <div class="sector-card">'
        f'        <div class="sec-top">{_flag_svg("sk-flag-sm")}SITE {SITE}</div>'
        f'        <div class="sec-sub">ARRAY {NODE}</div>'
        f'      </div>'
        f'    </div>'
        f'  </div>'
        f'  <div id="sk-strip">'
        f'    <span class="sk-live-badge"><span class="sk-live-dot"></span>{badge}</span>'
        f'    <span class="sk-strip-desc">{strip}</span>'
        f'    {arr_pill}'
        f'    {gpu_pill}'
        f'    <span class="sk-pill">{ICO_CLOCK} STARTED: {START_TIME_STR}</span>'
        f'    <span class="sk-pill {st_cls}">{ICO_STATUS} STATUS: {run_status}</span>'
        f'  </div>'
        f'</div>'
    )


def poll_array_status():
    """Periodic UI refresh for header + per-array connection cards."""
    now = LIVE.get("last_now") if LIVE.get("presence") or (LIVE.get("proc") is not None and LIVE["proc"].poll() is None) else None
    return header_html(now), array_status_html(now)


def panel_head(title, sub=""):
    return f'<div class="sk-h">{title}</div>' + (f'<div class="sk-sub">{sub}</div>' if sub else "")


def _meter(label, val, thr, lo, hi, fmt, unit=""):
    if val is None:
        return (f'<div style="margin:5px 0"><div style="font-size:12px;color:var(--sk-ink2)">{label}</div>'
                f'<div style="height:10px;border-radius:5px;background:#0b120d"></div></div>')
    pos = lambda v: max(0.0, min(1.0, (v - lo) / (hi - lo))) * 100  # noqa: E731
    over = thr is not None and val > thr
    bar = "#e5484d" if over else "#2ee86c"
    tick = (f'<div style="position:absolute;left:{pos(thr):.1f}%;top:-3px;width:3px;height:16px;background:#f2f7f3;'
            f'border-radius:2px" title="threshold"></div>') if thr is not None else ""
    return (f'<div style="margin:6px 0"><div style="display:flex;justify-content:space-between;font-size:12px">'
            f'<span style="color:var(--sk-ink2);text-transform:uppercase;letter-spacing:1px">{label}</span>'
            f'<span><b style="color:#f2f7f3">{fmt.format(val)}</b>{unit}'
            + (f' <span style="color:var(--sk-ink2)">/ thr {fmt.format(thr)}</span>' if thr is not None else "") + '</span></div>'
            f'<div style="position:relative;height:10px;border-radius:5px;background:#0b120d;border:1px solid #223127">'
            f'<div style="width:{pos(val):.1f}%;height:100%;border-radius:5px;background:{bar}"></div>{tick}</div></div>')


def best_tone(m):
    npa, nf0 = (m or {}).get("novelty_per_array") or {}, (m or {}).get("novelty_f0") or {}
    best = max((k for k in npa if npa[k] is not None and nf0.get(k)), key=lambda k: npa[k], default=None)
    return round(nf0[best]) if best else None


HAZ = {
    "amber": "repeating-linear-gradient(-45deg, #b87b16 0 7px, #352509 7px 14px)",
    "red": "repeating-linear-gradient(-45deg, #ff6b6f 0 7px, #7a1114 7px 14px)",
}


def banner_html(now, msg=None, preset=None, thr_note=""):
    def card(border, bg, fg, big, small, body="", cls="", haz=None):
        side = (
            f'<div style="position:absolute;left:0;top:0;bottom:0;width:15px;background:{HAZ[haz]}"></div>'
            f'<div style="position:absolute;right:0;top:0;bottom:0;width:15px;background:{HAZ[haz]}"></div>'
        ) if haz else ""
        return (
            f'<div class="{cls}" style="position:relative;overflow:hidden;background:{bg};border:1.5px solid {border};'
            f'border-radius:6px;padding:22px 32px;margin:6px 0 4px">'
            f'{side}'
            f'<div style="font-family:\'Chakra Petch\',sans-serif;font-size:clamp(26px,2.8vw,38px);font-weight:700;'
            f'letter-spacing:2px;line-height:1.1;text-align:center;white-space:nowrap;color:{fg}">{big}</div>'
            f'<div style="font-size:13.5px;margin-top:8px;text-align:center;color:#d6dfd8">{small}</div>'
            f'{body}</div>'
        )

    head = panel_head(f"SYSTEM STATE [NODE: {STATE_NODE}]")
    if now is None:
        return head + card(
            "#c9861a",
            "linear-gradient(180deg, #52390e 0%, #3d2a0a 100%)",
            "#f5a524",
            f"{ICO_WARN_LG}{msg or 'NOT RUNNING'}",
            "Calibrate with no drone flying, then press ▶ Start",
            haz="amber",
        )

    p, nv = now.get("prob"), now.get("novelty")
    hits, need = now.get("hits"), now.get("need")
    meters = (
        _meter("Model drone probability", p, LIVE.get("thr"), 0.5, 1.0, "{:.3f}")
        + _meter("New-rotor score", nv, LIVE.get("nov_thr"), 0.0, 12.0, "{:.1f}")
    )
    if hits is not None and need:
        meters += _meter("Must-last progress", float(hits), float(need), 0.0, float(need) * 1.25, "{:.0f}")
    bt = best_tone(now)
    tone = f" · rotor tone ≈ {bt} Hz" if bt else ""
    body = f'<div style="max-width:680px;margin:10px auto 0">{meters}</div>'
    state = now["state"]
    if state == "BLIND":
        b = card("#6b7a70", "#1a221c", "#c9d3cc", "NO DATA",
                 "no array is delivering audio (" + ", ".join(now.get("reasons") or []) + ")")
    elif now["alarm"]:
        az = now.get("azimuth_deg")
        el = now.get("elevation_deg")
        cf = now.get("loc_confidence")
        loc_parts = []
        if az is not None:
            loc_parts.append(f"AZ {az:.0f}°")
        if el is not None:
            loc_parts.append(f"EL {el:.0f}°")
        if cf:
            loc_parts.append(f"CONF {int(round(cf * 100))}%")
        loc_str = (" · " + " · ".join(loc_parts)) if loc_parts else ""
        drone_img = (
            f'<img src="{DRONE_ICON_URI}" style="width:44px;height:44px;vertical-align:-11px;margin-right:10px;'
            f'filter:drop-shadow(0 0 8px rgba(255,90,95,.8))" alt="DRONE"/>'
            if DRONE_ICON_URI else ""
        )
        b = card(
            "#ff6b6f",
            "linear-gradient(135deg,#b82025,#730e11)",
            "#ffffff",
            f"{drone_img}DRONE DETECTED",
            (f"triggered by {now['why']}" if now.get("why") else "alarm held") + tone + loc_str,
            body,
            "sk-alarm",
            haz="red",
        )
    else:
        b = card("#2ee86c", "#0f2617", "#39ec75", f"{ICO_SHIELD_OK}NO DRONE",
                 "listening" + (f" · {now['why']} hit" if now.get("why") else ""), body)
    deg = (f'<div style="margin-top:6px;font-size:12px;color:var(--sk-ink2)">STATE <b style="color:#f2f7f3">{state}</b>'
           + (f' ({", ".join(r for r in (now.get("reasons") or []))})' if state != "OK" else "")
           + f' · model <b>{preset}</b> · {thr_note} · {time.strftime("%I:%M:%S %p")}</div>')
    return head + b + deg


def chips_html(now, rows):
    w = (now or {}).get("wind_index_db")
    bt = best_tone(now)
    az = (now or {}).get("azimuth_deg")
    el = (now or {}).get("elevation_deg")
    alarm = bool((now or {}).get("alarm"))
    floor_txt = f"{w:.1f} dB" if w is not None else "-74 dBm"
    tone = f"{bt} Hz" if bt else "—"
    az_txt = f"{az:.0f}°" if az is not None else "—"
    el_txt = f"{el:.0f}°" if el is not None else "—"
    ev = len(LIVE.get("events", []))
    az_style = ' style="border-color:#e5484d;color:#ff9497"' if (alarm and az is not None) else ""
    el_style = ' style="border-color:#e5484d;color:#ff9497"' if (alarm and el is not None) else ""
    return (
        f'<div class="sk-chips-row">'
        f'  <span class="sk-chip"><span class="sk-dot" style="background:#2ee86c"></span>Noise Floor: {floor_txt}</span>'
        f'  <span class="sk-chip">{ICO_FREQ} Dominant Freq: {tone}</span>'
        f'  <span class="sk-chip"{az_style}>{ICO_COMPASS} Azimuth: {az_txt}</span>'
        f'  <span class="sk-chip"{el_style}>{ICO_ELEV} Elevation: {el_txt}</span>'
        f'  <span class="sk-chip"><span class="sk-dot" style="background:#e5484d"></span>Acoustic Matches: {ev}</span>'
        f'</div>'
    )


def events_table():
    return [[
        e["start"], e.get("end", "…"), e.get("dur", ""), e.get("why", ""), e.get("tone", ""),
        e.get("az", ""), e.get("el", ""), e.get("peak_nov", ""), e.get("peak_p", ""),
    ] for e in reversed(LIVE.get("events", []))]


EV_COLS = ["start", "end", "duration (s)", "triggered by", "rotor tone (Hz)", "azimuth (°)", "elevation (°)",
           "peak new-rotor", "peak model p"]


# ------------------------------------------------------------------ session raw data & log downloads
def raw_sessions():
    """Return available raw session folders (newest first) in logs/raw_* and venue/*."""
    found = []
    for pattern in (os.path.join(LOG_DIR, "raw_*"), os.path.join(ROOT, "venue", "*")):
        for d in glob.glob(pattern):
            if os.path.isdir(d) and glob.glob(os.path.join(d, "*.pkt")):
                found.append((os.path.getmtime(d), os.path.relpath(d, ROOT)))
    found.sort(key=lambda x: -x[0])
    return [p for _, p in found]


def log_files():
    """Return available system JSONL log files (newest first) in logs/."""
    found = []
    for f in glob.glob(os.path.join(LOG_DIR, "*.jsonl")):
        if os.path.isfile(f):
            found.append((os.path.getmtime(f), os.path.basename(f)))
    found.sort(key=lambda x: -x[0])
    return [p for _, p in found]


def prepare_raw_zip(session_rel):
    """Zip the selected raw session folder (.pkt files + meta.json) for individual download."""
    if not session_rel:
        raise gr.Error("No raw session recorded yet. Start a live session first.")
    folder = session_rel if os.path.isabs(session_rel) else os.path.join(ROOT, session_rel)
    if not os.path.isdir(folder):
        raise gr.Error(f"Raw session folder not found: {session_rel}")
    safe_name = session_rel.replace("/", "_").replace("\\", "_")
    zpath = os.path.join(EXPORT_DIR, f"{safe_name}.zip")
    with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_STORED) as zf:
        for fn in sorted(os.listdir(folder)):
            fp = os.path.join(folder, fn)
            if os.path.isfile(fp):
                zf.write(fp, arcname=os.path.join(os.path.basename(folder), fn))
    return zpath


def prepare_log_download(log_name):
    """Return the path to the selected system .jsonl log file for individual download."""
    if not log_name:
        raise gr.Error("No system log file available yet. Start a live session first.")
    p = os.path.join(LOG_DIR, log_name)
    if not os.path.isfile(p):
        raise gr.Error(f"System log not found: {log_name}")
    return p


def refresh_downloads():
    rs = raw_sessions()
    ls = log_files()
    return (
        gr.update(choices=rs, value=rs[0] if rs else None),
        gr.update(choices=ls, value=ls[0] if ls else None),
    )


def logit(p):
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def set_thr(v):
    LIVE["thr"] = float(v)


def set_nov(v):
    LIVE["nov_thr"] = float(v)


def set_hold(v):
    LIVE["hold_s"] = float(v)


def hold_rule(hold_s):
    need = max(2, round(2 * hold_s))
    return need, need + max(3, need // 3)


def site_file(cal):
    if not cal or cal == BUNDLED:
        return None
    f = os.path.join(CAL_DIR, cal)
    try:
        return f if "site_delta" in json.load(open(f)) else None
    except Exception:
        return None


def nov_default(d):
    q = d.get("novelty_bg_quantiles") or {}
    return round(max(3.0, q["p50"] + 1.2), 1) if "p50" in q else 3.2


def model_thr(d):
    if d.get("bg_logit_max_max") is not None:
        return max(d["thr_logit"], d["bg_logit_max_max"]) + 0.5
    return d.get("thr_logit_max", d["thr_logit"])


def cal_to_slider(preset, cal):
    try:
        f, _ = thr_path(preset, False, cal)
        d = json.load(open(f))
        t = model_thr(d)
        return (gr.update(value=round(min(0.999, sigmoid(t)), 3)),
                gr.update(value=nov_default(d)) if d.get("novelty_base") else gr.update())
    except Exception:
        return gr.update(), gr.update()


def presence_marker(label, distance):
    session = LIVE.get("presence")
    if not session or session.mode != "live" or LIVE.get("last_now") is None:
        return "Start the SkyEar 8 live arrays first. Replays cannot be labeled."
    if label not in pp.LABELS:
        raise gr.Error("Choose an observer label.")
    metres = None
    if label in ("drone", "multi", "drone + generator") and distance:
        if not math.isfinite(distance) or not 0 < distance <= 65535:
            raise gr.Error("Enter a positive measured distance or leave it blank.")
        metres = round(distance, 1)
    LIVE["observer"] = dict(label=label, distance_m=metres, marked_at=time.time())
    return "Marked **"+label+"**"+(f" at {metres:g} m" if metres else "")+" · "+time.strftime("%H:%M:%S")


def presence_recording(choice, custom, temperature=32.,preset=pp.PRESET):
    path = choice if choice in pp.DEMOS and not (custom or "").strip() else resolve_session(choice, custom)[0]
    rows = []
    session = pp.Session(pp.SERVER, ARRAY_IPS, path, temperature=temperature,preset=preset)
    yield f"### Loading {preset} on this PC…", None, None, [], pp.NOTE
    try:
        with contextlib.closing(session.rows()) as stream:
            for r in stream:
                rows.append(r)
                if len(rows)%40 == 0:
                    yield f"### {r['t_s']:.1f} seconds processed", None, None, [], pp.NOTE
    except Exception as exc:
        raise gr.Error(f"SkyEar 8 recording stopped. {exc}") from exc
    yield pp.summary(rows), pp.chart(rows, plt) if rows else None, None, pp.table(rows), pp.NOTE


def set_temperature(temp):
    if temp is None or not math.isfinite(temp) or not -10 <= temp <= 55:
        raise gr.Error("Enter a measured air temperature from -10 to 55 °C.")
    session = LIVE.get("presence")
    if session is not None and session.mode == "live" and not session.stop.is_set():
        session.set_temperature(temp)
        return f"Requested {temp:g} °C. Check the applied value on the radar."
    return f"{temp:g} °C for the next run. Replays keep the starting value."


def learn_site_noise():
    session = LIVE.get("presence")
    if session is not None and session.mode == "live" and not session.stop.is_set():
        session.learn_site(15.0)
        return "Learning site noise for 15 s (keep drones away) — saves automatically when done."
    return "Start Live arrays first, then press Learn site (15 s) with no drone flying."


def clear_site_noise():
    import nf_tracker
    removed = nf_tracker.clear_saved_site()
    return "Cleared saved site noise profile." if removed else "No saved site noise profile found."


def presence_live(source, arrays, choice, device, temperature=32.,preset=pp.PRESET):
    if temperature is None or not math.isfinite(temperature) or not -10<=temperature<=55:
        raise gr.Error("Enter a measured air temperature from -10 to 55 °C.")
    stop_live()
    GPT.set_on(False)
    replay = not str(source).startswith(("Real", "Live"))
    path = None
    if replay:
        path = choice if choice in pp.DEMOS else resolve_session(choice, "")[0]
    selected = {k: ARRAY_IPS[k] for k in _parse_arrays(arrays)}
    session = pp.Session(device, selected, path, replay, temperature,preset)
    mode = "replay" if replay else "live"
    LIVE.update(stop=False, presence=session, last_now=None, observer={"label":"unknown"},
                preset=preset, raw_dir=None)
    LIVE.setdefault("events", [])
    hist = collections.deque(maxlen=600)
    alerts = active = usable = reviews = 0
    note = "Loading the local SkyEar 8 model…"
    def show(banner, row=None):
        mark = LIVE.get("observer", {})
        label = mark.get("label","unknown")
        if mark.get("distance_m"):
            label += f" · {mark['distance_m']:g} m"
        return (banner, "", None, pp.table(list(hist)[-15:][::-1]), note, None,
                pp.timeline(hist, label if not replay else "replay", row), array_status_html(row), header_html(row))
    try:
        yield show(pp.card("STARTING "+preset.upper(), note))
        if LIVE.get("presence") is not session:
            return
        if not replay:
            pp.validate_route(selected)
        log_path, log = pp.log_file(LOG_DIR, mode)
        LIVE["log_path"] = str(log_path)
        note = f"**{mode.upper()}** · {preset} on this PC · {log_path.name}. Angles describe one sound. A whine by itself does not identify a drone."
        with log, contextlib.closing(session.rows()) as stream:
            for row in stream:
                if LIVE.get("presence") is not session or LIVE["stop"]:
                    return
                if not replay:
                    row["observer"] = LIVE["observer"]
                pp.log(log, row)
                LIVE["last_now"] = row
                hist.append(row)
                pp.update_event(LIVE["events"], row)
                usable += int(row["drone_present"] is not None)
                active += int(row["drone_present"] is True)
                alerts += int(row["alarm_onset"])
                reviews += int(bool(row.get("acoustic_review")))
                yield show(pp.banner(row), row)
        message = (f"{alerts} alert start{'s' if alerts != 1 else ''} · {active}/{usable} usable updates active · {reviews} review updates." if usable
                   else "No usable audio in this recording.")
        final = pp.card("REPLAY COMPLETE", message)
    except Exception as exc:
        final = pp.card("SIGNAL UNAVAILABLE", str(exc))
    finally:
        session.close()
        if LIVE.get("presence") is session:
            LIVE.update(presence=None, last_now=None)
    if not LIVE["stop"] and not LIVE.get("presence"):
        yield show(final)


def run_live(preset, source, arrays, cal, replay_choice, thr_prob, device, nov_thr=3.2, hold_s=6.0, temperature=32.):
    if preset in pp.PRESETS:
        yield from presence_live(source, arrays, replay_choice, device, temperature,preset)
        return
    LIVE["preset"] = preset
    stop_live()
    LIVE["stop"] = False
    LIVE.setdefault("events", [])
    LIVE["thr"] = float(thr_prob)
    LIVE["nov_thr"] = float(nov_thr)
    LIVE["hold_s"] = float(hold_s)
    sf = site_file(cal)
    warn = ("" if sf else "⚠ **No site normalisation**: this calibration file is old or bundled. Press "
            "**Calibrate here (NO drone flying)** first: at this site the raw model scores ~0.98 on background.")
    if sf:
        try:
            _, w = thr_path(preset, False, cal)
            warn = w
        except Exception:
            pass
    stamp = time.strftime("%Y%m%d_%I%M%S%p")
    log_path = os.path.join(LOG_DIR, f"live_{preset}_{stamp}.jsonl")
    raw_dir = os.path.join(LOG_DIR, f"raw_{preset}_{stamp}")
    LIVE["log_path"] = log_path
    LIVE["raw_dir"] = None  # raw recording disabled (~45 GB/h); add "--raw_dir", raw_dir to the cmd to re-enable
    cmd = live_cmd(preset, source, arrays, replay_choice,
                   ["--thr", "-50", "--log", log_path, "--clip_dir", CLIP_DIR]  # raw .pkt recording off
                   + (["--site_norm", sf] if sf else []),
                   device)
    thr_note = f"{'GPU' if '--device' in cmd and cmd[cmd.index('--device') + 1] == 'cuda' else 'CPU'} · log {os.path.basename(log_path)}"
    votes = collections.deque(maxlen=60)
    prev_alarm = False
    err = []
    LIVE["proc"] = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1,
                                    start_new_session=True)
    threading.Thread(target=lambda: err.extend(LIVE["proc"].stderr), daemon=True).start()
    start_replay(source, replay_choice)
    note = [warn] if warn else []
    note.append("Alarm = **model probability above its threshold OR new-rotor score above its threshold**, in "
                "a sustained run (**Must last** slider: cars / trucks passing are 3-4 s bells, a drone stays). "
                "All sliders apply at once. Lower them to catch more (more false alarms).")
    rows, q, lock = [], [], threading.Lock()

    def reader(p):
        for line in p.stdout:
            if line.startswith("{"):
                try:
                    m = json.loads(line)
                except ValueError:
                    continue
                if "t_s" in m:
                    with lock:
                        q.append(m)

    threading.Thread(target=reader, args=(LIVE["proc"],), daemon=True).start()
    yield (banner_html(None, "STARTING…"), "", None, [], "\n\n".join(note), plot_acoustic_panel([], None),
           chips_html(None, []), array_status_html(None), header_html(None))
    while not LIVE["stop"]:
        time.sleep(0.5)
        with lock:
            new, q[:] = list(q), []
        for m in new:
            if m["state"] == "BLIND" or m.get("prob") is None:
                votes.clear()
                alarm = False
            else:
                by_m = m["prob"] > LIVE["thr"]
                nv = m.get("novelty")
                by_n = nv is not None and nv > LIVE["nov_thr"]
                votes.append(by_m or by_n)
                m["why"] = " + ".join(w for w, b in (("model", by_m), ("new rotor", by_n)) if b)
                need, win = hold_rule(LIVE.get("hold_s", 5.0))
                v = list(votes)
                alarm = sum(v[-5:]) >= 2 if prev_alarm else sum(v[-win:]) >= need
                m["hits"], m["need"] = sum(v[-win:]), need
            m["alarm"], m["alarm_onset"] = alarm, alarm and not prev_alarm
            bt = best_tone(m)
            if alarm and not prev_alarm:
                LIVE["events"].append(dict(
                    start=time.strftime("%I:%M:%S %p"),
                    t0=m["t_avail_s"],
                    why=m.get("why", ""),
                    peak_nov=m.get("novelty"),
                    peak_p=m.get("prob"),
                    tone=bt or "",
                    az=f"{m['azimuth_deg']:.0f}" if m.get("azimuth_deg") is not None else "",
                    el=f"{m['elevation_deg']:.0f}" if m.get("elevation_deg") is not None else "",
                ))
            if alarm and LIVE["events"]:
                e = LIVE["events"][-1]
                e["end"], e["dur"] = time.strftime("%I:%M:%S %p"), round(m["t_avail_s"] - e["t0"] + 0.5, 1)
                if m.get("azimuth_deg") is not None:
                    e["az"] = f"{m['azimuth_deg']:.0f}"
                if m.get("elevation_deg") is not None:
                    e["el"] = f"{m['elevation_deg']:.0f}"
                if m.get("novelty") is not None and (e["peak_nov"] is None or m["novelty"] > e["peak_nov"]):
                    e["peak_nov"] = m["novelty"]
                    e["tone"] = bt or e["tone"]
                if m.get("prob") is not None and (e["peak_p"] is None or m["prob"] > e["peak_p"]):
                    e["peak_p"] = m["prob"]
                if m.get("why") and m["why"] not in e["why"]:
                    e["why"] = (e["why"] + " + " + m["why"]).strip(" +")
            if not alarm:
                m["drones"], m["drone_count"] = [], 0
            prev_alarm = alarm
            rows.append(m)
        rows[:] = rows[-600:]
        if LIVE["proc"] is None or LIVE["proc"].poll() is not None:
            LIVE["last_now"] = None
            tail = "".join(e for e in err if "pynvml" not in e and "FutureWarning" not in e)[-1200:]
            yield (banner_html(None, "STOPPED"), f"```\n{tail}\n```", None, table(rows, 20), "\n\n".join(note),
                   plot_acoustic_panel(rows, None), chips_html(None, rows), array_status_html(None), header_html(None))
            break
        if not rows:
            LIVE["last_now"] = None
            yield (banner_html(None, "WAITING FOR AUDIO…"), "", None, [], "\n\n".join(note),
                   plot_acoustic_panel([], None), chips_html(None, rows), array_status_html(None), header_html(None))
            continue
        LIVE["last_now"] = rows[-1]
        yield (banner_html(rows[-1], preset=preset, thr_note=thr_note), verdict(rows),
               plot_prob(rows, logit(LIVE["thr"]), f"Live · {preset} (last 5 min)"), table(rows, 15)[::-1],
               "\n\n".join(note), plot_acoustic_panel(rows, rows[-1]), chips_html(rows[-1], rows),
               array_status_html(rows[-1]), header_html(rows[-1]))
        plt.close("all")


def live_calibrate(preset, source, arrays, replay_choice, secs, device="GPU"):
    stop_live()
    LIVE["stop"] = False
    secs = int(secs)
    out = os.path.join(CAL_DIR, f"here_{preset}_{time.strftime('%Y%m%d_%I%M%p')}.json")
    cmd = live_cmd(preset, source, arrays, replay_choice, ["--calibrate", out, "--duration", str(secs)], device)
    LIVE["proc"] = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
                                    start_new_session=True)
    start_replay(source, replay_choice)
    t0 = time.time()
    while LIVE["proc"] is not None and LIVE["proc"].poll() is None and not LIVE["stop"]:
        left = max(0, secs + 6 - int(time.time() - t0))
        yield (f"### ⏺ Calibrating {preset}: keep **all drones away and switched off** · about {left} s left",
               gr.update(), gr.update(), gr.update(), gr.update())
        time.sleep(1)
    _kill(LIVE["replay"])
    if not os.path.exists(out):
        err = LIVE["proc"].stderr.read()[-800:] if LIVE["proc"] else ""
        yield f"### Calibration failed\n```\n{err}\n```", gr.update(), gr.update(), gr.update(), gr.update()
        return
    d = json.load(open(out))
    d.update(preset=preset, with_tree=False, created=time.strftime("%Y-%m-%d %I:%M %p"), source=source)
    json.dump(d, open(out, "w"), indent=1)
    upd = gr.update(choices=cal_files(), value=os.path.basename(out))
    nv = d.get("novelty_thr")
    yield (f"### ✓ Saved {os.path.basename(out)} ({d['n_windows']} windows, site normalisation "
           f"{'ON' if 'site_delta' in d else 'missing'}): model threshold **{min(0.999, sigmoid(model_thr(d))):.3f}**, "
           f"new-rotor threshold **{nov_default(d):.1f}**. Sliders set; press **Start**.", upd, upd,
           gr.update(value=round(min(0.999, sigmoid(model_thr(d))), 3)),
           gr.update(value=nov_default(d)) if nv is not None else gr.update())


# ------------------------------------------------------------------ layout
def tactical_theme():
    t = gr.themes.Base(
        primary_hue=gr.themes.colors.green,
        neutral_hue=gr.themes.colors.gray,
    )
    v = dict(
        body_background_fill="#0c120e",
        body_text_color="#e5eee7",
        body_text_color_subdued="#879c8c",
        background_fill_primary="#131c15",
        background_fill_secondary="#0f1711",
        block_background_fill="transparent",
        block_border_color="#2a3a2d",
        block_border_width="0px",
        block_label_background_fill="#18241b",
        block_label_text_color="#dce7de",
        block_title_text_color="#dce7de",
        block_info_text_color="#7d9283",
        border_color_primary="#2a3a2d",
        input_background_fill="#152018",
        input_border_color="#2d3f32",
        color_accent="#2ee86c",
        color_accent_soft="#163a21",
        slider_color="#2ee86c",
        button_primary_background_fill="#2ee86c",
        button_primary_text_color="#041d0c",
        button_secondary_background_fill="#1e2a21",
        button_secondary_text_color="#d7e4d9",
        button_cancel_background_fill="#1e2a21",
        button_cancel_text_color="#d7e4d9",
        table_even_background_fill="#121b14",
        table_odd_background_fill="#0f1711",
        table_border_color="#2a3a2d",
        checkbox_background_color="#0f1711",
        checkbox_border_color="#2a3a2d",
    )
    ok = {}
    for k, val in v.items():
        for kk in (k, k + "_dark"):
            if hasattr(t, kk):
                ok[kk] = val
    return t.set(**ok)


def build():
    presets = sorted(PRESETS)
    model_choices = pp.PRESETS+presets
    sample_choices = ["None (Live)"] + sessions()
    dev_choices = ["GPU (RTX 3060)", "CPU"] if HAS_GPU else ["CPU (GPU unavailable)"]
    dev_default = dev_choices[0]

    with gr.Blocks(title="SkyEar 360 · Local Windows edition", fill_width=True) as ui:
        hdr_html = gr.HTML(header_html())

        with gr.Tab("LIVE MONITOR"):
            # FIRST PANEL: MODEL AND AUDIO SOURCE
            with gr.Column(elem_classes="sk-panel",elem_id="sky-setup"):
                with gr.Row(elem_classes="sk-setup-row"):
                    with gr.Column(scale=1, elem_classes="sk-setup-card"):
                        gr.HTML(_lbl(ICO_SETUP_MODEL, "Model"))
                        p3 = gr.Dropdown(model_choices, value=pp.PRESET, show_label=False, elem_id="sky-model")
                    with gr.Column(scale=1, elem_classes="sk-setup-card"):
                        gr.HTML(_lbl(ICO_SETUP_CPU, "Run on"))
                        dev3 = gr.Dropdown([pp.SERVER], value=pp.SERVER, interactive=False, show_label=False)
                    with gr.Column(scale=1, elem_classes="sk-setup-card"):
                        gr.HTML(_lbl(ICO_SETUP_SRC, "Source"))
                        src3 = gr.Dropdown(["Live arrays (128x3)", "Replay a sample"],
                                           value="Live arrays (128x3)", show_label=False, elem_id="sky-source")
                    with gr.Column(scale=1, elem_classes="sk-setup-card"):
                        gr.HTML(_lbl(ICO_SETUP_ARRAYS, "Arrays to use"))
                        ar3 = gr.Dropdown(ARRAY_CHOICES, value="All active", show_label=False)
                    with gr.Column(scale=1, elem_classes="sk-setup-card"):
                        gr.HTML(_lbl(ICO_SETUP_REPLAY, "Sample (replay only)"))
                        rs3 = gr.Dropdown(pp.DEMOS+sample_choices[1:], value=pp.DEMO, show_label=False, elem_id="sky-sample",interactive=False)

            # Main 2-column tactical grid
            with gr.Row(equal_height=False, elem_classes="sk-main-grid"):
                with gr.Column(scale=3,elem_id="sky-instrument-column"):
                    with gr.Column(elem_classes=["sk-panel", "sk-plot-wrap"]):
                        acoustic_title = gr.HTML(panel_head("ACOUSTIC SPECTROGRAM & WATERFALL (128-MIC ARRAY)"), visible=False)
                        timeline_title = gr.HTML(panel_head("SOUND DIRECTION  ·  0° FORWARD"))
                        wf3 = gr.Plot(show_label=False, container=False, visible=False)
                        chips3 = gr.HTML(pp.timeline([]))
                        arr3 = gr.HTML(array_status_html(None))

                with gr.Column(scale=2,elem_id="sky-control-column"):
                    with gr.Column(elem_classes="sk-panel"):
                        ban3 = gr.HTML(pp.standby(), elem_id="presence-status")
                        with gr.Row():
                            go3 = gr.Button("▶ START", variant="primary", scale=7, elem_id="startbtn")
                            st3 = gr.Button("■ STOP", variant="stop", scale=3, elem_id="stopbtn")
                        v3 = gr.Markdown(visible=False)

                    with gr.Column(elem_classes="sk-panel") as ensemble_controls:
                        gr.HTML(panel_head("SKYEAR 9 · FIELD ENGINE", "Local CPU · SkyEar BPF v2 (500 m + 8,640-perm + SVD/Kalman)"))
                        gr.HTML('<div class="sk8-info">Local audio only. Select <b>SkyEar BPF v2</b> for the combined 500 m + permutation bank + SVD/Kalman spatial engine, or <b>SkyEar 8 BPF</b> for strict neural/BPF mode. All presets log in parallel.</div>')
                        with gr.Row(equal_height=True):
                            air3 = gr.Number(value=32,precision=1,minimum=-10,maximum=55,label="Air temperature (°C)",elem_id="air-temperature",min_width=130)
                            apply_air = gr.Button("Apply °C",elem_id="apply-air",min_width=95,scale=0)
                        air_note = gr.Markdown("Set plate angles in **Array layout** before Start. Use Apply °C to change temperature while live.")
                        apply_air.click(set_temperature,air3,air_note,queue=False,show_progress="hidden")
                        with gr.Row(equal_height=True):
                            learn_site_btn = gr.Button("Learn site (15 s)", elem_id="learn-site", scale=2)
                            clear_site_btn = gr.Button("Clear site", elem_id="clear-site", scale=1)
                        site_note = gr.Markdown("Optional: press **Learn site (15 s)** with no drone flying to save a Rank-3 SVD spatial noise profile.")
                        learn_site_btn.click(learn_site_noise, None, site_note, queue=False, show_progress="hidden")
                        clear_site_btn.click(clear_site_noise, None, site_note, queue=False, show_progress="hidden")
                        gr.HTML(panel_head("OBSERVER LOG", "Mark the scene when it changes. Labels never affect the alarm."))
                        with gr.Row():
                            observed = gr.Dropdown(pp.LABELS, value="unknown", label="Confirmed scene")
                            distance = gr.Number(value=None, minimum=0, label="Drone distance (m, optional)")
                        mark = gr.Button("Mark current scene")
                        marked = gr.Markdown("Choose unknown for unconfirmed intervals.")
                        mark.click(presence_marker, [observed, distance], marked, queue=False)
                        gr.HTML('<div class="sk8-info">Verify alerts by observation. Traffic can trigger an alert, and quiet drones can be missed. Detection at 400 m is unverified.</div>')
                    with gr.Column(elem_classes="sk-panel",visible=False) as sensitivity:
                        gr.HTML(panel_head("SENSITIVITY", "Applies instantly. Lower = catches more, more false alarms"))
                        nov3 = gr.Slider(
                            2.0, 30.0, value=3.2, step=0.1,
                            label="New-rotor threshold",
                            info="harmonic comb not in this site's background (3.2 caught the drone)",
                        )
                        vot3 = gr.Slider(
                            0, 15, value=6, step=0.5,
                            label="Must last at least (s)",
                            info="0 = instant; 5–6 s rejects passing cars / trucks",
                        )
                        thr3 = gr.Slider(
                            0.50, 0.999, value=0.98, step=0.001,
                            label="Model threshold (drone probability)",
                            info="set by calibration",
                        )

                    with gr.Column(elem_classes="sk-panel",visible=False) as gpt_settings:
                        gpt3 = gr.Checkbox(False,visible=False)
                        gptkey3 = gr.Textbox(visible=False)
                        gptbox3 = gr.HTML(visible=False)

                    with gr.Column(elem_classes="sk-panel",visible=False) as cal_settings:
                        gr.HTML(panel_head("CALIBRATION", "Run once per site, with no drone flying"))
                        k3 = gr.Dropdown(cal_files(), value=BUNDLED, label="Calibration file (sets the sliders)")
                        secs3 = gr.Slider(10, 300, value=60, step=10, label="Calibration length (s)")
                        cal3 = gr.Button("⊗ CALIBRATE HERE (NO DRONE FLYING)", elem_id="calbtn")
                        calmsg3 = gr.Markdown()

            # SESSION DATA & SYSTEM LOGS DOWNLOAD BAR (individual downloads)
            with gr.Column(elem_classes="sk-panel"):
                gr.HTML(panel_head("SESSION DATA & SYSTEM LOGS",
                                   "Download raw 128-mic UDP session packets (.zip) or system detection/localization logs (.jsonl) individually"))
                with gr.Row(elem_classes="sk-setup-row"):
                    with gr.Column(scale=4, elem_classes="sk-setup-card"):
                        gr.HTML(_lbl(ICO_DL_RAW, "Raw session recording (.pkt folder)"))
                        raw_sel = gr.Dropdown(raw_sessions(), value=(raw_sessions() or [None])[0], show_label=False)
                        dl_raw_btn = gr.Button("⬇ DOWNLOAD RAW SESSION DATA (.ZIP)", elem_classes="sk-dl-btn")
                        dl_raw_file = gr.File(label="Raw session archive", interactive=False, height=70)
                    with gr.Column(scale=4, elem_classes="sk-setup-card"):
                        gr.HTML(_lbl(ICO_DL_LOG, "System log file (.jsonl)"))
                        log_sel = gr.Dropdown(log_files(), value=(log_files() or [None])[0], show_label=False)
                        dl_log_btn = gr.Button("⬇ DOWNLOAD SYSTEM LOG (.JSONL)", elem_classes="sk-dl-btn")
                        dl_log_file = gr.File(label="System log file", interactive=False, height=70)
                    with gr.Column(scale=1, elem_classes="sk-setup-card"):
                        gr.HTML(_lbl(ICO_SETUP_REPLAY, "Sync"))
                        ref_dl_btn = gr.Button("↻ REFRESH LIST", elem_classes="sk-dl-btn")

            dl_raw_btn.click(prepare_raw_zip, raw_sel, dl_raw_file)
            dl_log_btn.click(prepare_log_download, log_sel, dl_log_file)
            ref_dl_btn.click(refresh_downloads, None, [raw_sel, log_sel])

            # Collapsible Timeline & Live Updates drawer (keeps main view clean & exact to reference)
            with gr.Accordion("DETECTION TIMELINE & LIVE UPDATES (LAST 5 MIN)", open=False):
                with gr.Column(elem_classes="sk-panel"):
                    pn3 = gr.Markdown(pp.NOTE)
                    f3 = gr.Plot(show_label=False)
                    n3 = gr.Markdown()
                    d3 = gr.Dataframe(headers=COLS, wrap=True)

            def switch_model(preset, source):
                stop_live()
                LIVE["preset"] = preset
                GPT.set_on(False)
                ensemble = preset in pp.PRESETS
                playback = str(source).startswith("Replay")
                samples = (pp.DEMOS if ensemble else [])+sessions()
                return (gr.update(choices=[pp.SERVER] if ensemble else dev_choices,
                                  value=pp.SERVER if ensemble else dev_default, interactive=not ensemble),
                        gr.update(choices=samples, value=samples[0] if samples else None, interactive=playback),
                        gr.update(visible=ensemble), gr.update(visible=ensemble),
                        *[gr.update(visible=(not ensemble and i != 1)) for i in range(5)],
                        pp.standby(preset=preset) if ensemble else banner_html(None), pp.timeline([]) if ensemble else chips_html(None, []),
                        header_html(), array_status_html(), PRESET_NOTE.get(preset,""), False, "", [], None, "")
            def select_source(source):
                stop_live()
                return gr.update(interactive=str(source).startswith("Replay")), (pp.standby(preset=LIVE["preset"]) if LIVE["preset"] in pp.PRESETS else banner_html(None)), "", (pp.timeline([]) if LIVE["preset"] in pp.PRESETS else chips_html(None, []))

            thr3.change(set_thr, thr3, None)
            nov3.change(set_nov, nov3, None)
            vot3.change(set_hold, vot3, None)
            k3.change(cal_to_slider, [p3, k3], [thr3, nov3])
            ev = go3.click(
                run_live,
                [p3, src3, ar3, k3, rs3, thr3, dev3, nov3, vot3, air3],
                [ban3, v3, f3, d3, n3, wf3, chips3, arr3, hdr_html], show_progress="hidden",
            )
            p3.change(switch_model, [p3, src3], [dev3, rs3, ensemble_controls, timeline_title,
                      sensitivity, gpt_settings, cal_settings, wf3, acoustic_title, ban3, chips3, hdr_html,
                      arr3, pn3, gpt3, marked, d3, f3, n3], cancels=[ev])
            src3.change(select_source, src3, [rs3, ban3, marked, chips3], cancels=[ev])
            def clear_status():
                return stop_live(), "", pp.timeline([]) if LIVE["preset"] in pp.PRESETS else chips_html(None, [])
            def settle_status():
                # A queued final stream update can arrive just after a browser cancellation.
                time.sleep(.35)
                if not LIVE["stop"] or LIVE.get("presence") or LIVE.get("proc"):
                    return gr.skip(), gr.skip()
                if LIVE["preset"] in pp.PRESETS:
                    return pp.standby(preset=LIVE["preset"]), pp.timeline([])
                return gr.skip(), gr.skip()
            stopped = st3.click(clear_status, None, [ban3, marked, chips3], cancels=[ev], queue=False)
            stopped.then(settle_status, None, [ban3, chips3], queue=False, show_progress="hidden")
            stopped.then(refresh_downloads, None, [raw_sel, log_sel]).then(
                poll_array_status, None, [hdr_html, arr3]
            )
            gr.Timer(4.0).tick(poll_array_status, None, [hdr_html, arr3])
            gpt3.change(gpt_toggle, [gpt3, gptkey3], gptbox3)
            gptkey3.change(lambda k: (GPT.set_key(k or ""), gpt_html())[1], gptkey3, gptbox3)
            gr.Timer(1.0).tick(gpt_html, None, gptbox3)

        import array_layout
        array_layout.editor(gr)

        with gr.Tab("TEST RECORDING"):
            with gr.Column(elem_classes="sk-panel"):
                gr.HTML(panel_head("RECORDING ANALYSIS", "SkyEar 8 processes the selected recording locally."))
                with gr.Row():
                    s1 = gr.Dropdown(pp.DEMOS+sessions(), value=pp.DEMO, label="Sample / venue recording")
                    c1 = gr.Textbox(label="…or a folder path (with A8.pkt, B2.pkt, C9.pkt)", placeholder="/path/to/recording")
                with gr.Row():
                    p1 = gr.Dropdown(model_choices, value=pp.PRESET, label="Model preset")
                    t1 = gr.Checkbox(False, label="add trees (more false alarms in tests)", visible=False)
                    h1 = gr.Checkbox(False, label="hardened (≥2 arrays agree on rotor f0)", visible=False)
                    k1 = gr.Dropdown(cal_files(), value=BUNDLED, label="Threshold", visible=False)
                air1 = gr.Slider(-10,55,value=32,step=.5,label="Recorded air temperature (°C)")
                def recording_preset(preset, current):
                    ensemble = preset in pp.PRESETS
                    choices = (pp.DEMOS if ensemble else []) + sessions()
                    value = current if current in choices else next(iter(choices), None)
                    return (gr.update(choices=choices, value=value), *[gr.update(visible=not ensemble) for _ in range(3)],
                            pp.NOTE if ensemble else "", "", None, None, [], gr.update(visible=ensemble))
                b1 = gr.Button("▶ RUN DETECTOR", variant="primary", elem_id="startbtn")
                n1 = gr.Markdown(pp.NOTE)
                v1 = gr.Markdown()
                f1 = gr.Plot(label="Detection timeline")
                a1 = gr.Plot(label="Per array")
                d1 = gr.Dataframe(headers=COLS, label="Every 0.5 s update", wrap=True)
                p1.change(recording_preset, [p1, s1], [s1, t1, h1, k1, n1, v1, f1, a1, d1, air1])
                b1.click(run_recording, [s1, c1, p1, t1, h1, k1, air1], [v1, f1, a1, d1, n1])

        with gr.Tab("CALIBRATE FROM RECORDING"):
            with gr.Column(elem_classes="sk-panel"):
                gr.HTML(panel_head("SITE CALIBRATION FROM RECORDING",
                                   "Use a recording made with no drone flying (put the folder in venue/ to see it)"))
                with gr.Row():
                    s2 = gr.Dropdown(sessions(), label="Background recording (no drone)")
                    c2 = gr.Textbox(label="…or a folder path")
                with gr.Row():
                    p2 = gr.Dropdown(presets, value="v5", label="Model preset")
                    t2 = gr.Checkbox(False, label="with trees")
                    n2 = gr.Textbox("venue", label="Name")
                b2 = gr.Button("⊗ CALIBRATE SITE", elem_id="calbtn")
                o2 = gr.Markdown()
            b2.click(run_calibrate, [s2, c2, p2, t2, n2], [o2, k1, k3])

        with gr.Tab("EVENT HISTORY"):
            with gr.Column(elem_classes="sk-panel"):
                gr.HTML(panel_head("ALARM EVENTS THIS SESSION", "Updates every 2 s · times are this PC's clock"))
                evt = gr.Dataframe(headers=EV_COLS, value=events_table(), wrap=True)
                with gr.Row():
                    evr = gr.Button("Refresh")
                    evc = gr.Button("Clear history")
            gr.Timer(2.0).tick(events_table, None, evt)
            evr.click(events_table, None, evt)
            evc.click(lambda: (LIVE.__setitem__("events", []), [])[1], None, evt)

        with gr.Tab("SYSTEM SETTINGS"):
            with gr.Column(elem_classes="sk-panel"):
                gr.HTML(panel_head("NODE & ARRAY CONFIGURATION", "Active tactical parameters and hardware status"))
                gr.Markdown(
                    f"- **Command / Org**: `{ORG}`\n"
                    f"- **Sector**: `{SITE}` · **Surveillance Node**: `{NODE}` (`{STATE_NODE}`)\n"
                    f"- **Array Network**: `A8 → {ARRAY_IPS['A8']}`, `B2 → {ARRAY_IPS['B2']}`, `C9 → {ARRAY_IPS['C9']}` (UDP port `8088`)\n"
                    f"- **SkyEar 8** runs on this PC. The hardware below applies to legacy presets.\n"
                    f"- **Compute Backend**: `{'CUDA GPU Ready' if HAS_GPU else 'CPU Mode (GPU Unavailable)'}`\n"
                    f"- **Calibration Directory**: `{CAL_DIR}`\n"
                    f"- **Live Logs Directory**: `{LOG_DIR}`"
                )

        cal3.click(live_calibrate, [p3, src3, ar3, rs3, secs3, dev3], [calmsg3, k3, k1, thr3, nov3], cancels=[ev])
    return ui


if __name__ == "__main__":
    import open_window
    open_window.when_ready(int(os.environ.get("PORT",7864)))
    build().queue().launch(
        server_name=os.environ.get("SKYEAR_HOST", "127.0.0.1"),
        server_port=int(os.environ.get("PORT", 7864)),
        inbrowser=not os.environ.get("SKYEAR_NO_BROWSER"),  # the Windows launcher opens its own app window
        css=CSS+pp.CSS,
        head=HEAD_HTML+pp.HEAD,
        theme=tactical_theme(),
        footer_links=[],
    )
