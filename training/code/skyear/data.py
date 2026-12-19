"""Session index, label QC and session-level splits."""
from __future__ import annotations

import glob
import json
import math
import os

ARRAYS = ("A8", "B2", "C9")


def norm_model(m: str | None) -> str | None:
    if not m:
        return None
    m = m.lower()
    if "phantom" in m:
        return "phantom"
    if "chinese" in m:
        return "chinese"
    return m.strip().replace(" ", "_")


def build_index(data_root: str) -> list[dict]:
    """One entry per recording folder, from its meta.json."""
    out = []
    for meta_path in sorted(glob.glob(os.path.join(data_root, "*", "*", "*", "meta.json"))):
        d = os.path.dirname(meta_path)
        rel = os.path.relpath(d, data_root)
        date, folder_cls, name = rel.split(os.sep)
        m = json.load(open(meta_path))
        label = m.get("type")
        truth = m.get("truth_xyz")
        notes = (m.get("notes") or "") + " " + (m.get("label_fixed") or "")
        arrays_meta = (m.get("layout") or {}).get("arrays") or {}
        files = {a: os.path.join(d, f"{a}.pkt") for a in ARRAYS if os.path.exists(os.path.join(d, f"{a}.pkt"))}
        enabled = [a for a in files if arrays_meta.get(a, {}).get("enabled", True)]
        e = dict(
            id=f"{date}__{folder_cls}__{name}",
            dir=d,
            date=date,
            label=label,
            folder_class=folder_cls,
            model=norm_model(m.get("drone_model")) if label == "drone" else None,
            state=m.get("drone_state"),
            truth_xyz=truth,
            range_m=round(math.hypot(truth[0], truth[1]), 2) if truth else None,
            duration_s=m.get("duration_s"),
            arrays=enabled,
            files=files,
            packets=m.get("packets") or {},
            notes=notes.strip(),
            relabelled=bool(m.get("label_fixed")) or ("by mistake" in notes),
            indoor="INDOOR" in notes.upper(),
        )
        # role: what the session may be used for
        if label == "drone" and e["indoor"]:
            e["role"] = "hard_case"          # indoor reflections, ground idle: never train/test main metrics
        elif label in ("drone", "background"):
            e["role"] = "main"
        else:
            e["role"] = "unknown"
        if label != folder_cls:
            e["qc_warning"] = f"meta type '{label}' != folder '{folder_cls}'"
        out.append(e)
    return out


# ---- splits ---------------------------------------------------------------
# Background test sessions are whole days, chosen per fold so that the test-background
# date NEVER appears among the training drone sessions. Otherwise the model can learn
# "this day's ambient sound = drone" (seen on 2026-12-16: phantom->chinese with
# 2026-12-07 background in test gave AUC 0.25, i.e. it had learned the date).
BG_TEST_DATES = {
    "phantom_to_chinese": ("20261204_line",),   # Phantom drones are from 12-05 and 12-07
    "chinese_to_phantom": ("20261207_line",),   # Chinese drones are from 11-11
    "synth_to_real": ("20261207_line",),        # no real drone in training at all
}


def _val_pick(entries: list[dict]) -> list[dict]:
    """Deterministic validation pick: every 4th session (offset 1) by id."""
    return sorted(entries, key=lambda e: e["id"])[1::4]


def is_faulty(e: dict, max_disc: int = 10, max_missing: float = 0.2) -> bool:
    """CONTEXT.md 12: recordings with many counter discontinuities / heavy packet loss (e.g. Nov 14 background:
    91 discontinuities) are excluded from clean training and calibration and reported as fault tests."""
    for q in (e.get("qc") or {}).values():
        if not isinstance(q, dict):
            continue
        tot = q.get("packets", 0) + q.get("missing", 0)
        if q.get("discontinuities", 0) > max_disc or (tot and q.get("missing", 0) / tot > max_missing):
            return True
    return False


def make_split(index: list[dict], fold: str, val: bool = False) -> dict:
    """Session-level split. fold in {'phantom_to_chinese', 'chinese_to_phantom', 'all'}.

    val=True moves some *training* sessions (same drone model as training, background
    from training dates) into a validation set used for checkpoint selection / early
    stopping. The test drone model is never touched.
    """
    fault = [e for e in index if e["role"] == "main" and is_faulty(e)]
    main = [e for e in index if e["role"] == "main"]
    drones = [e for e in main if e["label"] == "drone"]
    bgs = [e for e in main if e["label"] == "background"]
    hard = [e for e in index if e["role"] == "hard_case"]
    if fold == "all":
        tr_d, tr_b, test = drones, bgs, []
    else:
        src, dst = {"phantom_to_chinese": ("phantom", "chinese"), "chinese_to_phantom": ("chinese", "phantom"),
                    "synth_to_real": (None, "*")}[fold]
        tr_d = [e for e in drones if e["model"] == src]  # synth_to_real: none (positives are synthetic only)
        bg_test = BG_TEST_DATES[fold]
        tr_b = [e for e in bgs if e["date"] not in bg_test]
        test = [e for e in drones if dst == "*" or e["model"] == dst] + [e for e in bgs if e["date"] in bg_test]
        tr_dates = {e["date"] for e in tr_d}
        assert not tr_dates & set(bg_test), f"test background date {bg_test} overlaps training drone dates {tr_dates}"
    va = _val_pick(tr_d) + _val_pick(tr_b) if val else []
    va_ids = {e["id"] for e in va}
    train = [e for e in tr_d + tr_b if e["id"] not in va_ids]
    # fault sessions are removed AFTER the split so every other session keeps its assignment (val picks unchanged)
    bad = {e["id"] for e in fault}
    train = [e for e in train if e["id"] not in bad]
    va = [e for e in va if e["id"] not in bad]
    test = [e for e in test if e["id"] not in bad]
    return dict(train=train, val=va, test=test, hard=hard, fault=fault)
