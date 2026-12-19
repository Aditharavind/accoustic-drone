"""Turn the 2026-12-17 field recordings into the data layout build_index() reads, WITHOUT touching the originals.

  data_new/tree_1217/{train,test}/20261217_field/{drone,background}/<session>/
      A8.pkt B2.pkt C9.pkt  -> symlinks to the originals (the background halves are real files, see below)
      meta.json             -> translated to the old format (type, drone_model, truth_xyz, packets, layout)

Session-level split, fixed BEFORE any model sees the data:
  train: R001a (bg 1st half), R002 hexa F20, R003 hexa F50, R005 hexa F150, R011 FPV_A
  test : R001b (bg 2nd half), R004 hexa F100, R008 hexa F200 h5, R009 hexa F200 h10,
         R010 FPV_A (same drone as R011, short), R012 FPV_B (drone type never in training)
  skip : R006, R007 (aborted, 1.7 s)
The only background (R001, generator on) is cut into two halves at a packet-record boundary so the
generator site is in training AND has an unseen half for the false-alarm test.
"""
import json
import os
import sys

SRC = sys.argv[1] if len(sys.argv) > 1 else "data_new/20261217/drone data 17-12-2026/data"
DST = sys.argv[2] if len(sys.argv) > 2 else "data_new/tree_1217"
DATE = "20261217_field"
REC = 8 + 1040
SPLIT = {"R002": "train", "R003": "train", "R005": "train", "R011": "train",
         "R004": "test", "R008": "test", "R009": "test", "R010": "test", "R012": "test"}
MODEL = {"HEXA": "hexa", "FPV_A": "fpv_a", "FPV_B": "fpv_b"}


def translate(m, folder, packets=None, note=""):
    lab = m["labels"]
    typ = "background" if lab["type"] == "background" else "drone"
    t = m.get("truth") or {}
    dist = t.get("distance_m")
    h = t.get("height_m")
    return dict(
        type=typ,
        drone_model=MODEL.get(lab.get("drone")) if typ == "drone" else None,
        drone_state=lab.get("action"),
        truth_xyz=[0.0, float(dist), float(h or 0)] if dist else None,
        duration_s=m.get("duration_s"),
        packets=packets or {a: b.get("packets") for a, b in (m.get("boards") or {}).items()},
        layout=dict(arrays={a: dict(enabled=True, ip=ip) for a, ip in (m.get("arrays") or {}).items()}),
        notes=f"20261217 field; {folder}; marker {lab.get('marker') or '-'} (planned, CHECK); height "
              f"{lab.get('height_m')} m ({lab.get('height_src', '')}); {lab.get('note', '')} {note}".strip(),
        source_folder=folder, height_m=h, distance_m=dist, site=(m.get("setup") or {}).get("site"),
    )


def link_session(src_dir, dst_dir, meta):
    os.makedirs(dst_dir, exist_ok=True)
    for a in ("A8", "B2", "C9"):
        s = os.path.abspath(os.path.join(src_dir, f"{a}.pkt"))
        d = os.path.join(dst_dir, f"{a}.pkt")
        if os.path.exists(s) and not os.path.lexists(d):
            os.symlink(s, d)
    json.dump(meta, open(os.path.join(dst_dir, "meta.json"), "w"), indent=1)


def main():
    for name in sorted(os.listdir(SRC)):
        d = os.path.join(SRC, name)
        if not os.path.isdir(d):
            continue
        rid = name[:4]
        m = json.load(open(os.path.join(d, "meta.json")))
        if rid == "R001":  # split the one background in two halves at a record boundary
            sizes = {a: os.path.getsize(os.path.join(d, f"{a}.pkt")) // REC for a in ("A8", "B2", "C9")}
            for part, split in (("a", "train"), ("b", "test")):
                out = os.path.join(DST, split, DATE, "background", f"R001{part}_" + name[5:])
                os.makedirs(out, exist_ok=True)
                pk = {}
                for a, n in sizes.items():
                    half = n // 2
                    lo, hi = (0, half) if part == "a" else (half, n)
                    pk[a] = hi - lo
                    dst = os.path.join(out, f"{a}.pkt")
                    if not os.path.exists(dst) or os.path.getsize(dst) != pk[a] * REC:
                        with open(os.path.join(d, f"{a}.pkt"), "rb") as f, open(dst, "wb") as g:
                            f.seek(lo * REC)
                            g.write(f.read((hi - lo) * REC))
                meta = translate(m, name, pk, note=f"background half '{part}' of R001")
                meta["duration_s"] = round(min(pk.values()) * 4 / 16000, 2)
                json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)
                print(split, "background", os.path.basename(out), meta["duration_s"], "s")
            continue
        split = SPLIT.get(rid)
        if split is None:
            print("skip", name)
            continue
        meta = translate(m, name)
        link_session(d, os.path.join(DST, split, DATE, meta["type"], name), meta)
        print(split, meta["type"], name, meta["drone_model"], meta["truth_xyz"], meta["duration_s"], "s")


if __name__ == "__main__":
    main()
