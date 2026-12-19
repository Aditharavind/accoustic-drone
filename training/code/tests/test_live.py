"""End-to-end tests for live.py + replay_udp.py on CPU over localhost UDP (no hardware, no pytest).
Run: python code/tests/test_live.py [--out DIR]
Uses a tiny RANDOMLY INITIALISED DroneNet (testing only, not for deployment): checks plumbing and
parity with infer.py, not detection quality.
"""
import argparse
import json
import os
import pickle
import signal
import socket
import subprocess
import sys
import threading
import time
import traceback

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # CPU test
HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
sys.path.insert(0, CODE)

import numpy as np  # noqa: E402
import torch  # noqa: E402

import live  # noqa: E402
import replay_udp  # noqa: E402
from infer import load_array  # noqa: E402
from skyear.pkt import N_MIC, decode_packets, read_pkt  # noqa: E402

OUT = "/tmp/claude-1000/s/288187875094/scratchpad/live_test"
PY = sys.executable
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONUNBUFFERED="1")
WIN = 32000
KEYS = {"t_s", "t_avail_s", "prob", "per_array", "alarm", "alarm_onset", "drone_count", "drones", "state", "wind_index_db",
        "f0_per_array", "f0_agree", "packet_loss_pct", "latency_ms", "proc_ms", "per_array_state", "arrays_alive"}


def free_ports(n):
    socks = [socket.socket(socket.AF_INET, socket.SOCK_DGRAM) for _ in range(n)]
    for s in socks:
        s.bind(("127.0.0.1", 0))
    ports = [s.getsockname()[1] for s in socks]
    for s in socks:
        s.close()
    return ports


def run_replay(args, timeout=60):
    r = subprocess.run([PY, os.path.join(CODE, "replay_udp.py")] + args, capture_output=True, text=True,
                       timeout=timeout, env=ENV)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout.strip().splitlines()[-1])["arrays"]


def start_receivers(mapping=None, shared=None, ring_s=10.0):
    """mapping {name: port} (one port per array) or shared=(port, {name: ip})."""
    stop = threading.Event()
    arrays, rxs = {}, []
    if mapping:
        for k, p in mapping.items():
            arrays[k] = live.ArrayState(k, ring_s=ring_s)
            rxs.append(live.Receiver(live.open_socket(p, "127.0.0.1"), fixed=arrays[k], stop=stop))
    else:
        port, ips = shared
        by_ip = {}
        for k, ip in ips.items():
            arrays[k] = live.ArrayState(k, ring_s=ring_s)
            by_ip[ip] = arrays[k]
        rxs.append(live.Receiver(live.open_socket(port, "0.0.0.0"), by_ip=by_ip, stop=stop))
    for r in rxs:
        r.start()
    return arrays, rxs, stop


def stop_receivers(rxs, stop):
    time.sleep(0.3)  # drain
    stop.set()
    for r in rxs:
        r.join(2)
        r.sock.close()
        assert r.error is None, r.error


# --------------------------------------------------------------------------------------------- unit
def test_ingest_gap_dup_late_wrap_resync_ring():
    rng = np.random.default_rng(0)

    def pk(seqs):
        audio = rng.integers(-2000, 2000, (len(seqs), 4, N_MIC)).astype(np.int16)
        return replay_udp.make_packets(np.array(seqs, np.int64), audio), audio

    # in-order with a gap: identical to the offline decoder
    st = live.ArrayState("A8")
    p, audio = pk([10, 11, 12, 15, 16])
    st.ingest(p[:2], 0.0)
    st.ingest(p[2:], 0.1)  # split over two batches
    ref, info = decode_packets(p)
    assert st.head == len(ref) == 28 and st.missing == 2 == info["missing"] and st.rx == 5
    np.testing.assert_array_equal(st.latest(28), ref)
    # duplicate + late (reordered) packets dropped, wrap 2^32-1 -> 0 is continuous
    st = live.ArrayState("A8")
    p, audio = pk([2**32 - 2, 2**32 - 1, 2**32 - 1, 0, 2**32 - 1, 1, 3])
    st.ingest(p, 0.0)
    assert st.dup == 1 and st.late_n == 1 and st.missing == 1 and st.rx == 5, st.snapshot()
    assert st.head == 6 * 4 and st.last_seq == 3
    exp = np.concatenate([audio[0], audio[1], audio[3], audio[5], np.zeros((4, N_MIC), np.int16), audio[6]])
    np.testing.assert_array_equal(st.latest(24), exp)
    # big jump (device restart) -> resync, no zero-fill; bad sync / bad length counted
    st = live.ArrayState("A8", max_fill_pkts=4000)
    p, audio = pk([100, 101, 900000, 900001])
    p[1, 0] = 0  # corrupt sync
    st.ingest(p, 0.0)
    assert st.resyncs == 1 and st.missing == 0 and st.bad_sync == 1 and st.head == 12, st.snapshot()
    # ring wrap-around: tiny ring, latest() returns the newest samples in order
    st = live.ArrayState("A8", ring_s=0.01)  # 160 samples = 40 packets
    p, audio = pk(list(range(1000, 1100)))
    for i in range(0, 100, 7):
        st.ingest(p[i:i + 7], 0.0)
    np.testing.assert_array_equal(st.latest(160), audio[-40:].reshape(-1, N_MIC))
    # build_window = infer.load_array channel layout
    x = rng.integers(-3000, 3000, (WIN, N_MIC)).astype(np.int16)
    w = live.build_window(x)
    assert w.shape == (9, WIN) and w.dtype == np.float32
    np.testing.assert_allclose(w[0], x.astype(np.float32).mean(1), rtol=1e-6)
    np.testing.assert_array_equal(w[1:], x[:, live.MICS].T.astype(np.float32))


def test_loss_meter():
    m = live.LossMeter(2.0)
    assert m.update(0.0, 0, 0) is None
    assert m.update(1.0, 980, 20) == 2.0
    assert m.update(3.5, 1980, 20) == 0.0  # window moved past the losses


# --------------------------------------------------------------------------------------------- UDP
def test_receiver_loss_accounting_per_port():
    ports = free_ports(3)
    mapping = dict(zip(("A8", "B2", "C9"), ports))
    arrays, rxs, stop = start_receivers(mapping)
    rep = run_replay(["--synthetic", "--ports", ",".join(f"{k}={p}" for k, p in mapping.items()),
                      "--duration", "3", "--loss", "0.03", "--burst_every_s", "1", "--burst_pkts", "40",
                      "--start_counter", str(2**32 - 6000), "--seed", "1"])
    stop_receivers(rxs, stop)
    res = {}
    for k, st in arrays.items():
        s, r = st.snapshot(), rep[k]
        kernel_drops = r["sent"] - s["rx"]
        res[k] = dict(sent=r["sent"], rx=s["rx"], sim_missing=r["missing_between_first_last"],
                      live_missing=s["missing"], kernel_drops=kernel_drops,
                      loss_pct=round(100 * s["missing"] / (s["rx"] + s["missing"]), 2))
        assert s["bad_sync"] == 0 and s["resyncs"] == 0 and s["bad_len"] == 0, s
        # every packet lost on the wire (simulated or in the kernel) shows up as a counter gap
        assert s["missing"] == r["missing_between_first_last"] + kernel_drops, res[k]
        assert s["head"] == 4 * (s["rx"] + s["missing"]) and s["last_seq"] == r["last_counter"]
        span = (r["last_counter"] - r["first_counter"]) % 2**32 + 1  # trailing burst drops are invisible
        assert s["head"] == 4 * span and span >= 3 * 4000 - 60, (s["head"], span)
        assert 3.0 < res[k]["loss_pct"] < 7.5, res[k]  # 3 % random + 40/4000 burst = ~4 %
        x9 = live.build_window(st.latest(WIN))
        assert x9.shape == (9, WIN)
    print("   ", json.dumps(res))
    for k in res:  # accounting above is exact; drops themselves only happen with a tiny rcvbuf on a busy host
        assert res[k]["kernel_drops"] <= 0.01 * res[k]["sent"], f"many kernel drops on loopback: {res}"


def test_shared_port_ip_routing_two_arrays():
    (port,) = free_ports(1)
    ips = {"A8": "127.0.0.8", "B2": "127.0.0.2", "C9": "127.0.0.9"}
    arrays, rxs, stop = start_receivers(shared=(port, ips))
    base = 123456
    rep = run_replay(["--synthetic", "--port", str(port), "--loopback_src", "--arrays", "A8,C9",
                      "--duration", "2.5", "--start_counter", str(base)])
    stop_receivers(rxs, stop)
    a8, b2, c9 = (arrays[k].snapshot() for k in ("A8", "B2", "C9"))
    assert b2["rx"] == 0 and b2["head"] == 0 and arrays["B2"].latest(WIN) is None
    # A8 got counters base.., C9 base+1e6.. (replay offsets the 2nd sent array by 1e6) -> routed by source IP
    assert a8["last_seq"] == rep["A8"]["last_counter"] and base <= a8["last_seq"] < base + 20000
    assert c9["last_seq"] == rep["C9"]["last_counter"] and base + 1_000_000 <= c9["last_seq"] < base + 1_020_000
    assert a8["src"].startswith("127.0.0.8") and c9["src"].startswith("127.0.0.9")
    for s, r in ((a8, rep["A8"]), (c9, rep["C9"])):  # no simulated loss: any gap = kernel drop, still counted
        kd = r["sent"] - s["rx"]
        assert s["missing"] == kd and kd <= 0.01 * r["sent"], (s, r)
        if kd:
            print(f"    note: {kd} kernel drops on loopback (small net.core.rmem_max + bursty local sender)")
    assert a8["head"] == 4 * (rep["A8"]["last_counter"] - rep["A8"]["first_counter"] + 1) >= 2.5 * 16000


def make_session(name, dur, loss=0.01, f0=180.0):
    d = os.path.join(OUT, name)
    run_replay(["--synthetic", "--write_pkt", d, "--duration", str(dur), "--loss", str(loss), "--f0", str(f0),
                "--f0_step", "3", "--seed", "3"])
    return d


def test_file_replay_bit_exact_vs_infer_load_array():
    sess = make_session("sess_parity", 4.0, loss=0.02)
    ports = free_ports(3)
    mapping = dict(zip(("A8", "B2", "C9"), ports))
    arrays, rxs, stop = start_receivers(mapping)
    run_replay(["--session", sess, "--ports", ",".join(f"{k}={p}" for k, p in mapping.items()),
                "--pace", "timestamps", "--speed", "2"])
    stop_receivers(rxs, stop)
    for k, st in arrays.items():
        path = os.path.join(sess, f"{k}.pkt")
        raw, info = read_pkt(path)
        x9_ref = load_array(path)[0]
        assert st.head == len(raw), (st.head, len(raw))
        assert st.missing == info["missing"] > 0
        np.testing.assert_array_equal(st.latest(st.head), raw)
        np.testing.assert_array_equal(live.build_window(st.latest(WIN)), x9_ref[:, -WIN:])


# --------------------------------------------------------------------------------------------- scoring
def make_random_ckpt_and_tree():
    from skyear.features import WIDE
    from skyear.model import DroneNet
    torch.manual_seed(1)
    m = DroneNet(feat_kw=dict(WIDE), width=8).eval()
    ck = os.path.join(OUT, "random_tiny_NOT_FOR_DEPLOYMENT.pt")
    torch.save(dict(model=m.state_dict(), feat_kw=dict(WIDE), width=8), ck)
    tree = None
    try:
        from sklearn.ensemble import HistGradientBoostingClassifier

        from tree_head import BANDS_WIDE, names_for
        d = len(names_for(BANDS_WIDE))
        rng = np.random.default_rng(0)
        X = rng.normal(0, 3, (300, d))
        y = (X[:, 0] > 0).astype(int)
        clf = HistGradientBoostingClassifier(max_iter=10).fit(X, y)
        tree = os.path.join(OUT, "random_tree_NOT_FOR_DEPLOYMENT.pkl")
        pickle.dump(dict(clf=clf, feat_kw=dict(WIDE), bands=BANDS_WIDE), open(tree, "wb"))
    except ImportError as e:
        print("    (sklearn/tree_head unavailable, tree path not tested:", e, ")")
    return ck, tree


def make_fault_session(name="sess_faults", dur=9.0):
    """A8 normal; B2 loses 0.8 s of packets at 2.0 s (zero-filled -> not alive); C9 clips at 3-4 s;
    all three clip at 6.5-8 s (-> BLIND, history cleared)."""
    from skyear.pkt import REC
    d = os.path.join(OUT, name)
    os.makedirs(d, exist_ok=True)
    n = int(dur * 4000)
    for i, k in enumerate(("A8", "B2", "C9")):
        src = replay_udp.SynthSource(k, f0=170.0 + 2 * i, seed=20 + i, start_counter=1000 + i)
        p = src.chunk(n)[0]
        audio = p[:, 16:].copy().view("<i2").reshape(n, 4, N_MIC)
        clip_iv = [(6.5, 8.0)] + ([(3.0, 4.0)] if k == "C9" else [])
        for a_, b_ in clip_iv:
            sl = slice(int(a_ * 4000), int(b_ * 4000))
            audio[sl] = np.clip(audio[sl].astype(np.int32) * 200, -32768, 32767).astype(np.int16)
        p = replay_udp.make_packets(1000 + i + np.arange(n), audio)
        keep = np.ones(n, bool)
        if k == "B2":
            keep[int(2.0 * 4000):int(2.8 * 4000)] = False
        r = np.empty(int(keep.sum()), REC)
        r["t"], r["p"] = 1e9 + np.arange(n)[keep] / 4000, p[keep]
        r.tofile(os.path.join(d, f"{k}.pkt"))
    return d


def test_detector_matches_infer_py():
    sess = os.path.join(OUT, "sess_parity")
    if not os.path.exists(os.path.join(sess, "A8.pkt")):
        sess = make_session("sess_parity", 4.0, loss=0.02)
    ck, tree = make_random_ckpt_and_tree()
    for sess in (sess, make_fault_session()):
        _parity(sess, ck, tree)


def _parity(sess, ck, tree):
    cmd = [PY, os.path.join(CODE, "infer.py"), "--model", ck, "--session", sess, "--thr", "0.0", "--m", "2",
           "--n", "3", "--f0_consensus", "1"] + (["--tree", tree] if tree else [])
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=300, env=ENV)
    assert r.returncode == 0, r.stderr
    ref = [json.loads(line) for line in r.stdout.strip().splitlines()]
    a = live.build_parser().parse_args(["--model", ck] + (["--tree", tree] if tree else []))
    models, tr = live.load_models(a, "cpu")
    det = live.Detector(models, tr, 0.0, "cpu", ["A8", "B2", "C9"], m=2, n=3, f0_consensus=1)
    raws = {k: read_pkt(os.path.join(sess, f"{k}.pkt"))[0] for k in ("A8", "B2", "C9")}
    T = min(len(v) for v in raws.values())
    starts = list(range(0, T - WIN + 1, 8000))
    assert len(starts) == len(ref) >= 3
    states = []
    for s, o in zip(starts, ref):
        msg = det.step((s + WIN) / 16000, {k: v[s:s + WIN] for k, v in raws.items()}, {}, {})
        assert msg["t_s"] == o["t_s"] and msg["t_avail_s"] == o["t_avail_s"]
        assert (msg["prob"] is None) == (o["prob"] is None)
        if o["prob"] is not None:
            assert abs(msg["prob"] - o["prob"]) < 2e-3, (msg["prob"], o["prob"])
        states.append(o["state"])
        for k in o["per_array"]:
            assert abs(msg["per_array"][k] - o["per_array"][k]) < 5e-3, (k, msg["per_array"], o["per_array"])
        for key in ("alarm", "alarm_onset", "drone_count", "state", "f0_agree", "f0_per_array"):
            assert msg[key] == o[key], (key, msg[key], o[key])
        assert abs(msg["wind_index_db"] - o["wind_index_db"]) <= 0.11
        assert [d["f0_hz"] for d in msg["drones"]] == [d["f0_hz"] for d in o["drones"]]
    print(f"    {os.path.basename(sess)}: {len(ref)} windows identical to infer.py (tree={'yes' if tree else 'no'}),"
          f" states {''.join(x[0] for x in states)}, alarms {''.join('1' if o['alarm'] else '0' for o in ref)}")
    if "faults" in sess:
        assert {"OK", "DEGRADED", "BLIND"} <= set(states), states


def test_shared_feature_path_equals_forward():
    from skyear.features import WIDE
    from skyear.model import DroneNet
    ms = []
    for seed in range(3):
        torch.manual_seed(seed)
        ms.append(DroneNet(feat_kw=dict(WIDE), width=8).eval())
    X = torch.randn(2, 9, WIN) * 200
    with torch.no_grad():
        fx, hx = ms[0].fe(X)
        for m in ms:
            torch.testing.assert_close(live.cnn_from_feats(m, fx, hx), m(X), rtol=1e-4, atol=1e-4)
    assert live.Detector(ms, None, 0.0, "cpu", ["A8"]).shared_fe


# --------------------------------------------------------------------------------------------- live.py
def _wait_for(path, text, timeout=60):
    t = time.time()
    while time.time() - t < timeout:
        if os.path.exists(path) and text in open(path).read():
            return
        time.sleep(0.1)
    raise AssertionError(f"'{text}' not in {path}: {open(path).read() if os.path.exists(path) else ''}")


def _check_lines(lines, names):
    msgs = [json.loads(x) for x in lines]  # every line is valid JSON
    for m in msgs:
        assert KEYS <= set(m), KEYS - set(m)
        assert m["state"] in ("OK", "DEGRADED", "BLIND")
        assert set(m["per_array"]) == set(names) and set(m["packet_loss_pct"]) == set(names)
        assert m["prob"] is None or 0 <= m["prob"] <= 1
    return msgs


def test_live_cli_end_to_end_with_loss():
    ports = free_ports(3)
    pm = ",".join(f"{k}={p}" for k, p in zip(("A8", "B2", "C9"), ports))
    log_path, err_path = os.path.join(OUT, "live_e2e.jsonl"), os.path.join(OUT, "live_e2e.err")
    for p in (log_path, err_path):
        if os.path.exists(p):
            os.remove(p)
    err = open(err_path, "w")
    lv = subprocess.Popen([PY, os.path.join(CODE, "live.py"), "--random_model", "--ports", pm, "--device", "cpu",
                           "--thr", "0.0", "--duration", "9", "--log", log_path, "--status_s", "3"],
                          stdout=subprocess.PIPE, stderr=err, text=True, env=ENV)
    _wait_for(err_path, "listening")
    rep = run_replay(["--synthetic", "--ports", pm, "--duration", "8", "--loss", "0.02", "--seed", "5"])
    out, _ = lv.communicate(timeout=60)
    err.close()
    assert lv.returncode == 0, open(err_path).read()
    lines = out.strip().splitlines()
    msgs = _check_lines(lines, ["A8", "B2", "C9"])
    assert open(log_path).read().strip().splitlines() == lines  # --log has the same JSON lines
    full = [m for m in msgs if m["arrays_alive"] == ["A8", "B2", "C9"]]
    assert len(full) >= 8, [m["state"] for m in msgs]
    assert msgs[0]["state"] == "BLIND"  # before any packets
    for m in full:
        assert all(0.5 <= v <= 5.0 for v in m["packet_loss_pct"].values()), m["packet_loss_pct"]
        assert all(v is not None for v in m["per_array"].values())
        assert m["proc_ms"] < 500 and m["latency_ms"] < 600
    assert any(m["state"] == "OK" for m in full)
    summ = json.loads(open(err_path).read().split("[live] summary ", 1)[1].splitlines()[0])
    for k in ("A8", "B2", "C9"):
        s = summ["arrays"][k]
        assert s["bad_sync"] == 0 and s["resyncs"] == 0
        assert s["rx"] <= rep[k]["sent"] and s["last_seq"] == rep[k]["last_counter"]
        assert 1.0 < s["loss_pct_total"] < 3.5, s
    pm_ = [m["proc_ms"] for m in full]
    print(f"    {len(msgs)} updates, {len(full)} with 3 arrays, proc_ms median {np.median(pm_):.0f} max "
          f"{max(pm_):.0f}, latency_ms max {max(m['latency_ms'] for m in full):.0f}, loss "
          f"{[round(summ['arrays'][k]['loss_pct_total'], 2) for k in ('A8', 'B2', 'C9')]} %, "
          f"overruns {summ['overruns']}")


def test_live_cli_two_arrays_shared_port_blind_and_sigint():
    (port,) = free_ports(1)
    err_path = os.path.join(OUT, "live_2arr.err")
    out_path = os.path.join(OUT, "live_2arr.jsonl")
    err, out = open(err_path, "w"), open(out_path, "w")
    lv = subprocess.Popen([PY, os.path.join(CODE, "live.py"), "--random_model", "--port", str(port), "--ips",
                           "A8=127.0.0.8,B2=127.0.0.2,C9=127.0.0.9", "--device", "cpu", "--status_s", "0"],
                          stdout=out, stderr=err, text=True, env=ENV)
    _wait_for(err_path, "listening")
    run_replay(["--synthetic", "--port", str(port), "--loopback_src", "--arrays", "A8,B2", "--duration", "4"])
    time.sleep(2.0)  # > stale_s after the senders stop -> BLIND
    lv.send_signal(signal.SIGINT)
    lv.wait(timeout=20)
    err.close()
    out.close()
    assert lv.returncode == 0, open(err_path).read()
    e = open(err_path).read()
    assert "interrupted, shutting down" in e and "[live] summary" in e
    msgs = _check_lines(open(out_path).read().strip().splitlines(), ["A8", "B2", "C9"])
    two = [m for m in msgs if m["arrays_alive"] == ["A8", "B2"]]
    assert len(two) >= 3, [m["arrays_alive"] for m in msgs]
    for m in two:
        assert m["state"] == "DEGRADED" and "not_all_arrays_alive" in m["reasons"]
        assert m["per_array"]["C9"] is None and m["per_array_state"]["C9"] == "BLIND"
        # no simulated loss; on a host with the default small net.core.rmem_max a few kernel drops can happen
        assert m["prob"] is not None and all(m["packet_loss_pct"][k] <= 2.0 for k in ("A8", "B2")), m
    assert msgs[-1]["state"] == "BLIND" and msgs[-1]["arrays_alive"] == [] and msgs[-1]["prob"] is None
    summ = json.loads(e.split("[live] summary ", 1)[1].splitlines()[0])
    print(f"    kernel/receiver drops (no simulated loss): "
          f"{ {k: summ['arrays'][k]['missing'] for k in ('A8', 'B2')} } packets")
    print(f"    {len(two)} updates with A8+B2 only -> DEGRADED; after senders stopped -> BLIND; Ctrl-C clean")


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT)
    ap.add_argument("-k", default="", help="run only tests whose name contains this")
    OUT = ap.parse_args().out
    os.makedirs(OUT, exist_ok=True)
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)]
    k = ap.parse_args().k
    fails = 0
    for n, f in tests:
        if k and k not in n:
            continue
        t = time.time()
        try:
            f()
            print(f"ok   {n}  ({time.time() - t:.1f} s)", flush=True)
        except Exception:  # noqa: BLE001
            fails += 1
            print(f"FAIL {n}", flush=True)
            traceback.print_exc()
    print("ALL PASSED" if not fails else f"{fails} FAILED")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
