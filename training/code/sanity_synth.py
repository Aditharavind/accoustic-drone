"""Per-class check: does the physics comb search recover the synthetic BPF (or a harmonic of it)?"""
import sys, torch, numpy as np
sys.path.insert(0, "."); from skyear import synth
from skyear.features import FeatureExtractor, WIDE
from collections import defaultdict
torch.manual_seed(0)
fe = FeatureExtractor(**WIDE).eval()
res = defaultdict(list)
for c in synth.NAMES:
    m, md = synth.synth_mono(40, 16000 * 2, seed=hash(c) % 1000, classes=[c])
    for dist in (10, 150, 500):
        x = synth.render_array(m, max_dist_m=dist * 1.0001)  # log-uniform 5..dist; fine for sanity
        x = x + 10 ** (-10 / 20) * torch.randn_like(x)        # 10 dB per-mic SNR
        with torch.no_grad():
            _, harm = fe(x)
        h = harm[:, 0] if harm.dim() == 4 else harm
        f0 = fe.f0_grid[h.mean(-1).argmax(-1)].numpy()
        bpf = np.array(md["bpf"])
        r = f0 / bpf
        ok = np.isclose(r, 1, atol=0.07)
        okh = ok | np.isclose(r, 2, atol=0.12) | np.isclose(r, 0.5, atol=0.05)
        score = h.mean(-1).max(-1).values.numpy()
        res[c].append((dist, ok.mean(), okh.mean(), np.median(score)))
for c, v in res.items():
    print(f"{c:16s} " + "  ".join(f"<{d}m f0ok {a:.2f} (w/oct {b:.2f}) ev {s:.1f}dB" for d, a, b, s in v))
