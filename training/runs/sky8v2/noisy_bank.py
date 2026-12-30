"""Strictly split real-world noise banks: LibriSpeech (speaker-disjoint) + UrbanSound8K (fold-disjoint)."""
import json
from pathlib import Path
import numpy as np
import soundfile as sf

FS = 16000


def _unit(x):
    x = np.asarray(x, dtype=np.float32)
    rms = float(np.sqrt(np.mean(x * x)))
    return x / max(1e-6, rms)


def _lengthen(a, n):
    a = _unit(a).copy()
    r = min(1600, max(1, len(a) // 4))
    ramp = np.linspace(0.0, 1.0, r, dtype=np.float32)
    a[:r] *= ramp
    a[-r:] *= ramp[::-1]
    out = np.zeros(n + len(a), dtype=np.float32)
    step = max(1, len(a) - r)
    for pos in range(0, n, step):
        out[pos:pos + len(a)] += a
    return out[:n]


class NoisyWorldBank:
    """Caches speaker-disjoint real speech (LibriSpeech) and fold-disjoint real urban audio (UrbanSound8K)."""
    def __init__(self, speech_root='data_speech/LibriSpeech', urban_root='data_urban'):
        self.speech = {'train': [], 'val': [], 'test': []}
        self.urban = {'train': [], 'val': [], 'test': []}
        self.speech_speakers = {'train': set(), 'val': set(), 'test': set()}
        self._load_speech(Path(speech_root))
        self._load_urban(Path(urban_root))

    def _load_speech(self, root):
        dev = root / 'dev-clean'
        tst = root / 'test-clean'
        if not dev.is_dir():
            return
        dev_spks = sorted(p.name for p in dev.iterdir() if p.is_dir())
        tst_spks = sorted(p.name for p in tst.iterdir() if p.is_dir()) if tst.is_dir() else []
        if len(tst_spks) >= 20:
            # 32 dev-clean train, remaining dev-clean val, all test-clean test!
            tr_spks = dev_spks[:32]
            va_spks = dev_spks[32:]
            te_spks = tst_spks
            split_dirs = [('train', dev, tr_spks), ('val', dev, va_spks), ('test', tst, te_spks)]
        else:
            # Strict speaker-disjoint split of dev-clean (24 train / 6 val / 10 test)
            n = len(dev_spks)
            n_tr = int(n * 0.60)
            n_va = int(n * 0.15)
            split_dirs = [
                ('train', dev, dev_spks[:n_tr]),
                ('val', dev, dev_spks[n_tr:n_tr + n_va]),
                ('test', dev, dev_spks[n_tr + n_va:]),
            ]
        for split, base, spks in split_dirs:
            self.speech_speakers[split] = set(spks)
            files = []
            for spk in spks:
                files.extend(sorted((base / spk).rglob('*.flac')))
            self.speech[split] = [str(f) for f in files]
        assert not (self.speech_speakers['train'] & self.speech_speakers['val'])
        assert not (self.speech_speakers['train'] & self.speech_speakers['test'])
        assert not (self.speech_speakers['val'] & self.speech_speakers['test'])

    def _load_urban(self, root):
        if not root.is_dir():
            return
        fold_map = {
            'train': (1, 2, 3, 4, 5, 6),
            'val': (7, 8),
            'test': (9, 10),
        }
        for split, folds in fold_map.items():
            clips = []
            for fl in folds:
                p = root / f'fold_{fl:02d}.npz'
                if not p.is_file():
                    continue
                with np.load(p, allow_pickle=False) as d:
                    flat = d['audio']
                    offs = d['offsets']
                    classes = json.loads(str(d['classes']))
                    for i, cl in enumerate(classes):
                        seg = flat[offs[i]:offs[i + 1]]
                        if len(seg) >= FS:
                            clips.append((cl, seg.copy()))
            self.urban[split] = clips

    def _read_speech_clip(self, split, n, rng):
        files = self.speech[split]
        assert files, f'No speech files loaded for split {split}'
        out = np.zeros(n, dtype=np.float32)
        pos = 0
        # Fill full duration n with 1-3 utterances + natural brief breath pauses
        while pos < n:
            path = files[int(rng.integers(len(files)))]
            x, sr = sf.read(path, dtype='float32')
            if x.ndim > 1:
                x = x.mean(axis=1)
            if len(x) < 4000:
                continue
            x = _unit(x)
            # Random offset into utterance
            if len(x) > n - pos:
                st = int(rng.integers(0, len(x) - (n - pos) + 1))
                seg = x[st:st + (n - pos)]
                out[pos:pos + len(seg)] = seg
                pos = n
            else:
                out[pos:pos + len(x)] = x
                pos += len(x) + int(rng.integers(800, 4800))  # 50-300 ms natural pause
        return _unit(out)

    def sample_speech(self, split, n, rng, n_speakers=None):
        """Real human speech: single close talker (1) or overlapping multi-speaker crowd chatter (2..5)."""
        if n_speakers is None:
            n_speakers = int(rng.choice([1, 2, 3, 4, 5], p=[0.38, 0.25, 0.17, 0.12, 0.08]))
        mix = np.zeros(n, dtype=np.float32)
        for j in range(n_speakers):
            w = self._read_speech_clip(split, n, rng)
            # Slight per-speaker distance/level variation
            gain = float(rng.uniform(0.45, 1.0)) if j > 0 else 1.0
            mix += gain * w
        return _unit(mix), n_speakers

    def sample_urban(self, split, n, rng):
        """Real UrbanSound8K clip from strictly disjoint fold (engine, car_horn, children, music, siren, drill...)."""
        clips = self.urban[split]
        if not clips:
            return None, 'none'
        cl, seg = clips[int(rng.integers(len(clips)))]
        y = seg.astype(np.float32)
        if len(y) >= n:
            st = int(rng.integers(0, len(y) - n + 1))
            return _unit(y[st:st + n]), cl
        return _unit(_lengthen(y, n)), cl
