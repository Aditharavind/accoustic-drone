"""Read-only NumPy representation of a binary ExtraTrees ensemble for inference."""
import numpy as np


class BinaryForest:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as src:
            self.roots = src['roots']
            self.n_features_in_ = int(src['n_features'])
            self.depth = int(src['depth'])
            self.feature = src['feature']
            self.threshold = src['threshold']
            self.left, self.right = src['left'], src['right']
            self.value = src['probability']

    def predict_proba(self, x):
        if not np.isfinite(x).all() or x.shape[1] != self.n_features_in_:
            raise ValueError('Expected finite features matching this forest')
        x = x.astype(np.float32, copy=False)
        rows = np.arange(len(x))[:, None]
        nodes = np.broadcast_to(self.roots, (len(x), len(self.roots)))
        for _ in range(self.depth):
            go_left = x[rows, self.feature[nodes]] <= self.threshold[nodes]
            nodes = np.where(go_left, self.left[nodes], self.right[nodes])
        positive = self.value[nodes].mean(axis=1)
        return np.stack([1-positive, positive], axis=1)
