"""Portable, additive decision trees for the field preset. No training dependency."""
import json
import math
from pathlib import Path
import numpy as np

class FieldModel:
    def __init__(self, root):
        cfg=json.loads((Path(root)/'field.json').read_text(encoding='utf-8'))
        if cfg['version'] not in (1,2) or not cfg['trees']:
            raise ValueError('Invalid field model')
        self.weight=float(cfg['tree_weight']) if cfg['version']==2 else 1.
        self.floor=float(cfg['tree_floor']) if cfg['version']==2 else -math.inf
        if not 0.<self.weight<=1. or (cfg['version']==2 and not math.isfinite(self.floor)):
            raise ValueError('Invalid field calibration')
        self.trees=cfg['trees']
        self.bias=cfg['bias']
        self.threshold=cfg['threshold']
        if not math.isfinite(self.threshold):
            raise ValueError('Invalid field threshold')

    def score(self, x):
        # sklearn tree comparisons use float32 features with float64 splits.
        sample=np.asarray(x,dtype=np.float32).tolist()
        if len(sample)!=17 or not all(map(math.isfinite,sample)):
            raise ValueError('Invalid field evidence')
        score=self.bias
        for nodes in self.trees:
            i=0
            for _ in range(4):
                feature,threshold,left,right,delta=nodes[i]
                if left==-1:
                    score+=delta
                    break
                i=left if sample[feature]<=threshold else right
            else:raise ValueError('Unexpected tree depth')
        return score
