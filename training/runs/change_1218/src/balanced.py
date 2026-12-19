"""Score fusion that limits how far spatial evidence can move the earlier neural pair."""
from fusion import Detector as Conservative,logits,read,D
import numpy as np
def mix_scores(h,model,valid,weight):
    prior=1.4*h[:,0]
    spatial=logits(h,model,'spatial')
    # Saturate extreme extrapolations of the scene classifier on novel sources.
    bounded=1.6*np.tanh(spatial/3.)
    return np.where(valid.reshape(-1,3).all(1),prior+weight*bounded,prior)
class Detector(Conservative):
    def __init__(self,sensitive=False):
        super().__init__()
        self.config=read(D/'balanced.json')
        if sensitive:
            self.config['threshold']=self.config['synthetic_cut']
            self.config['offset']=self.config['threshold']-read(D/'sweep.json')[1]['synthetic_cut']
        if self.config['sha256']!=read(D/'config.json')['sha256']:raise ValueError('Calibration mismatch')
    def predict(self,v):
        h,r=self.encoder.encode(v)
        y=mix_scores(h,self.model,v['valid'],self.config['weight'])
        y+=np.where(v['valid'].all(-1),0.,self.config['offset'])
        return y,r,v['valid'],v['gaps'],v['penalty']
