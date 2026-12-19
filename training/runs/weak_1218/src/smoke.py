from experiment import *
from spectrum_net import SpectrumNet
e=Engines.__new__(Engines)
e.old=Earlier(True)
e.nets=[SpectrumNet('spectral').eval(),SpectrumNet('harmonic').eval()]
a=unpack(D/'cache'/'tune_0000.npz')
v=e.predict(a)
print('probe shape',v['pred'].shape)
cfg=dict(weights=[.4,.3,.3],mean=[0,0,0],scale=[1.,1.,1.],long=True,threshold=1.,long_threshold=.75,penalty_weight=.5,old_threshold=e.old.config['threshold'],alpha=1.)
f=alerts(v,cfg)
for i in range(4):
    for j in range(2):
        rows=replay_scores(subset(v,i,j),cfg)
        assert bool(f[i,j])==any(a['alarm'] for a in rows)
print('probe parity OK')
