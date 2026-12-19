from dsp import *
import time
d=OriginalDSP()
for folder in sorted(Path('../../../data_new/tree_1217/test/20261217_field').glob('*/*')):
 audio={k:np.memmap(folder/(k+'.pkt'),dtype=[('t','<f8'),('h','u1',16),('a','<i2',(4,128))],mode='r')['a'] for k in d.pipe.names}
 scores=[];ms=[]
 for i in range(0,min(map(len,audio.values()))-2999,2000):
    t=time.monotonic()
    q=d.process({k:v[i:i+3000].reshape(-1,128) for k,v in audio.items()},i/4000+.75)
    ms.append((time.monotonic()-t)*1000)
    scores.append(q['dsp_score'] or 0)
    if not i: print(folder.name,q,ms[0])
 print(folder.name,len(scores),sum(x>=.5 for x in scores),max(scores),np.percentile(ms,[50,95,100]))
