from spatial import *
import time,collections
eng=make_engine(BOARDS)
for folder in sorted(Path('../../../data/20261207_line/drone').glob('0001*'))+sorted(Path('../../../data_new/tree_1217/train/20261217_field/drone').glob('*')):
 audio={k:np.memmap(folder/(k+'.pkt'),dtype=[('t','<f8'),('h','u1',16),('a','<i2',(4,128))],mode='r')['a'] for k in BOARDS}
 eng.reset()
 scores=[];ms=[]
 for i in range(0,min(min(map(len,audio.values()))-999,28000),2000):
    t=time.monotonic()
    q=eng.process_frame(np.vstack([v[i:i+1000].reshape(-1,128).T for v in audio.values()]))
    ms.append((time.monotonic()-t)*1000)
    a=q.diagnostics
    scores.append([int(q.fundamental_bpf_hz),int(q.azimuth_deg),int(q.elevation_deg),int(q.spatial_valid),round(q.math_prob,2),round(a['spatial_coherence'],2),round(a.get('contrast',0),2),a.get('supporting_plates',0),a.get('spatial_lines',0)])
 print(folder.name,len(scores),sum(x[3] for x in scores),np.percentile(ms,[50,95,100]).round(1),collections.Counter(s[1] for s in scores if s[3]).most_common(6))
 print(*scores[:8])
