from pathlib import Path
import sys, json, collections, time
import numpy as np
sys.path.insert(0,str(Path('windows/SkyEar360').resolve()))
import presence_client as c
name=sys.argv[1]
folders=list(Path('../../../data_new/tree_1217/test/20261217_field').glob('*/'+name+'*'))+list(Path('../../../export_hf/samples').glob(name+'*'))+list(Path('../../../data/20261207_line/drone').glob(name+'*'))
folder=folders[0]
s=c.Session(c.SERVER,dict.fromkeys(c.BOARDS),folder)
rows=[]
with open('metrics/'+name+'.jsonl','w') as out:
    for r in s.rows():
        rows.append(r)
        print(json.dumps(r),file=out,flush=True)
        if len(sys.argv)>2 and len(rows)>=int(sys.argv[2]): break
s.close()
ok=[r for r in rows if r['drone_present'] is not None]
active=[r for r in ok if r['drone_present']]
angles=[r for r in ok if r['spatial_valid']]
print(name, len(rows),len(ok),len(active),active[0]['t_s'] if active else '-', len(angles),sum(r['acoustic_agreement'] for r in ok),collections.Counter(r['dsp_status'] for r in ok),collections.Counter(r['direction_status'] for r in ok),np.percentile([r['proc_ms'] for r in ok],[50,95,100]).astype(int), flush=True)
print(s.stderr)
