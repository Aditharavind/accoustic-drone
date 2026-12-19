from pathlib import Path
import datetime as dt,json,collections,numpy as np,hashlib,sys
def read_logs(folder,out):
    summary={}
    for path in sorted(Path(folder).glob('live_*20261218*.jsonl')):
        rows=[];bad=0
        for line in path.read_bytes().splitlines():
            try:rows.append(json.loads(line))
            except ValueError:bad+=1
        if not rows:
            summary[path.name]={'n':0,'invalid':bad}
            continue
        def wall(t):return dt.datetime.fromtimestamp(t).strftime('%H:%M:%S')
        def intervals(flag):
            a=np.array([flag(r) for r in rows],int)
            return [(wall(rows[i]['time']),wall(rows[j-1]['time']),int(j-i)) for i,j in zip(np.where(np.diff(np.r_[0,a])==1)[0],np.where(np.diff(np.r_[a,0])==-1)[0]+1) if j-i>=8]
        valid=[r for r in rows if r['state']!='BLIND']
        p=np.array([r['prob'] for r in valid if r['prob'] is not None])
        cnt=collections.Counter(r['state'] for r in rows)
        reasons=collections.Counter(k for r in rows for k in r['reasons'])
        ids=[a for a in ('A8','B2','C9') if any(a in r['arrays_alive'] for r in rows)]
        summary[path.name]=dict(n=len(rows),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),invalid=bad,start=wall(rows[0]['time']),end=wall(rows[-1]['time']),states=cnt,alive=ids,reason=reasons,
          blind=intervals(lambda r:r['state']=='BLIND'),threshold=sorted(set(r['thr_logit'] for r in rows)),logged_alarm=sum(r['alarm'] for r in rows),p=np.percentile(p,[10,50,95]).round(3).tolist() if len(p) else [],slow=sum(r['proc_ms']>500 for r in rows), max_proc=max(r['proc_ms'] for r in rows))
    Path(out).write_text(json.dumps(summary,indent=1))
    for k,r in sorted(summary.items(),key=lambda kv:kv[1].get('start','')):
        if r['n']:print(r['start'],r['end'],r['states'],r['p'],r['slow'],r['blind'][:3])
if __name__=='__main__':read_logs(*sys.argv[1:])
