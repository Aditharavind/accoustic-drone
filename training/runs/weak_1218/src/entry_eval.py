from experiment import *
def metrics(data):
    groups={}
    for name,rows in data.items():
        n=len(rows)
        payload={'n':n,'control':sum(x['control'] for x in rows)}
        for i,key in enumerate(['weak','equal']):
            t=[x['delay'][i] for x in rows if x['delay'][i] is not None]
            payload[key]=dict(additional=len(t),median_delay_s=float(np.median(t)) if t else None,
                on_at_end=sum(x['end'][i] for x in rows if x['delay'][i] is not None))
        groups[name]=payload
    return groups
if __name__=='__main__':
    config=read(D/'config.json')
    assert config['selected']['preserve']
    eng=Engines()
    profiles=['old','guarded','short','selected']
    out={n:[] for n in profiles}
    paths=sorted((D/'cache').glob('entry_*.npz'))
    assert len(paths)==144
    for i in range(0,144,6):
        rows=[read_data(p) for p in paths[i:i+6]]
        meta=[json.loads(str(z.pop('meta')))[0] for z in rows]
        v=eng.predict({k:np.concatenate([a[k] for a in rows]) for k in rows[0]})
        for j,m in enumerate(meta):
            for name in profiles:
                cfg=config[name]
                f=old_rows if name=='old' else replay_scores
                scenes3=[f(subset(v,j,k),cfg) for k in range(3)]
                for r in scenes3:
                    assert [q['alarm'] for q in r[:3]]==[q['alarm'] for q in scenes3[0][:3]]
                control=any(x['alarm'] for x in scenes3[0])
                delays=[]
                for r in scenes3[1:]:
                    onset=next((x['t_s']-3. for x in r if 3.<x['t_s']<=8. and x['alarm_onset']),None)
                    delays.append(None if control else onset)
                out[name].append(dict(event=m['event'],seed=m['seed'],kind=m['kind'],control=control,delay=delays,end=[r[-1]['alarm'] for r in scenes3[1:]]))
    assert len(set(z['seed'] for z in out['old']))==144
    res=dict(all=metrics(out))
    for kind in sorted(set(x['kind'] for x in out['old'])):
        res[kind]=metrics({n:[z for z in a if z['kind']==kind] for n,a in out.items()})
    (D/'entry_results.json').write_text(json.dumps(res,indent=1))
    (D/'entry_detail.json').write_text(json.dumps(out))
    print(res['all'])
