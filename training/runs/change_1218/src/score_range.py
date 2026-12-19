from evaluate import *
test=Bench()
test.scenes('far')
events=read(ROOT/'far_detail.json')
out={}
for key,rows in [('all',events),('ambient',events[:48]),('traffic',events[48:])]:
    result=assess('far',rows)
    out[key]=dict(median_db=np.median([v['received'] for v in rows],axis=0).round(2).tolist(),
                  profiles={k:dict(n=v['n'],controls=v['controls'],ref20=v['weak'],ref30=v['equal']) for k,v in result.items()})
print(out)
(ROOT/'far_results.json').write_text(json.dumps(out,indent=2))
