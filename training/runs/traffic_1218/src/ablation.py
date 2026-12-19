from evaluate_road import *
import evaluate_road as ev
original=ev.merge
t=ref['threshold']
for mode,lim in [('cap',10),('guard',3),('guard2',2),('guard1',1.5)]:
 def adjust(base,*args):
    road=original(base,*args)
    return np.minimum(base,np.maximum(road,base-lim))
 ev.merge=adjust
 out=dict(field_today=replay(),traffic=held())
 out['traffic_summary']={k:counts([r for r in out['traffic'] if r['site']==site]) for k,site in [('other',False),('today',True)]}
 ep.evaluate=evaluate
 out['field']=ep.field()
 out['stress']=ep.scenes('stress')
 out['stress_summary']={}
 for k in (10,0,-10,'esc50'):
    group=[r for r in out['stress'] if ('esc50' if r['id']>=1000 else r['db'])==k]
    out['stress_summary'][str(k)]={m:sum(r[m]['alert'] for r in group) for m in ('reference','road')}
 (D/(mode+'.json')).write_text(json.dumps(out,allow_nan=False))
