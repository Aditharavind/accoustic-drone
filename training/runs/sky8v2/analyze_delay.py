"""Compare bounded Traffic suppression using calibration selection and frozen scores."""
import json
from pathlib import Path
import numpy as np
from refine import signals
from train_hybrid import D, rows, measure


def decisions(z, cfg, hold=None, floor=None):
    base, extra, ok, evidence = signals(z, cfg)
    gate = base & (~ok | (evidence > cfg['support_floor']))
    if hold is not None:
        count = np.zeros(z.shape[0], int)
        # A bypass requires uninterrupted, healthy reference decisions without a veto.
        # An optional floor prevents weak persistent nuisance scores from qualifying.
        for i in range(z.shape[1]):
            good = ok[:, i] & base[:, i]
            if floor is not None:
                good &= evidence[:, i] > floor
            count = np.where(good, count + 1, 0)
            gate[:, i] |= good & ((count - 1) * .5 >= hold)
    return gate | extra, base, ok


def evaluate(records, cfg, hold=None, floor=None):
    hits=[];refhits=[];delays=[];missed=0;comparable=0
    for z,m in records:
        y,b,ok=decisions(z,cfg,hold,floor)
        eligible=z[...,0]>m['start']
        eligible[0]=True
        hits.append((y&eligible).any(1));refhits.append((b&eligible).any(1))
        # Use baseline-positive, matched background-negative pairs to compare delays.
        # Clip additional delay at 5s and assign 5s to a removed reference detection.
        for j in (1,2):
            base_times=z[j,b[j]&eligible[j],0]
            if not len(base_times) or (b[0]&eligible[0]).any():continue
            comparable+=1
            times=z[j,y[j]&eligible[j],0]
            if len(times):delays.append(float(np.clip(times[0]-base_times[0],0,5)))
            else:missed+=1;delays.append(5.)
    h=np.stack(hits);b=np.stack(refhits)
    return dict(metrics=measure(h),baseline=measure(b),
                lost=((b[:,1:]&~b[:,:1])&~(h[:,1:]&~h[:,:1])).sum(0).tolist(),
                comparable=comparable,missed_reference_pairs=missed,
                mean_capped_added_delay_s=float(np.mean(delays)) if delays else None,
                maximum_capped_added_delay_s=float(max(delays)) if delays else None)


def main():
    cfg=json.loads((D/'final.json').read_text())
    val=rows('val')
    original=evaluate(val,cfg)
    options=[]
    for hold in (.5,1.,1.5,2.):
        for floor in (None,-3.,-2.,-1.):
            result=evaluate(val,cfg,hold,floor)
            options.append(dict(hold_s=hold,bypass_floor=floor,validation=result))
    # Select without consulting test scenes or recorded flights.
    eligible=[x for x in options if x['validation']['metrics']['control']<=original['metrics']['control']
              and all(a<=b for a,b in zip(x['validation']['lost'],original['lost']))]
    improving=[x for x in eligible if x['validation']['mean_capped_added_delay_s']<original['mean_capped_added_delay_s']]
    chosen=min(improving,key=lambda x:(x['validation']['mean_capped_added_delay_s'],x['hold_s'],x['bypass_floor'] or -100)) if improving else None
    report=dict(selection='Calibration only, no increase in false-control scenes or lost reference pairs',
                original_validation=original,candidates=options,chosen=chosen)
    test=rows('test')
    report['original_test']=evaluate(test,cfg)
    # A fixed one-second bypass illustrates the latency/traffic tradeoff even
    # when calibration finds no candidate meeting the no-extra-false-alert rule.
    illustrative = chosen or dict(hold_s=1., bypass_floor=None)
    report['illustrative_rule'] = illustrative
    if illustrative:
        h,f=illustrative['hold_s'],illustrative['bypass_floor']
        report['candidate_test']=evaluate(test,cfg,h,f)
        field={}
        if (D/'recorded_scores.npz').exists():
            with np.load(D/'recorded_scores.npz') as data:
                for key,z in data.items():
                    old,base,_=decisions(z[None],cfg)
                    new,_,_=decisions(z[None],cfg,h,f)
                    first=lambda a:float(z[np.flatnonzero(a[0])[0],0]) if a.any() else None
                    field[key]=dict(reference_first_s=first(base),traffic_first_s=first(old),candidate_first_s=first(new),
                                    old_updates=int(old.sum()),candidate_updates=int(new.sum()))
        report['field']=field
    target=D/'delay_analysis.json'
    target.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='candidates'},indent=2))

if __name__=='__main__':main()
