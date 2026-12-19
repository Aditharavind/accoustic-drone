"""Build tables from the archived decisions. Authored conclusions are stored separately."""
from pathlib import Path
import json
D=Path('runs/reject_1218')
def read(name):return json.loads((D/(name+'.json')).read_text())
def both(name):
    f=read(name);s=read('seq_'+name)
    assert f['prior']==s['prior']
    return {**f,**s}
def scores(name,key='all'):
    f=read(name+'_results')[key];s=read('seq_'+name+'_results')[key]
    assert f['prior']==s['prior']
    return {**f,**s}
def table(h,body):
    rows=['| '+' | '.join(map(str,row))+' |' for row in [h,['---']*len(h),*body]]
    return '\n'.join(rows)
def joined(values):
    return ' / '.join(map(str,values))
def prepare():
    txt=['# SkyEar traffic rejection experiments | 18 December 2026', (D/'conclusions.md').read_text().strip()]
    txt.append('''## What counts as a detection

Each control has the same background as the corresponding positive case. A false alarm is any alert during a control clip. A credited detection requires the matched control to stay silent and a new alert to begin during the five seconds of drone audio. The incoming drone begins 3 to 4.5 seconds into the ten-second road scenes. An existing alarm at entry does not count. A gross hit means any active alert while the drone audio plays. Lowering a control alarm can increase the credited count even when no new positive alert occurred.

The negative ten decibel condition mixes drone audio at one tenth the background power. The zero decibel condition uses equal received power. The road sets use one or two drones. The same 24 public events and four site backgrounds recur. The new mixtures use separate seeds and random portions of those recordings. These trials share sources, so each row describes a scenario test and cannot estimate the real-world false alarm rate per hour.''')
    for key,title in [('road','Original road arrivals'),('unseen','Fresh road arrivals'),('finalroad','Louder road traffic with new mixes'),('entry','Earlier arrivals'),('challenge','Mixed engines and recorded sounds')]:
        txt.append('## '+title)
        txt.append('Within a cell, the first count is at −10 dB and the second at 0 dB.'+(' The third count is at +10 dB.' if key=='challenge' else ''))
        txt.append(table(['Profile','Groups','False alarms','Credited','Gross hits','Previous credits lost','New credits','Median delay in seconds'],
          [[k,r['n'],r['control'][0],joined(r['credited']),joined(r['gross']),joined(r['lost_credit']),joined(r['new_credit']),joined(r['median_s'])] for k,r in scores(key).items()]))
        if key in ['road','unseen','finalroad']:
            rows=[]
            for part in ['car','bus','truck','motorcycle','equipment','recorded']:
                vals=scores(key,'kind_'+part)
                rows.append([part,vals['prior']['n']]+[v['control'][0] for v in vals.values()])
            txt.append('Each row below counts no-drone alerts by primary sound. Secondary sounds and wind may also be present.')
            txt.append(table(['Background','Groups',*scores(key)],rows))
            txt.append(table(['Sources','Profile','Groups','Credited at −10 dB','Credited at 0 dB'],[[count,k,v['n'],*v['credited']] for count in (1,2) for k,v in scores(key,'count_'+str(count)).items()]))
    txt.append('''## Single interference source

The 144 matched five-second groups include ambient audio, the added vehicle or equipment sound in isolation, a drone at 0 dB relative to the ambient audio, then a drone at −10 dB and 0 dB relative to the interference mix. Public recordings begin at a random position near the middle. The environmental benchmark adds each of the 400 ESC-50 fold 5 clips to site audio.''')
    txt.append(table(['Profile','Ambient alarms','Interference alarms','Drone alone','Mixed −10 dB','Mixed 0 dB','ESC alarms out of 400'],[[k,*r['control'],*r['credited'],scores('esc')[k]['control'][0]] for k,r in scores('pure').items()]))
    txt.append('''## Fixed 500 m simulation

Each simulation starts with a reference source at 10 m assumed to be 20 or 30 dB above the ambient bed. It applies geometric spreading and frequency-dependent absorption before adding the source. The result depends on that assumed source level. No calibrated 500 m flight recording is available for verifying range.''')
    txt.append(table(['Profile','Groups','Control alerts','Detected at +20 dB reference','Detected at +30 dB reference'],[[k,r['n'],r['control'][0],*r['credited']] for k,r in scores('far').items()]))
    txt.append('''## Actual recordings

The table counts overlapping two-second windows on a half-second stride. Several active windows can be one continuous alarm. The field archive has no verified time labels. Its activation counts cannot establish accuracy. Every comparison used the same server recordings and the same gaps. The 16:14 capture referenced by the earlier traffic report was outside this server replay set.''')
    profiles=list(scores('road'))
    for name in ['recordings','field_results']:
        f=read(name);s=read('seq_'+name)
        assert all(f[k]['prior']==s[k]['prior'] for k in f)
        txt.append(table(['Session','Updates','Blind',*profiles],[[k.split('__')[-1].replace('field_raw_',''),v['n'],v['blind'],*[{**v,**s[k]}[p] for p in profiles]] for k,v in f.items()]))
    ver=read('verifier')
    txt.append(f'''## Training and separation

Deeptech generated 2,640 matched training groups of five conditions and 360 validation groups. Of the training groups, 597 included recorded drone sources and 623 included more than one drone. The new harmonic convolutional network trained for 20 epochs on the GPU. Epoch 14 won on validation. The loss combines four-way classification, a penalty when the same source becomes less detectable at greater received power, and supervision from 3,819 real array windows. It is a ranking constraint. It does not enforce a full acoustic wave equation.

Simulations vary motor tuning, stationary and passing vehicles, machinery, partial onsets, wind, microphone response, atmospheric absorption and reflections. The generators sample −10 to 45 °C and 15 to 95 percent relative humidity for drone propagation. Most scenes normalize drone level after propagation. Only the fixed-range experiment retains geometric attenuation for a specified source level.

The second classifier uses the three latest overlapping spectra, harmonic patterns, cross-array agreement, changes and neural scores. It trained on 3,240 additional matched pairs and {ver['real_windows']} real sequences. Of the pairs, 1,601 included a recorded source and 869 included multiple drones. The reserved 360 pairs gave a validation ROC AUC of {ver['auc']:.3f}. Its 140 trees were exported as numeric arrays and checked against the trained model.

The generator audit checked 7,992 distinct group seeds and group feature hashes. Training used ESC folds 1–3. Calibration and validation used fold 4. The public drone recordings and fold 5 were reserved for comparisons. For the check_2 background the early 15 seconds were used for fitting, 16 to 21 seconds for development and the final portion from 22 seconds for replay. The same location occurs across portions. Public audio and archived test sessions have appeared in previous comparisons.

The first thresholds use 384 calibration groups. The sequence thresholds also use 288 dynamic calibration groups. The addition rule checks background recordings from calibration and the first part of the generator recording. All model scores and cuts remain fixed when scoring the final comparisons. See runs/reject_1218 for the saved decisions, thresholds, source, checksums and replay instructions.''')
    txt.append('## Receiver checks')
    rows=[]
    for name in ['loopback','sequence_loopback','guarded_loopback']:
        for r in read(name):
            rows.append(['balanced' if name=='loopback' else name.split('_')[0],r['source'],r['alert'],r['n'],r['peak_ms'],r['last']])
    txt.append(table(['Profile','Local UDP recording','Alerts','Healthy updates','Peak ms','After signal loss'],rows))
    txt.append('The UDP test used localhost and archived audio. The receive buffer was capped at 425,984 bytes by the server. No kernel settings were changed. Live hardware was disconnected. Batch and incremental decisions were also checked with gaps, resets and missing arrays. The archive contains no raw audio.')
    Path('reports/REJECT_1218.md').write_text('\n\n'.join(txt)+'\n')
if __name__=='__main__':prepare()
