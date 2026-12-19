"""Join scenario tags to the example index using exact equality of every feature triplet."""
from prepare import OUT,BASE,manifest
import pyarrow as pa,pyarrow.parquet as pq
from collections import Counter
from pathlib import Path
import numpy as np,json,re,os
parts=[('night_1218',1024,8),('physics',144,8),('traffic_1218',88,8),('climate_1218',132,12),('million_1218',300,20)]
base=OUT/'million'
with np.load('data_noise/esc50/noise_bank.npz') as f:cats=f['cats']
def tune(r):
    names=[]
    for x in r.get('tuning',[]):
        t=x.get('profile') if isinstance(x,dict) else x
        if t is not None:
            assert isinstance(t,str) and re.fullmatch('[a-zA-Z0-9_.-]{1,48}',t) and '__' not in t
            names.append(t)
    return '+'.join(names) or None
def tags(r):
    machine=r.get('machine')
    if isinstance(machine,bool):machine='generic_motor' if machine else 'none'
    return (r['seed'],r.get('vehicle'),machine,r.get('wind_db',r.get('wind')),
            None if r['noise'] is None else str(cats[r['noise']]),r.get('rpm'),r.get('vehicle_db'),r.get('motor'),tune(r),
            any('__' in s or s.startswith('R') for s in r['sources']))
fields=[('scene_seed',pa.int64()),('vehicle',pa.string()),('machine',pa.string()),('wind_db',pa.float32()),('esc_category',pa.string()),('vehicle_rpm',pa.float32()),('vehicle_db',pa.float32()),('extra_motor',pa.bool_()),('tuning_profiles',pa.string()),('recorded_drone_source',pa.bool_())]
allseeds=set()
for split in ['train','val','test']:
    name='validation' if split=='val' else split
    out=base/(name+'.parquet');table=pq.read_table(out)
    labels=[]
    for family,count,first in parts:
        file=base/(family+'_'+split+'.npz')
        if not file.exists():continue
        with np.load(file) as f:full=f['x']
        start=10 if family=='million_1218' else 0
        ran=range(first,count) if split=='train' else range(start,first) if split=='val' else range(10)
        k=0
        for j in ran:
            with np.load(Path('runs')/family/'blocks'/f'{j:03d}.npz',allow_pickle=False) as z:
                x=z['x']
                assert np.array_equal(x,full[k:k+len(x)])
                meta=json.loads(str(z['meta']))
                assert len(meta)==len(x)
            k+=len(x)
            labels.extend(map(tags,meta))
        assert len(full)==k and table.column('file')[(len(labels)-k)*3].as_py()=='million/'+file.name
    assert 3*len(labels)==len(table)
    keys={r[0] for r in labels}
    assert len(labels)==len(keys) and allseeds.isdisjoint(keys)
    allseeds.update(keys)
    for (column,dtype),values in zip(fields,zip(*labels),strict=True):
        if column in table.column_names:table=table.drop_columns([column])
        ss=[y for v in values for y in ((None,v,v) if column in ('tuning_profiles','recorded_drone_source') else (v,v,v))]
        table=table.append_column(column,pa.array(ss,type=dtype))
    print(split,len(table),Counter(t[1] for t in labels),Counter(t[2] for t in labels))
    pq.write_table(table,out.with_suffix('.new'),compression='zstd',row_group_size=30000)
    assert pq.read_table(out.with_suffix('.new')).equals(table)
assert len(allseeds)==344000
for p in base.glob('*.new'):p.replace(p.with_suffix('.parquet'))
manifest('million')
print('MATCHED',len(allseeds))
