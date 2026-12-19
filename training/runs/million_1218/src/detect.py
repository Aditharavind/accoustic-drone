"""Binary acoustic drone presence. Accept a recorded session or live SkyEar UDP streams."""
import argparse
import json
from pathlib import Path
import torch
from detect_clean import live_updates, emit, summary
from detect_presence import load_session
from compact import Compact,Heads
from road_capped import Road


def binary(row):
    available = row['state'] != 'BLIND'
    return dict(t_s=row.get('t_s'),drone_present=row['alarm'] if available else None,
                alarm_onset=row['alarm_onset'],state=row['state'],
                **{k:row[k] for k in ('arrays_used','proc_ms','reason') if k in row})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument('--session',type=Path)
    src.add_argument('--live',action='store_true')
    parser.add_argument('--windows',action='store_true',help='Print individual decisions during replay')
    parser.add_argument('--bind',default='0.0.0.0')
    parser.add_argument('--port',type=int,default=5000)
    parser.add_argument('--ips',default='A8=192.168.0.8,B2=192.168.0.2,C9=192.168.0.9')
    parser.add_argument('--ports',help='One port per board, e.g. A8=5001,B2=5002,C9=5003')
    parser.add_argument('--duration',type=float,default=0.,help='Live seconds, zero runs until stopped')
    parser.set_defaults(ring_s=5.,max_fill_pkts=4000,rcvbuf=32 << 20)
    parser.add_argument('--model',choices=['plain','mlp','transformer','pair'],required=True)
    parser.add_argument('--filter',action='store_true',help='Apply the new evidence as a filter on the reference')
    args=parser.parse_args()
    if args.session and not args.session.is_dir():
        parser.error('Recording folder does not exist')
    torch.set_num_threads(4)
    ref=json.loads(Path('runs/physics/config.json').read_text())
    keys=['mlp','transformer'] if args.model=='pair' else [args.model]
    if args.filter:
        detector=Road(ref,dict(traffic_floor=0.,traffic_high=1.),Heads(keys))
    else:
        detector=Compact(keys,ref)
    if args.live:
        try:
            for row in live_updates(detector,args):
                emit(binary(row))
        except KeyboardInterrupt:
            pass
    else:
        rows=list(detector.replay(load_session(args.session)))
        if args.windows:
            for row in rows:
                emit(binary(row))
        else:
            info=summary(rows)
            status=info.pop('result')
            emit(dict(drone_present=None if status=='BLIND' else status=='DRONE_ALERT',**info))


if __name__=='__main__':
    main()
