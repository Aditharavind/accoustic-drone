"""One-shot, bounded follow-up on Dataset main.zip. Write results only, never train or deploy."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
import json
from pathlib import Path
import tempfile
import time
from zipfile import ZipFile,is_zipfile
from zoneinfo import ZoneInfo

ROOT=Path('runs/physics')
ARCHIVE=Path.home()/'Downloads'/'Dataset main.zip'
TZ=ZoneInfo('Asia/Kolkata')


def write(state,**kw):
    dest=ROOT/'download_status.json'
    dest.with_suffix('.tmp').write_text(json.dumps(dict(updated=datetime.now(TZ).isoformat(),state=state,**kw),indent=2))
    dest.with_suffix('.tmp').replace(dest)


def init():
    import torch
    from skyear.physics_ensemble import PhysicsEnsemble
    global model
    torch.set_num_threads(1)
    model=PhysicsEnsemble(json.loads((ROOT/'config.json').read_text()))


def run(job):
    from detect_presence import load_session
    from detect_clean import summary
    from physics_import import copy_checked
    folder,entries=job
    try:
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            dest=Path(tmp)
            for name,member in entries.items():
                copy_checked(ARCHIVE,member,None,dest/name)
            meta=json.loads((dest/'meta.json').read_text(encoding='utf-8-sig'))
            if meta.get('fs',16000)!=16000 or meta.get('mics_per_board',128)!=128:
                raise ValueError('Unsupported recording format')
            for board in ('A8','B2','C9'):
                n=(dest/(board+'.pkt')).stat().st_size
                expected=meta.get('packets',{}).get(board)
                if n%1048 or (expected is not None and n!=expected*1048):
                    raise ValueError('Invalid packet count')
            result=summary(list(model.replay(load_session(dest))))
            return dict(folder=folder,declared_type=meta.get('type'),label_verified=False,**result)
    except Exception as exc:
        return dict(folder=folder,error=str(exc))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--until',required=True,help='Local IST ISO date and time')
    parser.add_argument('--once',action='store_true')
    args=parser.parse_args()
    end=datetime.fromisoformat(args.until).replace(tzinfo=TZ)
    while True:
        if datetime.now(TZ)>=end:
            write('deadline_reached')
            return
        if is_zipfile(ARCHIVE) and not list(ARCHIVE.parent.glob('Dataset main*.zip.part')):
            break
        write('waiting_for_download',until=end.isoformat())
        if args.once:
            return
        time.sleep(120)
    members={}
    with ZipFile(ARCHIVE) as z:
        for entry in z.infolist():
            folder,_,name=entry.filename.rpartition('/')
            if name in {'meta.json','A8.pkt','B2.pkt','C9.pkt'}:
                group=members.setdefault(folder,{})
                if name in group:
                    raise ValueError('Duplicate ZIP entry')
                group[name]=entry.filename
    jobs=[(folder,files) for folder,files in members.items() if len(files)==4]
    write('scoring',recordings=len(jobs),skipped=len(members)-len(jobs))
    done=errors=0
    with ProcessPoolExecutor(6,initializer=init) as pool, (ROOT/'download_replays.jsonl').open('w') as out:
        for i in range(0,len(jobs),6):
            if datetime.now(TZ)>=end:
                break
            for row in pool.map(run,jobs[i:i+6]):
                print(json.dumps(row,allow_nan=False),file=out,flush=True)
                errors+=int('error' in row)
                done+=1
            write('scoring',recordings=len(jobs),processed=done,errors=errors)
    write('finished' if done==len(jobs) else 'deadline_reached',processed=done,
          errors=errors,recordings=len(jobs),skipped=len(members)-len(jobs))


if __name__=='__main__':
    try:
        main()
    except Exception as exc:
        write('error',error=str(exc))
        raise
