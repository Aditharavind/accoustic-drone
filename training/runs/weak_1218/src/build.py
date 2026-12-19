from render import *
import render as lib
import challenge
import sys
def dispatch(job):
    split=job[0]
    lib.make=challenge.make_extra if split in ('tune','challenge') else make
    return block(job)
if __name__=='__main__':
    scenes.prepare()
    ex.prepare()
    plan={'train':(600,10),'tune':(96,4),'challenge':(144,2),'test':(72,2)}
    jobs=[(s,j,plan[s][1]) for s in (sys.argv[1:] or list(plan)) for j in range(plan[s][0])]
    t=time.monotonic()
    with ProcessPoolExecutor(48) as pool:
        for i,job in enumerate(as_completed([pool.submit(dispatch,j) for j in jobs])):
            try:print(i+1,len(jobs),job.result(),round(time.monotonic()-t,2))
            except Exception as err:
                import traceback
                traceback.print_exc()
                raise
