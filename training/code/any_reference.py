"""Re-render range scenarios with identical seeds for the frozen supervisor baseline."""
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import torch
import any_scenarios as scenes
from skyear.hybrid import Hybrid

def init():
    global model
    torch.set_num_threads(1)
    model = Hybrid(json.loads(Path('runs/clean_presence/config.json').read_text()))


def original(arrays):
    raw,valid,_ = model.score(arrays)
    return dict(raw=raw,valid=valid)


if __name__=='__main__':
    scenes.prepare()
    scenes.OUT = scenes.OUT/'baseline'
    (scenes.OUT/'scenes').mkdir(parents=True,exist_ok=True)
    scenes.compute = original
    with ProcessPoolExecutor(18,initializer=init) as pool:
        for i in pool.map(scenes.range_job,range(24)):
            print('baseline',i,flush=True)
