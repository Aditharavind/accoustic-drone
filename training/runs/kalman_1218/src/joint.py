"""Use the same reference and two calibrated three-member committees."""
from pathlib import Path
import json
import numpy as np
from skyear.physics_ensemble import Committee

class Joint:
    def __init__(self,cfg):
        self.climate=Committee(cfg)
        self.traffic_cfg=json.loads(Path('runs/traffic_1218/config.json').read_text())
        self.traffic=Committee(self.traffic_cfg)
        self.cfg=cfg
    def evidence(self,x,v):
        def unit(model,c):
            return (model.evidence(x,v)-c['traffic_floor'])/max(.6,c['traffic_high']-c['traffic_floor'])
        val=.60*unit(self.climate,self.cfg)+.40*unit(self.traffic,self.traffic_cfg)
        return self.cfg['traffic_floor']+val*max(.6,self.cfg['traffic_high']-self.cfg['traffic_floor'])
