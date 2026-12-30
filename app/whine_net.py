"""Small auxiliary spectral model. The output is a score, not a calibrated probability."""
from pathlib import Path
import hashlib,json
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from whine_features import WIDTH,from_arrays

def conv(inputs,outputs,kernel,stride=1):
    return nn.Sequential(nn.Conv1d(inputs,outputs,kernel,stride,padding=kernel//2,bias=False),
                         nn.BatchNorm1d(outputs),nn.SiLU())

class WhineNet(nn.Module):
    def __init__(self):
        super().__init__()
        # Frequencies in 8 Hz bins. The second branch looks at up to 8 multiples of a pitch.
        tones=torch.arange(5,113)
        harmonic=torch.arange(1,9)[:,None]*tones[None,:]
        self.register_buffer('indices',harmonic.clamp_max(WIDTH-1).flatten(),persistent=False)
        self.spectrum=nn.Sequential(conv(6,16,7,2), conv(16,24,5,2), conv(24,24,5,2), conv(24,24,5,2))
        self.comb=nn.Sequential(conv(24,16,3),conv(16,16,5,2),conv(16,16,3))
        self.readout=nn.Sequential(nn.Linear(2*(24*4+16*2),32),nn.SiLU(),nn.Dropout(.20),nn.Linear(32,1))
    def forward(self,x):
        # Remove broad, site-specific microphone EQ. Retain fine spectral structure.
        a=x[:,:1]
        residual=a-F.avg_pool1d(a,49,stride=1,padding=24,count_include_pad=False)
        normalized=torch.cat([residual,x[:,1:]],dim=1)
        z=self.spectrum(normalized)
        support=F.max_pool1d(x[:,1:4],3,1,1)
        harmonics=support.index_select(2,self.indices).reshape(x.size(0),24,-1)
        c=self.comb(harmonics)
        result=[]
        for u,groups in ((z,4),(c,2)):
            for fn in (F.adaptive_avg_pool1d,F.adaptive_max_pool1d):
                result.append(fn(u,groups).flatten(1))
        return self.readout(torch.cat(result,dim=1)).squeeze(-1)

class WhineMonitor:
    def __init__(self,folder=None):
        root=Path(folder or Path(__file__).resolve().parent)
        self.cfg=json.loads((root/'whine.json').read_text())
        path=root/'whine.pt'
        if self.cfg['version']!=2 or hashlib.sha256(path.read_bytes()).hexdigest()!=self.cfg['sha256']:
            raise ValueError('Unexpected propeller model')
        self.device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model=WhineNet().to(self.device).eval()
        self.model.load_state_dict(torch.load(path,map_location=self.device,weights_only=True))
        self.threshold=float(self.cfg['threshold'])
        self.repeats=0
        self.last=None
    def reset(self):
        self.last=None
        self.repeats=0
    @torch.inference_mode()
    def update(self,arrays,end):
        if self.last is None or abs(end-self.last-.5)>.01:self.reset()
        x=torch.from_numpy(from_arrays(arrays)).unsqueeze(0).to(self.device,non_blocking=True)
        score=float(self.model(x).sigmoid().item())
        if not np.isfinite(score):raise ValueError("Whine output is invalid")
        self.repeats=self.repeats+1 if score>self.threshold else 0
        self.last=end
        return dict(whine_score=round(score,5),whine_threshold=round(self.threshold,5),
                    whine_status='PERSISTENT' if self.repeats>=3 else ('BRIEF' if self.repeats else 'LOW'))
