"""Feature-group attention over one two-second window. No target metadata as input."""
import torch
from torch import nn
class EvidenceNet(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.register_buffer('center',torch.zeros(126))
        self.register_buffer('scale',torch.ones(126))
        self.layers=nn.Sequential(nn.Linear(126,width),nn.LayerNorm(width),nn.SiLU(),
                                  nn.Dropout(.12),nn.Linear(width,width//2),nn.SiLU(),
                                  nn.Linear(width//2,1))

    def forward(self,x):
        return self.layers(((x-self.center)/self.scale).clamp(-6,6)).squeeze(-1)

class AcousticTransformer(nn.Module):
    """Three tokens represent spatial coherence, individual mics and the plate average."""
    def __init__(self,d=32):
        super().__init__()
        self.register_buffer('center',torch.zeros(126))
        self.register_buffer('scale',torch.ones(126))
        self.spatial=nn.Linear(20,d)
        self.spectral=nn.Linear(53,d)
        self.role=nn.Parameter(torch.randn(1,3,d)*.12)
        self.encoder=nn.TransformerEncoderLayer(d,2,64,dropout=.08,batch_first=True,norm_first=True,activation='gelu')
        self.out=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,1))
    def forward(self,x):
        dims=x.shape[:-1]
        a=((x.reshape(-1,126)-self.center)/self.scale).clamp(-6,6)
        tokens=torch.cat([self.spatial(a[:,:20]).unsqueeze(1),self.spectral(a[:,20:].reshape(-1,2,53))],1)
        return self.out(self.encoder(tokens+self.role).mean(1)).reshape(dims)
def make(kind):
    if kind=='transformer':return AcousticTransformer()
    if kind in ('mlp','plain'):return EvidenceNet(72)
    raise ValueError(kind)
