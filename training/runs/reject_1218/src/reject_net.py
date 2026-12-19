"""Four acoustic conditions. Only binary drone presence is reported to the user."""
from pathlib import Path
from spectrum_net import SpectrumNet,C,F,nn,torch,np,digest
DEST=Path('runs/reject_1218')
def build():
    net=SpectrumNet('harmonic')
    net.head[-1]=nn.Linear(48,4)
    return net
def load():
    net=build()
    path=DEST/'traffic.pt'
    net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    return net.eval()
@torch.inference_mode()
def logits(net,x):
    a=np.asarray(x).reshape(-1,C,F)
    z=[net(torch.as_tensor(a[i:i+128],dtype=torch.float32,device=net.mean.device)).cpu().numpy() for i in range(0,len(a),128)]
    return np.concatenate(z).reshape(*x.shape[:-2],4)
def margin(z):
    return z[...,1]-np.logaddexp.reduce(z[...,[0,2,3]],axis=-1)
