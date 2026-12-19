import time,torch
from acoustic_models import make
torch.set_num_threads(5)
for k in ['mlp','transformer']:
    x=torch.randn(2048,3,126)
    m=make(k)
    op=torch.optim.AdamW(m.parameters(),lr=.001)
    for i in range(9):
        if i==2:t=time.monotonic()
        op.zero_grad(set_to_none=True)
        s=m(x)
        s.square().mean().backward()
        op.step()
    print(k,sum(p.numel() for p in m.parameters()),(time.monotonic()-t)/7,'sec per batch',flush=True)
