import torch, numpy as np
from fit import make,loss
torch.set_num_threads(2)
torch.manual_seed(118)
m=torch.tensor([[-11,7,10,250,1,-10,18,0]]*64,dtype=torch.float32)
w=torch.ones(len(m))
good=torch.tensor([[-3.,1.,5.]]*len(m))
bad=torch.tensor([[-3.,5.,1.]]*len(m))
def physics(x):return loss(x,m,w,True)-loss(x,m,w,False)
assert physics(good)<physics(bad)
m[:,0]=-50.
x=torch.zeros_like(good,requires_grad=True)
loss(x,m,w,True).backward()
assert abs(x.grad[0,1])<abs(x.grad[0,2])
for k in ('plain','mlp','transformer'):
    model=make(k)
    x=torch.randn(96,3,126)
    optimizer=torch.optim.AdamW(model.parameters(),fused=False)
    t=loss(model(x[:64]),m,w,k!='plain')
    t.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())
    optimizer.step()
    model.eval()
    with torch.inference_mode():
        y=model(x)
        assert torch.allclose(y[:,0],model(x[:,0]),atol=2e-5)
    print(k,float(t.detach()),'independent scoring and gradients passed')
print('Physics margin direction and weak signal weighting passed')
