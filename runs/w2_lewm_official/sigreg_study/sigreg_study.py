import json, sys, time
import torch
from module import SIGReg

torch.set_num_threads(4)
torch.manual_seed(42)
T,B,D=4,128,192
base=torch.randn(T,B,D)
samples={'gaussian':base,'collapse':torch.zeros_like(base),'near_collapse':base*.01,'correlated':base[...,:1].repeat(1,1,D),'large_variance':base*3}
reg=SIGReg(knots=17,num_proj=1024)
out={'torch':torch.__version__,'device':'cpu','dtype':'float32','shape':[T,B,D],'seed':42,'projection_seed':123,'distributions':{},'optimization':[]}
for name,z in samples.items():
    z=z.clone().requires_grad_(True)
    torch.manual_seed(123)
    loss=reg(z); loss.backward()
    out['distributions'][name]={'loss':loss.item(),'grad_norm':z.grad.norm().item(),'finite':bool(torch.isfinite(loss) and torch.isfinite(z.grad).all())}
torch.manual_seed(42)
z=torch.nn.Parameter(torch.randn(4,128,32)*.05)
reg=SIGReg(knots=17,num_proj=128)
opt=torch.optim.Adam([z],lr=.05)
for step in range(101):
    if step in (0,20,50,100):
        with torch.random.fork_rng():
            torch.manual_seed(123)
            with torch.no_grad():
                out['optimization'].append({'step':step,'loss':reg(z).item(),'mean_std':z.std(dim=1,unbiased=False).mean().item()})
    if step==100: break
    opt.zero_grad(); loss=reg(z); loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(z.grad).all()
    opt.step()
print(json.dumps(out,indent=2))
