"""Small tied-weight CPU parity regression; not a GPU qualification."""
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from .runtime import _accumulate

class Toy(nn.Module):
    def __init__(self):
        super().__init__();self.emb=nn.Parameter(torch.randn(139,64)*.07);self.w=nn.Parameter(torch.randn(64,128)*.07);self.v=nn.Parameter(torch.randn(128,64)*.07)
    def forward(self,ids):
        return checkpoint(lambda x:x+torch.nn.functional.gelu(x@self.w,approximate='tanh')@self.v,self.emb[ids],use_reentrant=False)

def errors(a,b):
    if a.keys()!=b.keys():raise ValueError('tensor keys differ')
    ns=ds=0.;worst=0.;count=0
    for n,x in a.items():
        y=b[n];x=x.detach().double();y=y.detach().double()
        if x.shape!=y.shape or not torch.isfinite(x).all() or not torch.isfinite(y).all():raise ValueError('bad tensor '+n)
        r=float(x.square().sum());d=float((x-y).square().sum());ns+=r;ds+=d;worst=max(worst,d**.5/max(r**.5,1e-12));count+=1
    return {'global_rel_l2':ds**.5/max(ns**.5,1e-12),'worst_tensor_rel_l2':worst,'tensor_count':count}

def run():
    torch.set_num_threads(2);torch.manual_seed(7647)
    initial=Toy().state_dict();ids=torch.arange(9*13).reshape(9,13)%139;labels=ids.clone();labels[1,4]=-100;labels[7,6:]=-100
    # A completely masked middle microbatch must be skipped.
    labels[4:8,1:]=-100
    results={};records=[]
    for mode in ('TILED','RETURN','SINK'):
        m=Toy();m.load_state_dict(initial);o=torch.optim.AdamW(m.parameters(),lr=5e-5,foreach=False)
        for k in range(2):
            o.zero_grad(set_to_none=True);before={n:p.detach().clone() for n,p in m.named_parameters()}
            loss,n,reuses,calls=_accumulate(m,m.emb,ids,labels,4,mode,7)
            g={n:p.grad.detach().clone() for n,p in m.named_parameters()};torch.nn.utils.clip_grad_norm_(m.parameters(),1.);o.step()
            delta={n:p.detach()-before[n] for n,p in m.named_parameters()}
            results[mode,k]=(loss,g,delta)
            if mode!='TILED':
                ref=results['TILED',k];ge=errors(ref[1],g);de=errors(ref[2],delta)
                assert ge['global_rel_l2']<=1e-5 and ge['worst_tensor_rel_l2']<=1e-4 and de['global_rel_l2']<=.005 and de['worst_tensor_rel_l2']<=.02
                assert abs(loss-ref[0])<=1e-6 and reuses==(1 if mode=='SINK' else 0) and calls==2
                records.append({'mode':mode,'step':k,'loss_abs':abs(loss-ref[0]),'grad':ge,'delta':de,'resident_reuses':reuses})
    return {'status':'CPU_SELFTEST_PASS','records':records,'gpu_qualified':False}
