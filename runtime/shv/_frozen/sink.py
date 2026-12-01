"""A first-order graph-cut experiment, using public ATen GEMMs and CE.

Only the final tied output weight may be written; its embedding contribution
is subsequently accumulated by the ordinary autograd engine. No hooks mutate
.grad during engine execution. Not a general autograd replacement.
"""
from __future__ import annotations
import torch
import torch.nn.functional as F


def split_head_backward(hidden, weight, labels, scale, tile, mode):
    if mode not in ('RETURN','SINK') or tile<=0 or not (0<scale<=1):
        raise ValueError('invalid schedule')
    if hidden.ndim!=3 or labels.shape!=hidden.shape[:2] or hidden.shape[1]<2 or weight.ndim!=2 or weight.shape[1]!=hidden.shape[-1]:
        raise ValueError('shape contract')
    if not weight.is_leaf or not weight.requires_grad or not hidden.requires_grad or hidden.dtype!=torch.float32 or weight.dtype!=torch.float32 or hidden.device!=weight.device or labels.device!=weight.device or labels.dtype!=torch.long or not weight.is_contiguous():
        raise ValueError('requires contiguous FP32 leaf, FP32 hidden and local int64 labels')
    if weight.grad is not None and (weight.grad.shape!=weight.shape or weight.grad.dtype!=weight.dtype or weight.grad.device!=weight.device or not weight.grad.is_contiguous() or weight.grad.requires_grad):
        raise RuntimeError('unexpected resident gradient')
    # All operations below the graph cut are detached except local logits CE.
    old=weight.grad
    with torch.no_grad():
        if mode=='SINK':
            if old is None:weight.grad=torch.zeros_like(weight)
            dest=weight.grad
        else:dest=torch.zeros_like(weight)
        h=hidden.detach()[:,:-1,:].reshape(-1,hidden.shape[-1]);y=labels[:,1:].contiguous().reshape(-1)
        denom=(y!=-100).sum().clamp_min(1)
        dh=torch.empty_like(h);total=torch.zeros((),device=hidden.device,dtype=torch.float32)
        for s in range(0,y.numel(),tile):
            e=min(s+tile,y.numel());x=h[s:e];target=y[s:e]
            logits=F.linear(x,weight.detach()).requires_grad_(True)
            with torch.enable_grad():
                loss=F.cross_entropy(logits,target,ignore_index=-100,reduction='sum')
                g,=torch.autograd.grad(loss/denom*scale,logits)
            total.add_(loss.detach());del logits,loss
            dest.addmm_(g.t(),x)
            torch.mm(g,weight.detach(),out=dh[s:e]);del g,x,target
        if mode=='RETURN':
            if old is None:weight.grad=dest
            else:old.add_(dest)
        dx=torch.zeros_like(hidden);dx[:,:-1,:].copy_(dh.reshape(hidden.shape[0],hidden.shape[1]-1,hidden.shape[2]))
        result=total/denom
        reused=old is not None and dest is old
        # No extra full output-gradient allocation may survive into the transformer VJP.
        del dest,old,h,dh,total
    return result,dx,{'resident_reused':reused,'private_weight_grad_bytes':weight.numel()*weight.element_size() if mode=='RETURN' else 0,'weight_grad_bytes':weight.numel()*weight.element_size()}
