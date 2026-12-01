"""Explicit first-order training step; no implicit monkeypatch of backward.
The R76 sink implementation is preserved byte-for-byte in _frozen/sink.py.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import torch
from torch import nn
from ._frozen.sink import split_head_backward
from ._frozen.loss import tiled_causal_ce
from ._frozen.eightbit import compatible_kwargs, validate_quantized_state

class FusedGELU(nn.Module):
    def forward(self, x):
        return torch.nn.functional.gelu(x, approximate='tanh')

@dataclass(frozen=True)
class StepResult:
    loss: float
    clip_norm: float
    supervised_tokens: int
    resident_reuses: int
    microbatches: int


# Only the exact input-requires-grad hook installed by the framework during
# our explicit checkpoint setup is supported. This is a correctness guard,
# not a security boundary. Unknown hooks fail closed with inventory details.
_HOOK_ATTRS = ('_forward_hooks', '_forward_pre_hooks', '_backward_hooks', '_backward_pre_hooks')


def _hook_inventory(model):
    return tuple((name, module, attr, key, fn)
                 for name, module in model.named_modules()
                 for attr in _HOOK_ATTRS
                 for key, fn in getattr(module, attr, {}).items())


def _describe_hooks(hooks):
    return '; '.join(f'{name or "<root>"}:{attr}[{key}] '
                     f'{getattr(fn, "__module__", type(fn).__module__)}.'
                     f'{getattr(fn, "__qualname__", type(fn).__qualname__)}'
                     for name, module, attr, key, fn in hooks) or '<none>'


def _accept_checkpoint_hooks(model):
    # Called only after an empty pre-prepare inventory and the framework call.
    # HF's enable_input_require_grads records RemovableHandle(s) on the model.
    handles = list(getattr(model, '_require_grads_hooks', None) or ())
    legacy = getattr(model, '_require_grads_hook', None)
    if legacy is not None:
        handles.append(legacy)
    handle_ids = {getattr(h, 'id', None) for h in handles}
    hooks = _hook_inventory(model)
    emb = model.get_input_embeddings()
    for name, module, attr, key, fn in hooks:
        if not (module is emb and attr == '_forward_hooks' and key in handle_ids
                and getattr(fn, '__module__', None) == 'transformers.modeling_utils'
                and getattr(fn, '__qualname__', '').endswith(
                    'enable_input_require_grads.<locals>.make_inputs_require_grads')):
            raise ValueError('unexpected checkpoint hook: ' + _describe_hooks(hooks))
    # A normal tied GPT-2 has one input embedding module, not multiple hooks.
    if len(hooks) > 1:
        raise ValueError('unexpected multiple checkpoint hooks: ' + _describe_hooks(hooks))
    # Store identities, not just names or mutable hook IDs. The tuple is private
    # metadata; unlike a module-valued attribute it is not registered as a child.
    model._shv_checkpoint_hooks = hooks
    return hooks


def _check_hooks(model, prepared=False):
    hooks = _hook_inventory(model)
    if not prepared:
        if hooks:
            raise ValueError('pre-existing model hooks unsupported: ' + _describe_hooks(hooks))
        return
    approved = getattr(model, '_shv_checkpoint_hooks', None)
    if approved is None or len(approved) != len(hooks) or any(
            a[0] != b[0] or a[1] is not b[1] or a[2:4] != b[2:4] or a[4] is not b[4]
            for a, b in zip(approved, hooks)):
        raise ValueError('checkpoint hook inventory changed or not prepared: ' + _describe_hooks(hooks))

def _check_model(model, prepared=False):
    # Scope: ordinary, unwrapped HF GPT2LMHeadModel, not PEFT or arbitrary subclasses.
    from transformers import GPT2LMHeadModel
    if type(model) is not GPT2LMHeadModel:
        raise TypeError('only unwrapped GPT2LMHeadModel is supported')
    c=model.config
    if (c.vocab_size,c.n_embd,c.n_layer,c.n_head)!=(50257,768,12,12) or c.activation_function!='gelu_new':
        raise ValueError('only GPT-2 Small gelu_new')
    if c._attn_implementation!='sdpa':
        raise ValueError('SDPA required')
    ps=list(model.parameters())
    if len(ps)!=148 or sum(p.numel() for p in ps)!=124439808:
        raise ValueError('parameter contract')
    d=ps[0].device
    if d.type!='cuda' or any(p.device!=d or p.dtype!=torch.float32 or not p.requires_grad for p in ps):
        raise ValueError('single CUDA device, all parameters trainable FP32 required')
    w=model.get_input_embeddings().weight
    if w is not model.get_output_embeddings().weight or not w.is_contiguous() or model.lm_head.bias is not None:
        raise ValueError('contiguous tied weight, biasless output head required')
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        raise ValueError('distributed unsupported')
    _check_hooks(model, prepared=prepared)
    if any(p._backward_hooks or getattr(p,'_post_accumulate_grad_hooks',None) for p in ps):
        raise ValueError('parameter hooks unsupported')
    if prepared:
        if not model.training or c.use_cache or not model.is_gradient_checkpointing:
            raise ValueError('prepared training configuration changed')
        if any(m.p!=0 for m in model.modules() if isinstance(m,nn.Dropout)):
            raise ValueError('dropout must remain disabled')
        if not all(type(b.mlp.act) is FusedGELU for b in model.transformer.h):
            raise ValueError('prepared activation changed')
    return ps,d,w


def prepare_gpt2(model):
    """Explicitly opt in to dropout=0, cache off, nonreentrant checkpointing and fused GELU.
    Mutates model training configuration. Do not use when dropout semantics are required.
    """
    _check_model(model)
    model.train(); model.config.use_cache=False
    for m in model.modules():
        if isinstance(m,nn.Dropout): m.p=0.
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    _accept_checkpoint_hooks(model)
    for b in model.transformer.h:
        b.mlp.act=FusedGELU()
    _check_model(model,prepared=True)
    return model


def make_optimizer(model):
    """R79 nonpaged AdamW8bit recipe. Optimizer state is checked after each update."""
    import bitsandbytes as bnb
    ps,_,_=_check_model(model,prepared=True)
    kw,_=compatible_kwargs(bnb.optim.AdamW8bit,dict(lr=5e-5,betas=(.9,.95),eps=1e-6,weight_decay=.01),dict(min_8bit_size=4096,block_wise=True,percentile_clipping=100))
    return bnb.optim.AdamW8bit(ps,**kw)


def _accumulate(forward, weight, ids, labels, micro, mode, tile=256):
    """Private testable primitive. All caller validation and zeroing precede this.
    Each microbatch gets its exact number of supervised tokens as the scaling weight.
    """
    total_tokens=int(labels[:,1:].ne(-100).sum())
    if total_tokens<=0: raise ValueError('no supervised tokens')
    total=torch.zeros((),device=weight.device,dtype=torch.float32);reuses=0;calls=0
    for start in range(0,len(ids),micro):
        end=min(len(ids),start+micro); y=labels[start:end]
        n=int(y[:,1:].ne(-100).sum())
        if n==0: continue
        scale=n/total_tokens; h=forward(ids[start:end]);calls+=1
        if mode=='TILED':
            loss=tiled_causal_ce(h,weight,y,tile);(loss*scale).backward()
        else:
            loss,dx,info=split_head_backward(h,weight,y,scale,tile,mode)
            h.backward(dx);reuses+=int(info['resident_reused']);del dx
        total.add_(loss.detach()*scale);del h,loss
    return float(total),total_tokens,reuses,calls


class GPT2Trainer:
    """Research API. Owns zero_grad/backward/clip/step for a whole effective batch.
    No AMP, gradient hooks, compilation, higher-order gradients or external accumulation.
    On exception discard the trainer; optimizer exceptions may leave partial updates.
    """
    def __init__(self,model,optimizer,*,microbatch=8,mode='SINK'):
        import bitsandbytes as bnb
        self.params,self.device,self.weight=_check_model(model,prepared=True)
        if type(optimizer) is not bnb.optim.AdamW8bit or getattr(optimizer,'is_paged',False):
            raise TypeError('nonpaged AdamW8bit required')
        flat=[p for g in optimizer.param_groups for p in g['params']]
        if len(flat)!=len(self.params) or set(map(id,flat))!=set(map(id,self.params)):
            raise ValueError('optimizer parameter identity mismatch')
        if microbatch not in (8,4,2,1) or mode not in ('TILED','RETURN','SINK'):
            raise ValueError('invalid research mode or microbatch')
        self.model=model;self.optimizer=optimizer;self.microbatch=microbatch;self.mode=mode;self.failed=False

    def _validate(self,ids,labels):
        if self.failed: raise RuntimeError('failed trainer; reload model and optimizer from checkpoint')
        ps,d,w=_check_model(self.model,prepared=True)
        if list(map(id,ps))!=list(map(id,self.params)) or d!=self.device or w is not self.weight:
            raise RuntimeError('model identity changed')
        flat=[p for g in self.optimizer.param_groups for p in g['params']]
        if len(flat)!=len(ps) or set(map(id,flat))!=set(map(id,ps)):
            raise RuntimeError('optimizer parameter identity changed')
        if not torch.is_grad_enabled() or torch.is_inference_mode_enabled() or torch.is_autocast_enabled('cuda') or torch.is_autocast_enabled('cpu'):
            raise ValueError('requires ordinary FP32 grad-enabled context; no autocast')
        if torch.get_float32_matmul_precision()!='highest' or torch.backends.cuda.matmul.allow_tf32:
            raise ValueError('strict FP32 matmul required; set highest and disable TF32')
        if ids.ndim!=2 or ids.shape!=labels.shape or not (1<=ids.shape[0]<=32 and 2<=ids.shape[1]<=512):
            raise ValueError('expected [B,S], B<=32 and 2<=S<=512')
        if any(t.dtype!=torch.long or t.device!=d for t in (ids,labels)):
            raise ValueError('local int64 input and labels required')
        if bool(((ids<0)|(ids>=50257)).any()) or bool(((labels!=-100)&((labels<0)|(labels>=50257))).any()):
            raise ValueError('token/label out of range')
        if not bool(labels[:,1:].ne(-100).any()):raise ValueError('no supervised tokens')
        if any(p.grad is not None for p in ps):raise ValueError('external/resident gradients at step boundary; call zero_grad(set_to_none=True)')

    def _forward(self,ids):
        return self.model.transformer(input_ids=ids,use_cache=False,return_dict=True).last_hidden_state

    def step(self,input_ids,labels=None):
        return self._step(input_ids,labels)

    def _step(self,input_ids,labels=None,*,audit=None):
        # Internal smoke-only observer after full backward; not a supported hook API.
        labels=input_ids if labels is None else labels
        self._validate(input_ids,labels)
        try:
            loss,n,reuses,calls=_accumulate(self._forward,self.weight,input_ids,labels,self.microbatch,self.mode)
            if not math.isfinite(loss) or any(p.grad is None for p in self.params):raise RuntimeError('invalid gradient/loss')
            if audit is not None: audit(self.model)
            norm=torch.nn.utils.clip_grad_norm_(self.params,1.,error_if_nonfinite=True)
            self.optimizer.step()
            q=validate_quantized_state(self.optimizer,4096)
            if q['large_active_parameters']!=50 or q['quantized_uint8_moment_pairs']!=50 or q['blockwise_absmax_pairs']!=50:
                raise RuntimeError('unexpected 8bit state')
            result=StepResult(loss,float(norm),n,reuses,calls)
            self.optimizer.zero_grad(set_to_none=True)
            return result
        except BaseException:
            self.failed=True
            self.optimizer.zero_grad(set_to_none=True)
            raise
