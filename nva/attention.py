"""NVA attention for FLUX.1-dev."""
import torch

from . import geometry


class FluxProcessor:
    _attention_backend=None
    _parallel_config=None
    def __init__(self,controller,layer):self.controller=controller;self.layer=layer
    def __call__(self,attn,hidden_states,encoder_hidden_states=None,attention_mask=None,image_rotary_emb=None):
        from .models.flux.projections import _get_qkv_projections
        q,k,v,tq,tk,tv=_get_qkv_projections(attn,hidden_states,encoder_hidden_states)
        q,k,v=[x.unflatten(-1,(attn.heads,-1)) for x in [q,k,v]]
        q=attn.norm_q(q);k=attn.norm_k(k)
        if encoder_hidden_states is not None and attn.added_kv_proj_dim is not None:
            tq,tk,tv=[x.unflatten(-1,(attn.heads,-1)) for x in [tq,tk,tv]]
            tq=attn.norm_added_q(tq);tk=attn.norm_added_k(tk)
            n=tq.shape[1];q,k,v=[torch.cat([a,b],1) for a,b in [(tq,q),(tk,k),(tv,v)]]
        else:n=512
        result=self.controller.attention(self.layer,q,k,v,n).flatten(2,3).to(hidden_states.dtype)
        if encoder_hidden_states is None:return result
        text,image=result[:,:n],result[:,n:]
        return attn.to_out[1](attn.to_out[0](image)),attn.to_add_out(text)


class Controller:
    def __init__(self, pipe, records):
        self.pipe = pipe
        self.records = records
        self.defaults = dict(pipe.transformer.attn_processors)
        self.cache = {}
        self.text_cache = {}

    def __enter__(self):
        self.pipe.transformer.set_attn_processor({
            name: FluxProcessor(self, index) for index, name in enumerate(self.defaults)
        })
        return self

    def __exit__(self, *_):
        self.pipe.transformer.set_attn_processor(dict(self.defaults))
        self.cache.clear()

    def attention(self, layer, q, k, v, n):
        from .kernel.prepared import operator

        if layer not in self.cache:
            weights = self.records[layer]
            offset = weights.shape[2] - 1024
            self.cache[layer] = geometry.support(weights[:, :, offset:].to(q.device))
        text_key = (n, q.device)
        if text_key not in self.text_cache:
            self.text_cache[text_key] = (torch.ones(n, 128, device=q.device), torch.zeros(n, 128, device=q.device))
        text_cos, text_sin = self.text_cache[text_key]
        return operator(q, k, v, n, self.cache[layer], text_cos, text_sin)
