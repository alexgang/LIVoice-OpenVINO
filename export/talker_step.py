"""Static-length stateful Talker step + Dual-Path Gating Bridge for OpenVINO export (LIV-007).

TalkerStepOV mirrors upstream `model/model_si.py::TalkerDecodeGraph._forward` on the talker backbone
(Qwen3Model, `talker.decoder`):
  * one static length L per graph (1 = decode step, Lp = prefill piece; longer prefills are decomposed on the host);
  * the KV cache is a fixed buffer of M (= max_len) slots + 1 trash slot (index M) per layer, written in-graph at
    `slots` (= upstream write_slots, ring / pin_sos arithmetic done on the host), then the queries attend the
    WHOLE buffer under the host-computed additive `mask` -- exactly upstream's order (cache.update, then attention
    over the full StaticCache with the explicit mask);
  * RoPE cos/sin for the absolute positions come from the host (float32, like upstream's rotary_emb).
Inputs:  x [1,L,D], cos/sin [1,L,hd], mask [1,1,L,M+1], slots [L] int64, past_k.{i}/past_v.{i} [1,Hkv,M+1,hd]
Outputs: hidden [1,L,D] (after the final norm, = last_hidden_state), kv_k.{i}, kv_v.{i} (full buffers -> states)

BridgeOV mirrors `SI._fuse_talker_condition(bridge_hidden, text_hidden)`:
  cond = fusion(thinker_proj(bridge_hidden) [zeroed if cond_mode == 'text_only'], text_proj(text_hidden)).
Every op is per token, so a static length with end padding / chunking on the host is exact.
"""
import torch
from torch import nn

from transformers.models.qwen3 import modeling_qwen3 as _q3


class TalkerStepOV(nn.Module):
    def __init__(self, decoder, max_len=2048):
        super().__init__()
        self.m = decoder
        self.cfg = decoder.config
        self.max_len = int(max_len)
        if getattr(self.cfg, 'sliding_window', None) and any(
                t == 'sliding_attention' for t in (getattr(self.cfg, 'layer_types', None) or [])):
            raise ValueError('talker with sliding-window layers is not supported')
        self.n_layers = len(decoder.layers)

    def kv_slots(self):
        return self.max_len + 1

    def input_names(self):
        n = ['x', 'cos', 'sin', 'mask', 'slots']
        for i in range(self.n_layers):
            n += [f'past_k.{i}', f'past_v.{i}']
        return n

    def output_names(self):
        n = ['hidden']
        for i in range(self.n_layers):
            n += [f'kv_k.{i}', f'kv_v.{i}']
        return n

    def state_pairs(self):
        return {f'past_{c}.{i}': f'kv_{c}.{i}' for i in range(self.n_layers) for c in ('k', 'v')}

    def example_inputs(self, L):
        cfg, S = self.cfg, self.kv_slots()
        rot = self.m.rotary_emb
        cos, sin = rot(torch.zeros(1, L, cfg.hidden_size), torch.arange(L)[None])
        mask = torch.full((1, 1, L, S), float('-inf'))
        mask[0, 0, :, :L] = torch.triu(torch.full((L, L), float('-inf')), 1)
        ins = [torch.randn(1, L, cfg.hidden_size) * 0.1, cos, sin, mask, torch.arange(L, dtype=torch.int64)]
        hd = getattr(cfg, 'head_dim', cfg.hidden_size // cfg.num_attention_heads)
        for _ in range(self.n_layers):
            shp = (1, cfg.num_key_value_heads, S, hd)
            ins += [torch.zeros(shp), torch.zeros(shp)]
        return tuple(ins)

    @staticmethod
    def _attn(a, x, cos, sin, mask, slots, pk, pv):
        B, L, _ = x.shape
        hd = a.head_dim
        q = a.q_norm(a.q_proj(x).view(B, L, -1, hd)).transpose(1, 2)
        k = a.k_norm(a.k_proj(x).view(B, L, -1, hd)).transpose(1, 2)
        v = a.v_proj(x).view(B, L, -1, hd).transpose(1, 2)
        q, k = _q3.apply_rotary_pos_emb(q, k, cos, sin)
        Hkv, S = pk.shape[1], pk.shape[2]
        idx = slots.view(1, 1, -1, 1).expand(1, Hkv, L, hd)
        kb, vb = pk.scatter(2, idx, k.to(pk.dtype)), pv.scatter(2, idx, v.to(pv.dtype))
        Hq = q.shape[1]
        rep = Hq // Hkv
        qg = q.reshape(B, Hkv, rep * L, hd)                       # head h = kv * rep + r (repeat_interleave order)
        sc = torch.matmul(qg, kb.transpose(-1, -2).to(q.dtype)).view(B, Hkv, rep, L, S) * a.scaling
        p = torch.softmax(sc + mask.to(q.dtype).view(1, 1, 1, L, S), dim=-1).reshape(B, Hkv, rep * L, S)
        o = torch.matmul(p, vb.to(q.dtype)).view(B, Hkv, rep, L, hd).reshape(B, Hq, L, hd)
        return a.o_proj(o.transpose(1, 2).reshape(B, L, -1)), kb, vb

    def forward(self, x, cos, sin, mask, slots, *kv):
        h = x
        outs = []
        for i, layer in enumerate(self.m.layers):
            r = h
            y, kb, vb = self._attn(layer.self_attn, layer.input_layernorm(h), cos, sin, mask, slots,
                                   kv[2 * i], kv[2 * i + 1])
            h = r + y
            h = h + layer.mlp(layer.post_attention_layernorm(h))
            outs += [kb, vb]
        return (self.m.norm(h), *outs)


class BridgeOV(nn.Module):
    """Dual-Path Gating Bridge: (thinker hidden, talker text embedding) -> talker condition."""

    def __init__(self, talker, text_only=False):
        super().__init__()
        self.thinker_proj, self.text_proj, self.fusion = talker.thinker_proj, talker.text_proj, talker.fusion
        self.text_only = bool(text_only)

    def forward(self, bridge_hidden, text_hidden):
        cond = self.thinker_proj(bridge_hidden)
        if self.text_only:
            cond = torch.zeros_like(cond)
        return self.fusion(cond, self.text_proj(text_hidden.to(cond.dtype)))
