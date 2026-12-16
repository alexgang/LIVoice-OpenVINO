"""Stateless, static-length Thinker step for OpenVINO export (LIV-003).

Mirrors `model/qwen3_5_static.py::Qwen3_5StaticRunner._forward` of the vendored upstream, but:
  * all state comes in as inputs and the updated state goes out as outputs (no in-place writes);
  * ring-slot bookkeeping, attention mask and RoPE tables are computed on the CPU (runtime/state_bank.py);
  * the gated delta rule is unrolled for the static length L (no chunk kernel);
  * end-padding support: `valid` (L,) zeroes beta and g of padded steps so the recurrent state is untouched,
    and `conv_idx` (K-1,) picks the conv tail from the last *valid* columns.

Inputs  (names are a contract with runtime/ov_thinker.py):
    x [1,L,D], cos [1,L,R], sin [1,L,R], mask [1,1,L,M+L] (additive), valid [L], conv_idx [K-1] (int64),
    past_k.{i}, past_v.{i} [1,n_kv,M,hd] for every full-attention layer i (absolute layer index),
    conv.{j} [1,C,K-1], rec.{j} [1,H,dk,dv] for every linear-attention layer j.
Outputs:
    hidden [1,L,D], new_k.{i}, new_v.{i} [1,n_kv,L,hd], conv_out.{j}, rec_out.{j}.
"""
import torch
import torch.nn.functional as F
from torch import nn

from transformers.models.qwen3_next import modeling_qwen3_next as _qn


def l2norm(x, eps=1e-6):
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)


def recurrent_delta_rule(q, k, v, g, beta, state):
    """Unrolled gated delta rule, same math as transformers' torch_recurrent_gated_delta_rule
    (use_qk_l2norm_in_kernel=True). q,k: [B,L,H,dk]; v: [B,L,H,dv]; g,beta: [B,L,H]; state: [B,H,dk,dv] fp32."""
    out_dtype = q.dtype
    q = l2norm(q.float())
    k = l2norm(k.float())
    v = v.float()
    g = g.float()
    beta = beta.float()
    q = q * (q.shape[-1] ** -0.5)
    s = state.float()
    outs = []
    for t in range(q.shape[1]):
        s = s * g[:, t].exp()[..., None, None]
        k_t = k[:, t]                                         # [B,H,dk]
        kv_mem = (s * k_t[..., None]).sum(dim=-2)             # [B,H,dv]
        delta = (v[:, t] - kv_mem) * beta[:, t][..., None]
        s = s + k_t[..., None] * delta[..., None, :]
        outs.append((s * q[:, t][..., None]).sum(dim=-2))
    core = torch.stack(outs, dim=1)                           # [B,L,H,dv]
    return core.to(out_dtype), s


class ThinkerStepOV(nn.Module):
    def __init__(self, text_model, max_len=2048):
        super().__init__()
        self.m = text_model
        self.max_len = int(max_len)
        cfg = text_model.config
        self.full_idx = [i for i, l in enumerate(text_model.layers) if l.layer_type == 'full_attention']
        self.lin_idx = [i for i, l in enumerate(text_model.layers) if l.layer_type != 'full_attention']
        self.cfg = cfg

    # ---- names -------------------------------------------------------------
    def input_names(self):
        names = ['x', 'cos', 'sin', 'mask', 'valid', 'conv_idx']
        for i in self.full_idx:
            names += [f'past_k.{i}', f'past_v.{i}']
        for j in self.lin_idx:
            names += [f'conv.{j}', f'rec.{j}']
        return names

    def output_names(self):
        names = ['hidden']
        for i in self.full_idx:
            names += [f'new_k.{i}', f'new_v.{i}']
        for j in self.lin_idx:
            names += [f'conv_out.{j}', f'rec_out.{j}']
        return names

    def example_inputs(self, L, dtype=torch.float32):
        """Zero state, a valid causal mask for position 0, used for tracing and tests."""
        cfg, M = self.cfg, self.max_len
        D = cfg.hidden_size
        rot = self.m.rotary_emb
        pos = torch.arange(L)[None]
        cos, sin = rot(torch.zeros(1, L, D, dtype=dtype), pos)
        mask = torch.full((1, 1, L, M + L), float('-inf'))
        mask[0, 0, :, M:] = torch.triu(torch.full((L, L), float('-inf')), 1)
        K = self.m.layers[self.lin_idx[0]].linear_attn.conv_kernel_size if self.lin_idx else 4
        conv_idx = torch.arange(L, L + K - 1)            # all valid -> last K-1 columns of cat(conv, mixed)
        ins = [torch.randn(1, L, D, dtype=dtype) * 0.1, cos.to(dtype), sin.to(dtype), mask,
               torch.ones(L), conv_idx]
        for _ in self.full_idx:
            shape = (1, cfg.num_key_value_heads, M, cfg.head_dim)
            ins += [torch.zeros(shape, dtype=dtype), torch.zeros(shape, dtype=dtype)]
        for j in self.lin_idx:
            la = self.m.layers[j].linear_attn
            ins += [torch.zeros(1, la.conv_dim, la.conv_kernel_size - 1, dtype=dtype),
                    torch.zeros(1, la.num_v_heads, la.head_k_dim, la.head_v_dim, dtype=torch.float32)]
        return tuple(ins)

    # ---- layers ------------------------------------------------------------
    def _attn(self, layer, x, cos, sin, mask, past_k, past_v):
        a = layer.self_attn
        B, L, _ = x.shape
        hd = a.head_dim
        q, gate = torch.chunk(a.q_proj(x).view(B, L, -1, hd * 2), 2, dim=-1)
        gate = gate.reshape(B, L, -1)
        q = a.q_norm(q).transpose(1, 2)
        k = a.k_norm(a.k_proj(x).view(B, L, -1, hd)).transpose(1, 2)
        v = a.v_proj(x).view(B, L, -1, hd).transpose(1, 2)
        q, k = _qn.apply_rotary_pos_emb(q, k, cos, sin)
        keys = torch.cat([past_k.to(k.dtype), k], dim=2)        # [B,n_kv,M+L,hd]
        vals = torch.cat([past_v.to(v.dtype), v], dim=2)
        rep = q.shape[1] // keys.shape[1]
        if rep > 1:
            keys = keys.repeat_interleave(rep, dim=1)
            vals = vals.repeat_interleave(rep, dim=1)
        o = F.scaled_dot_product_attention(q, keys, vals, attn_mask=mask.to(q.dtype), scale=a.scaling)
        o = o.transpose(1, 2).reshape(B, L, -1) * torch.sigmoid(gate)
        return a.o_proj(o), k, v

    def _linear(self, la, x, valid, conv_idx, conv_state, rec_state):
        B, L, _ = x.shape
        mixed = la.in_proj_qkv(x).transpose(1, 2)                           # [B,C,L]
        full = torch.cat([conv_state.to(mixed.dtype), mixed], dim=-1)       # [B,C,K-1+L]
        conv_out = torch.index_select(full, 2, conv_idx)
        mixed = F.silu(F.conv1d(full, la.conv1d.weight, la.conv1d.bias, groups=la.conv_dim)).transpose(1, 2)
        z = la.in_proj_z(x).reshape(B, L, -1, la.head_v_dim)
        vmask = valid.view(1, L, 1)
        beta = la.in_proj_b(x).sigmoid() * vmask
        g = (-la.A_log.float().exp() * F.softplus(la.in_proj_a(x).float() + la.dt_bias)) * vmask
        q, k, v = torch.split(mixed, [la.key_dim, la.key_dim, la.value_dim], dim=-1)
        q = q.reshape(B, L, -1, la.head_k_dim)
        k = k.reshape(B, L, -1, la.head_k_dim)
        v = v.reshape(B, L, -1, la.head_v_dim)
        rep = la.num_v_heads // la.num_k_heads
        if rep > 1:
            q = q.repeat_interleave(rep, dim=2)
            k = k.repeat_interleave(rep, dim=2)
        core, state = recurrent_delta_rule(q, k, v, g, beta, rec_state)
        core = la.norm(core.reshape(-1, la.head_v_dim), z.reshape(-1, la.head_v_dim))
        return la.out_proj(core.reshape(B, L, -1)), conv_out, state

    def forward(self, x, cos, sin, mask, valid, conv_idx, *state):
        nf = len(self.full_idx)
        kv = {i: (state[2 * n], state[2 * n + 1]) for n, i in enumerate(self.full_idx)}
        lin = {j: (state[2 * nf + 2 * n], state[2 * nf + 2 * n + 1]) for n, j in enumerate(self.lin_idx)}
        new_kv, new_lin = {}, {}
        h = x
        for i, layer in enumerate(self.m.layers):
            r = h
            y = layer.input_layernorm(h)
            if layer.layer_type == 'full_attention':
                y, k, v = self._attn(layer, y, cos, sin, mask, *kv[i])
                new_kv[i] = (k, v)
            else:
                y, c, s = self._linear(layer.linear_attn, y, valid, conv_idx, *lin[i])
                new_lin[i] = (c, s)
            h = r + y
            h = h + layer.mlp(layer.post_attention_layernorm(h))
        outs = [self.m.norm(h)]
        for i in self.full_idx:
            outs += list(new_kv[i])
        for j in self.lin_idx:
            outs += list(new_lin[j])
        return tuple(outs)


class LmHeadOV(nn.Module):
    """lm_head on the last position only (upstream ThinkerRunner uses h[:, -1])."""

    def __init__(self, lm_head):
        super().__init__()
        self.lm_head = lm_head

    def forward(self, hidden):          # [1, D] -> [1, V]
        return self.lm_head(hidden)
