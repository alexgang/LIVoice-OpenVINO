"""CosyVoice3 Flow (CausalMaskedDiffWithDiT) pieces for OpenVINO export (LIV-009).

Upstream call chain (model/third_party/cosyvoice/flow/flow.py::CausalMaskedDiffWithDiT.inference ->
flow_matching.py::CausalConditionalCFM.forward -> ConditionalCFM.solve_euler -> DiT.forward):

  FlowPreOV   = everything in flow.inference before the decoder:  token embedding (x pad mask), the
                PreLookaheadLayer (finalize: zero right pad; streaming: the last pre_lookahead_len tokens are the
                look-ahead context), repeat_interleave(token_mel_ratio) -> mu, and the speaker x-vector projection
                (F.normalize + spk_embed_affine_layer).  One graph for both modes: the host appends
                pre_lookahead_len tokens with valid=0 in finalize mode (= upstream's zero padding), so
                out length = token_mel_ratio * (M - pre_lookahead_len) either way.  Token length M is dynamic
                (small graph, default device CPU).
  DiTStepOV   = ONE estimator call of the Euler loop = DiT.forward on the CFG batch of 2 (cond / uncond).  The ODE
                loop, the cosine t-schedule, the fixed noise table and the CFG combination stay on the host
                (runtime/ov_flow.py), exactly as solve_euler.  Differences to DiT.forward, all exact:
                  * attention mask comes from the host as an additive bias [1,1,T,T] (0 / -inf), built with
                    upstream's add_optional_chunk_mask semantics (streaming: static_chunk_size chunk mask; else
                    full) -> the `streaming` flag is not baked into the graph;
                  * RoPE cos/sin come from the host (x_transformers RotaryEmbedding: interleaved pairs, applied to
                    the first dim_head channels of the projected q/k, like upstream's apply_rotary_pos_emb);
                  * AttnProcessor's output masked_fill with the last mask row is a no-op for an all-valid mask
                    (upstream decodes batch 1 without padding) and is dropped;
                  * T is dynamic in the IR; the runtime compiles static buckets and END-pads: every op is
                    per-position, the conv position embedding is causal (left pad) and padded keys are masked, so
                    the valid positions are unchanged.
"""
import torch
import torch.nn.functional as F
from torch import nn


class FlowPreOV(nn.Module):
    def __init__(self, flow):
        super().__init__()
        self.emb = flow.input_embedding
        self.pre = flow.pre_lookahead_layer
        self.spk = flow.spk_embed_affine_layer
        self.la = int(flow.pre_lookahead_len)
        self.ratio = int(flow.token_mel_ratio)
        if int(self.pre.pre_lookahead_len) != self.la:
            raise ValueError('flow.pre_lookahead_len != pre_lookahead_layer.pre_lookahead_len')

    @staticmethod
    def input_names():
        return ['tokens', 'valid', 'embedding']

    @staticmethod
    def output_names():
        return ['mu', 'spks']

    def example_inputs(self, M=24):
        return (torch.randint(0, self.emb.num_embeddings, (1, M), dtype=torch.int64), torch.ones(1, M),
                torch.randn(1, self.spk.in_features))

    def forward(self, tokens, valid, embedding):
        e = self.emb(torch.clamp(tokens, min=0)) * valid.unsqueeze(-1)          # [1, M, C]
        y = F.leaky_relu(self.pre.conv1(e.transpose(1, 2)))                    # [1, Cc, M - la]
        y = self.pre.conv2(F.pad(y, (self.pre.conv2.kernel_size[0] - 1, 0)))     # causal
        h = y.transpose(1, 2) + e[:, :e.shape[1] - self.la]                    # residual on the non-context part
        h = h.unsqueeze(2).expand(-1, -1, self.ratio, -1).reshape(1, -1, h.shape[-1])   # repeat_interleave
        spks = self.spk(F.normalize(embedding, dim=1))
        return h.transpose(1, 2), spks


def rotate_half_interleaved(x):
    """x_transformers.rotate_half: pairs (x0, x1) -> (-x1, x0)."""
    x = x.reshape(*x.shape[:-1], -1, 2)
    return torch.stack((-x[..., 1], x[..., 0]), dim=-1).flatten(-2)


class DiTStepOV(nn.Module):
    def __init__(self, dit):
        super().__init__()
        self.d = dit
        blk = dit.transformer_blocks[0].attn
        self.heads = int(blk.heads)
        self.inner = int(blk.inner_dim)
        self.dim_head = self.inner // self.heads
        self.rot_dim = int(dit.rotary_embed.inv_freq.numel() * 2)
        self.mel_dim = int(dit.proj_out.out_features)

    @staticmethod
    def input_names():
        return ['x', 'mu', 't', 'spks', 'cond', 'cos', 'sin', 'bias']

    @staticmethod
    def output_names():
        return ['dphi']

    def example_inputs(self, T=100):
        n = self.mel_dim
        spk_dim = self.d.input_embed.spk_dim
        bias = torch.zeros(1, 1, T, T)
        return (torch.randn(2, n, T), torch.randn(2, n, T), torch.rand(2), torch.randn(2, spk_dim),
                torch.randn(2, n, T), torch.ones(1, T, self.rot_dim), torch.zeros(1, T, self.rot_dim), bias)

    def _rope(self, q, cos, sin):
        r = self.rot_dim
        qr = q[..., :r]
        return torch.cat((qr * cos + rotate_half_interleaved(qr) * sin, q[..., r:]), dim=-1)

    def _attn(self, a, x, cos, sin, bias):
        B, T, _ = x.shape
        q = self._rope(a.to_q(x), cos, sin).view(B, T, self.heads, self.dim_head).transpose(1, 2)
        k = self._rope(a.to_k(x), cos, sin).view(B, T, self.heads, self.dim_head).transpose(1, 2)
        v = a.to_v(x).view(B, T, self.heads, self.dim_head).transpose(1, 2)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype))
        return a.to_out[0](o.transpose(1, 2).reshape(B, T, self.inner))

    def forward(self, x, mu, t, spks, cond, cos, sin, bias):
        d = self.d
        x, mu, cond = x.transpose(1, 2), mu.transpose(1, 2), cond.transpose(1, 2)
        temb = d.time_embed(t)
        ie = d.input_embed
        parts = [x, cond, mu]
        if ie.spk_dim > 0:
            parts.append(spks.unsqueeze(1).expand(-1, x.shape[1], -1))
        h = ie.proj(torch.cat(parts, dim=-1))
        h = ie.conv_pos_embed(h) + h
        residual = h
        for blk in d.transformer_blocks:
            norm, gate_msa, shift_mlp, scale_mlp, gate_mlp = blk.attn_norm(h, emb=temb)
            h = h + gate_msa.unsqueeze(1) * self._attn(blk.attn, norm, cos, sin, bias)
            ffn = blk.ff_norm(h) * (1 + scale_mlp[:, None]) + shift_mlp[:, None]
            h = h + gate_mlp.unsqueeze(1) * blk.ff(ffn)
        if d.long_skip_connection is not None:
            h = d.long_skip_connection(torch.cat((h, residual), dim=-1))
        h = d.norm_out(h, temb)
        return d.proj_out(h).transpose(1, 2)
