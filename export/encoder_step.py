"""Static-shape, stateful-ready Voxtral streaming encoder step for OpenVINO export (LIV-007).

Mirrors upstream `model/base_model.py::VoxtralAudioBackend.encode_audio_chunk` (+ `SI.audio_proj` when given):
  mel chunk -> causal conv stem (conv1 k3 s1, conv2 k3 s2, GELU) -> N encoder layers (RoPE, sliding-window causal
  attention) -> RMSNorm -> adapter (concat `downsample` frames, MLP) -> [audio_proj] -> embeddings.

Upstream cross-chunk state (VoxtralStreamCache) is made explicit:
  * conv padding caches: last `left_pad` input columns of each causal conv (conv1: mel, conv2: conv1 output);
  * attention KV: the last `window - 1` encoder frames of every layer (sliding_window=750 in the checkpoint).
    Here it is a ring of W = window - 1 slots + 1 trash slot (index W) for end-padded frames.  Keys are stored
    already rotated (like upstream); RoPE cos/sin and the sliding-window mask come in from the host
    (runtime/ov_encoder.py), so positions never enter the graph.
The graph writes the new K/V into the ring at `slots` (after attention, which reads the old ring + the new keys
separately) and returns the full buffers, so export can turn every state into ReadValue/Assign.

Inputs  (contract with runtime/ov_encoder.py):
    mel [1,n_mel,T], cos/sin [1,Tq,hd], mask [1,1,Tq,S+Tq] additive, slots [Tq] int64,
    idx1 [lp1] int64, idx2 [lp2] int64 (conv tail columns = last valid columns),
    conv1 [1,n_mel,lp1], conv2 [1,D,lp2], past_k.{i}/past_v.{i} [1,Hkv,S,hd]       (S = W + 1)
Outputs:
    emb [1,Tq/downsample,Dout], conv1_out, conv2_out, kv_k.{i}, kv_v.{i}
"""
import torch
import torch.nn.functional as F
from torch import nn


def _rotate_half(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def conv_left_pad(conv):
    return (conv.kernel_size[0] - 1) * conv.dilation[0] + 1 - conv.stride[0]


class EncoderStepOV(nn.Module):
    def __init__(self, encoder, adapter, audio_proj=None, chunk_mel=192, downsample=4):
        super().__init__()
        self.enc, self.adapter, self.proj = encoder, adapter, audio_proj
        cfg = encoder.config
        self.cfg = cfg
        if cfg.sliding_window is None or int(cfg.sliding_window) < 2:
            raise ValueError('static encoder export needs a bounded sliding_window')
        self.window = int(cfg.sliding_window)
        self.W = self.window - 1
        self.S = self.W + 1
        self.down = int(downsample)
        c1, c2 = encoder.embedder.conv1, encoder.embedder.conv2
        self.lp1, self.lp2 = conv_left_pad(c1), conv_left_pad(c2)
        self.stride = int(c1.stride[0]) * int(c2.stride[0])
        self.chunk_mel = int(chunk_mel)
        if self.chunk_mel % (self.stride * self.down):
            raise ValueError(f'chunk_mel={chunk_mel} must be a multiple of {self.stride * self.down}')
        self.Tq = self.chunk_mel // self.stride
        if self.Tq >= self.window:
            raise ValueError(f'chunk of {self.Tq} frames must be shorter than the sliding window {self.window}')
        self.n_layers = len(encoder.layers)

    # ---- names -------------------------------------------------------------
    def input_names(self):
        n = ['mel', 'cos', 'sin', 'mask', 'slots', 'idx1', 'idx2', 'conv1', 'conv2']
        for i in range(self.n_layers):
            n += [f'past_k.{i}', f'past_v.{i}']
        return n

    def output_names(self):
        n = ['emb', 'conv1_out', 'conv2_out']
        for i in range(self.n_layers):
            n += [f'kv_k.{i}', f'kv_v.{i}']
        return n

    def state_pairs(self):
        d = {'conv1': 'conv1_out', 'conv2': 'conv2_out'}
        for i in range(self.n_layers):
            d[f'past_k.{i}'], d[f'past_v.{i}'] = f'kv_k.{i}', f'kv_v.{i}'
        return d

    def out_dim(self):
        return (self.proj.mlp[-1].out_features if self.proj is not None
                else self.adapter.linear_2.out_features)

    def example_inputs(self):
        cfg, Tq, S = self.cfg, self.Tq, self.S
        hd = cfg.head_dim
        pos = torch.arange(Tq, dtype=torch.float32)
        freqs = pos[:, None] * self.enc.rotary_emb.inv_freq.float()[None]
        emb = torch.cat([freqs, freqs], -1)[None]
        mask = torch.full((1, 1, Tq, S + Tq), float('-inf'))
        mask[0, 0, :, S:] = torch.triu(torch.full((Tq, Tq), float('-inf')), 1)
        ins = [torch.randn(1, cfg.num_mel_bins, self.chunk_mel) * 0.5, emb.cos(), emb.sin(), mask,
               torch.arange(Tq, dtype=torch.int64),
               torch.arange(self.chunk_mel, self.chunk_mel + self.lp1, dtype=torch.int64),
               torch.arange(self.chunk_mel, self.chunk_mel + self.lp2, dtype=torch.int64),
               torch.zeros(1, cfg.num_mel_bins, self.lp1), torch.zeros(1, cfg.hidden_size, self.lp2)]
        for _ in range(self.n_layers):
            shp = (1, cfg.num_key_value_heads, S, hd)
            ins += [torch.zeros(shp), torch.zeros(shp)]
        return tuple(ins)

    # ---- pieces ------------------------------------------------------------
    @staticmethod
    def _conv(conv, x, state, idx):
        full = torch.cat([state.to(x.dtype), x], dim=-1)
        tail = torch.index_select(full, 2, idx)
        y = F.conv1d(full, conv.weight, conv.bias, stride=conv.stride, dilation=conv.dilation)
        return y, tail

    def _attn(self, a, x, cos, sin, mask, slots, pk, pv):
        B, L, _ = x.shape
        hd = a.head_dim
        q = a.q_proj(x).view(B, L, -1, hd).transpose(1, 2)
        k = a.k_proj(x).view(B, L, -1, hd).transpose(1, 2)
        v = a.v_proj(x).view(B, L, -1, hd).transpose(1, 2)
        c, s = cos.unsqueeze(1), sin.unsqueeze(1)
        q = q * c + _rotate_half(q) * s
        k = k * c + _rotate_half(k) * s
        Hq, Hkv, S = q.shape[1], k.shape[1], pk.shape[2]
        rep = Hq // Hkv
        qg = q.reshape(B, Hkv, rep * L, hd)
        sp = torch.matmul(qg, pk.transpose(-1, -2)).view(B, Hkv, rep, L, S)
        sn = torch.matmul(qg, k.transpose(-1, -2)).view(B, Hkv, rep, L, L)
        sc = torch.cat([sp, sn], dim=-1) * a.scaling + mask.view(1, 1, 1, L, S + L)
        p = torch.softmax(sc, dim=-1)
        o = (torch.matmul(p[..., :S].reshape(B, Hkv, rep * L, S), pv)
             + torch.matmul(p[..., S:].reshape(B, Hkv, rep * L, L), v))
        o = o.view(B, Hkv, rep, L, hd).reshape(B, Hq, L, hd).transpose(1, 2).reshape(B, L, -1)
        idx = slots.view(1, 1, -1, 1).expand(1, Hkv, L, hd)
        return a.o_proj(o), pk.scatter(2, idx, k), pv.scatter(2, idx, v)

    def forward(self, mel, cos, sin, mask, slots, idx1, idx2, conv1, conv2, *kv):
        emb_mod = self.enc.embedder
        x, t1 = self._conv(emb_mod.conv1, mel, conv1, idx1)
        x = F.gelu(x)
        x, t2 = self._conv(emb_mod.conv2, x, conv2, idx2)
        h = F.gelu(x).permute(0, 2, 1)                                     # [1,Tq,D]
        outs_kv = []
        for i, layer in enumerate(self.enc.layers):
            r = h
            y, k2, v2 = self._attn(layer.self_attn, layer.self_attn_layer_norm(h), cos, sin, mask, slots,
                                   kv[2 * i], kv[2 * i + 1])
            h = r + y
            h = h + layer.mlp(layer.final_layer_norm(h))
            outs_kv += [k2, v2]
        h = self.enc.norm(h)
        B, T, D = h.shape
        a = self.adapter(h.reshape(B, T // self.down, D * self.down))
        if self.proj is not None:
            a = self.proj(a)
        return (a, t1, t2, *outs_kv)
