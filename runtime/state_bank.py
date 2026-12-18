"""CPU-side state of one Thinker sequence for the stateless OV step graphs (LIV-003).

Holds: KV ring buffers for full-attention layers, conv tails + recurrent states for linear layers,
and the absolute time stored in every ring slot. Builds the per-step inputs (RoPE, additive mask,
valid, conv_idx) and writes the step outputs back. Semantics match upstream Qwen3_5StaticRunner:
a query at absolute time q sees exactly the keys with time in (q - M, q].
"""
import numpy as np

NEG = np.float32(-np.inf)


class StateBank:
    def __init__(self, meta, kv_dtype=np.float32, conv_dtype=np.float32, ring=True):
        self.meta = meta
        self.M = int(meta['max_len'])
        self.ring = ring
        self.full_idx = list(meta['full_idx'])
        self.lin_idx = list(meta['lin_idx'])
        self.inv_freq = np.asarray(meta['inv_freq'], dtype=np.float32)
        self.rope_scale = float(meta.get('attention_scaling', 1.0))
        self.K1 = int(meta['conv_kernel']) - 1
        nkv, hd = int(meta['num_key_value_heads']), int(meta['head_dim'])
        self.k = {i: np.zeros((1, nkv, self.M, hd), dtype=kv_dtype) for i in self.full_idx}
        self.v = {i: np.zeros((1, nkv, self.M, hd), dtype=kv_dtype) for i in self.full_idx}
        C, H, dk, dv = (int(meta[x]) for x in ('conv_dim', 'lin_v_heads', 'lin_k_dim', 'lin_v_dim'))
        self.conv = {j: np.zeros((1, C, self.K1), dtype=conv_dtype) for j in self.lin_idx}
        self.rec = {j: np.zeros((1, H, dk, dv), dtype=np.float32) for j in self.lin_idx}
        self.slot_time = np.full(self.M, -1, dtype=np.int64)
        self.pos = 0

    def reset(self):
        for d in (self.k, self.v, self.conv, self.rec):
            for a in d.values():
                a.fill(0)
        self.slot_time.fill(-1)
        self.pos = 0

    # ------------------------------------------------------------------ inputs
    def rope(self, cpos):
        freqs = cpos[:, None].astype(np.float32) * self.inv_freq[None]
        emb = np.concatenate([freqs, freqs], axis=-1)
        return (np.cos(emb) * self.rope_scale)[None], (np.sin(emb) * self.rope_scale)[None]

    def step_inputs(self, L, n_valid):
        """Inputs (except x) for a step of static length L carrying n_valid real tokens (end-padded)."""
        if not 0 < n_valid <= L:
            raise ValueError(f'n_valid={n_valid} L={L}')
        if not self.ring and self.pos + n_valid > self.M:
            raise RuntimeError(f'thinker sequence exceeds cache ({self.pos}+{n_valid}>{self.M})')
        cpos = self.pos + np.arange(L, dtype=np.int64)
        cos, sin = self.rope(cpos)
        st = self.slot_time
        past_ok = (st[None, :] >= 0) & (st[None, :] > cpos[:, None] - self.M)       # [L,M]
        new_ok = np.tril(np.ones((L, L), dtype=bool))                                # causal among new
        ok = np.concatenate([past_ok, new_ok], axis=1)
        mask = np.where(ok, np.float32(0), NEG)[None, None]
        valid = (np.arange(L) < n_valid).astype(np.float32)
        conv_idx = np.arange(n_valid, n_valid + self.K1, dtype=np.int64)            # last K-1 valid cols
        return dict(cos=cos, sin=sin, mask=mask, valid=valid, conv_idx=conv_idx)

    def state_inputs(self):
        d = {}
        for i in self.full_idx:
            d[f'past_k.{i}'] = self.k[i]
            d[f'past_v.{i}'] = self.v[i]
        for j in self.lin_idx:
            d[f'conv.{j}'] = self.conv[j]
            d[f'rec.{j}'] = self.rec[j]
        return d

    # ------------------------------------------------------------------ outputs
    def commit(self, outs, n_valid):
        """outs: name -> np.ndarray from the step graph."""
        slots = (self.pos + np.arange(n_valid)) % self.M
        for i in self.full_idx:
            self.k[i][:, :, slots] = outs[f'new_k.{i}'][:, :, :n_valid]
            self.v[i][:, :, slots] = outs[f'new_v.{i}'][:, :, :n_valid]
        for j in self.lin_idx:
            self.conv[j][...] = outs[f'conv_out.{j}']
            self.rec[j][...] = outs[f'rec_out.{j}']
        self.slot_time[slots] = self.pos + np.arange(n_valid)
        self.pos += n_valid


class SlotBank(StateBank):
    """Host bookkeeping for STATEFUL graphs (LIV-005): no state arrays (they live in the device's
    ReadValue/Assign variables), only positions / slot times.  KV buffers have M+1 slots; slot M is the trash
    slot that end-padded tokens are scattered into (always masked)."""

    def __init__(self, meta, ring=True):           # noqa: D401  (no super().__init__: no big arrays)
        self.meta = meta
        self.M = int(meta['max_len'])
        self.ring = ring
        self.full_idx = list(meta['full_idx'])
        self.lin_idx = list(meta['lin_idx'])
        self.inv_freq = np.asarray(meta['inv_freq'], dtype=np.float32)
        self.rope_scale = float(meta.get('attention_scaling', 1.0))
        self.K1 = int(meta['conv_kernel']) - 1
        self.k = self.v = self.conv = self.rec = {}
        self.slot_time = np.full(self.M, -1, dtype=np.int64)
        self.pos = 0

    def step_inputs(self, L, n_valid):
        d = super().step_inputs(L, n_valid)
        m = d['mask']                                                       # [1,1,L,M+L]
        trash = np.full((1, 1, L, 1), NEG, dtype=np.float32)
        d['mask'] = np.concatenate([m[..., :self.M], trash, m[..., self.M:]], axis=-1)
        slots = np.full(L, self.M, dtype=np.int64)
        slots[:n_valid] = (self.pos + np.arange(n_valid)) % self.M
        d['slots'] = slots
        return d

    def state_inputs(self):
        return {}

    def commit(self, outs, n_valid):
        slots = (self.pos + np.arange(n_valid)) % self.M
        self.slot_time[slots] = self.pos + np.arange(n_valid)
        self.pos += n_valid
