"""OVVoxtralEncoder: drop-in for the Voxtral audio tower chunk forward (+ SI.audio_proj) on OpenVINO (LIV-007).

Upstream path replaced: `SI.encode_audio_chunk(chunk_mel, cache)` = `VoxtralAudioBackend.encode_audio_chunk`
(mel remainder bookkeeping, conv padding caches, sliding-window KV) followed by `audio_proj`.

The IR (export/export_encoder.py) is one static chunk of `chunk_mel` mel frames, stateful: conv tails and the
KV ring live in ReadValue/Assign variables of the infer request.  The host only keeps positions:
  * RoPE cos/sin per frame (float64 angles -> no precision drift on long streams; upstream re-bases its float32
    positions at VOXTRAL_REBASE_AT for the same reason, which is therefore not needed here);
  * slot time of every ring slot -> additive sliding-window mask (query q sees keys t with q - t < window);
  * shorter pieces (stream end, `chunk_ms_after_write`) run end-padded: padded frames write the trash slot and
    the conv tails are taken from the last valid columns, so the state equals upstream's exactly.

API
    enc = OVVoxtralEncoder(ir_dir, device='NPU')
    enc.reset(); emb = enc(mel_chunk)            # mel [n_mel,t] / [1,n_mel,t] -> torch [1, n, Dout]
    feats, cache = enc.encode_audio_chunk(chunk_mel, cache)   # same contract as SI.encode_audio_chunk;
        # each cache object (VoxtralStreamCache or None -> new) gets its own infer request / stream state
"""
import json
import logging
import os
import time
from types import SimpleNamespace

import numpy as np
import torch

log = logging.getLogger('livoice_ov.encoder')
NEG = np.float32(-np.inf)
MEL_PER_FRAME = 8            # upstream MEL_FRAMES_PER_ADAPTER_FRAME (conv stride 2 x downsample 4)


def load_meta(ir_dir):
    with open(os.path.join(ir_dir, 'encoder_meta.json'), encoding='utf-8') as f:
        return json.load(f)


def compile_encoder(ir_dir, device='NPU', config=None, core=None, cache_dir=None):
    import openvino as ov
    core = core or ov.Core()
    meta = load_meta(ir_dir)
    cfg = dict(config or {})
    if cache_dir:
        cfg.setdefault('CACHE_DIR', cache_dir)
    t0 = time.perf_counter()
    model = core.compile_model(os.path.join(ir_dir, 'encoder.xml'), device, cfg)
    sec = round(time.perf_counter() - t0, 2)
    log.info('encoder compiled on %s in %.1fs', device, sec)
    return {'meta': meta, 'model': model, 'compile_sec': sec, 'device': device}


class EncoderSlots:
    """Host bookkeeping of one stream: positions and ring slot times (no big arrays)."""

    def __init__(self, meta):
        self.meta = meta
        self.W = int(meta['ring_slots'])
        self.window = int(meta['window'])
        self.Tq = int(meta['enc_frames'])
        self.T = int(meta['chunk_mel'])
        self.stride = int(meta['conv_stride'])
        self.lp1, self.lp2 = int(meta['left_pad'][0]), int(meta['left_pad'][1])
        self.inv_freq = np.asarray(meta['inv_freq'], dtype=np.float64)
        self.reset()

    def reset(self):
        self.slot_time = np.full(self.W, -1, dtype=np.int64)
        self.pos = 0

    def rope(self, cpos):
        ang = cpos[:, None].astype(np.float64) * self.inv_freq[None]
        ang = np.concatenate([ang, ang], axis=-1)
        return np.cos(ang).astype(np.float32)[None], np.sin(ang).astype(np.float32)[None]

    def step_inputs(self, nv_mel):
        """Inputs (except mel) for one static chunk carrying nv_mel valid mel frames (end-padded)."""
        if nv_mel <= 0 or nv_mel > self.T or nv_mel % self.stride:
            raise ValueError(f'nv_mel={nv_mel} (chunk {self.T}, stride {self.stride})')
        nv, Tq, W = nv_mel // self.stride, self.Tq, self.W
        cpos = self.pos + np.arange(Tq, dtype=np.int64)
        cos, sin = self.rope(cpos)
        st = self.slot_time
        past_ok = (st[None, :] >= 0) & (cpos[:, None] - st[None, :] < self.window)        # [Tq,W]
        new_ok = np.tril(np.ones((Tq, Tq), dtype=bool))
        ok = np.concatenate([past_ok, np.zeros((Tq, 1), dtype=bool), new_ok], axis=1)      # trash slot W masked
        slots = np.full(Tq, W, dtype=np.int64)
        slots[:nv] = (self.pos + np.arange(nv)) % W
        return dict(cos=cos, sin=sin, mask=np.where(ok, np.float32(0), NEG)[None, None], slots=slots,
                    idx1=np.arange(nv_mel, nv_mel + self.lp1, dtype=np.int64),
                    idx2=np.arange(nv_mel, nv_mel + self.lp2, dtype=np.int64))

    def commit(self, nv_mel):
        nv = nv_mel // self.stride
        slots = (self.pos + np.arange(nv)) % self.W
        self.slot_time[slots] = self.pos + np.arange(nv)
        self.pos += nv


class _Stream:
    def __init__(self, compiled):
        self.req = compiled['model'].create_infer_request()
        self.bank = EncoderSlots(compiled['meta'])
        self.remainder = None
        self.req.reset_state()

    def reset(self):
        self.req.reset_state()
        self.bank.reset()
        self.remainder = None


class OVVoxtralEncoder:
    def __init__(self, ir_dir=None, device='NPU', chunk_ms=None, core=None, compiled=None, config=None,
                 cache_dir=None):
        self.compiled = compiled or compile_encoder(ir_dir, device, config, core, cache_dir)
        self.meta = self.compiled['meta']
        if chunk_ms is not None and int(chunk_ms) != int(self.meta['chunk_ms']):
            raise ValueError(f'IR was exported for chunk_ms={self.meta["chunk_ms"]}, asked {chunk_ms}')
        self.chunk_ms = int(self.meta['chunk_ms'])
        self.T = int(self.meta['chunk_mel'])
        self.n_mel = int(self.meta['num_mel_bins'])
        self.out_dim = int(self.meta['out_dim'])
        self.down = int(self.meta['downsample'])
        m = self.compiled['model']
        self.out_port = next(p for p in m.outputs if 'emb' in p.get_names())
        self.mel_dtype = next(p.get_element_type().to_dtype() for p in m.inputs if 'mel' in p.get_names())
        self.stream = _Stream(self.compiled)
        self.stats = dict(chunks=0, padded=0, sec=0.0)

    @property
    def pos(self):
        return self.stream.bank.pos

    def reset(self):
        self.stream.reset()

    def new_stream(self):
        return _Stream(self.compiled)

    # ---- one static step --------------------------------------------------------
    def _run(self, st, mel, nv_mel):
        """mel [n_mel, nv_mel] (nv_mel multiple of 8, <= T) -> np [nv_mel/8, Dout]."""
        if nv_mel < self.T:
            mel = np.concatenate([mel, np.zeros((self.n_mel, self.T - nv_mel), dtype=mel.dtype)], axis=1)
            self.stats['padded'] += 1
        feeds = st.bank.step_inputs(nv_mel)
        feeds['mel'] = mel[None].astype(self.mel_dtype, copy=False)
        t0 = time.perf_counter()
        st.req.infer(feeds)
        self.stats['sec'] += time.perf_counter() - t0
        self.stats['chunks'] += 1
        out = np.array(st.req.get_tensor(self.out_port).data[0, :nv_mel // MEL_PER_FRAME], dtype=np.float32)
        st.bank.commit(nv_mel)
        return out

    def _encode(self, st, mel):
        """Upstream encode_audio_chunk semantics: prepend the remainder, consume multiples of 8 mel frames."""
        if st.remainder is not None and st.remainder.shape[-1] > 0:
            mel = np.concatenate([st.remainder, mel], axis=-1)
            st.remainder = None
        t = mel.shape[-1]
        usable = (t // MEL_PER_FRAME) * MEL_PER_FRAME
        if usable < t:
            st.remainder = mel[:, usable:].copy()
        outs = []
        for s in range(0, usable, self.T):
            n = min(self.T, usable - s)
            outs.append(self._run(st, mel[:, s:s + n], n))
        if not outs:
            return np.zeros((0, self.out_dim), dtype=np.float32), usable
        return np.concatenate(outs, axis=0), usable

    @staticmethod
    def _mel_np(mel):
        if torch.is_tensor(mel):
            mel = mel.detach().to(torch.float32).cpu().numpy()
        mel = np.asarray(mel, dtype=np.float32)
        if mel.ndim == 3:
            if mel.shape[0] != 1:
                raise ValueError('batch size 1 only')
            mel = mel[0]
        return mel

    @torch.inference_mode()
    def __call__(self, mel_chunk):
        out, _ = self._encode(self.stream, self._mel_np(mel_chunk))
        return torch.from_numpy(out)[None]

    @torch.inference_mode()
    def encode_audio_chunk(self, chunk_mel, cache=None):
        """Same contract as upstream SI.encode_audio_chunk: returns ((1, n, Dout), cache)."""
        if cache is None:
            try:
                from model.base_model import VoxtralStreamCache
                cache = VoxtralStreamCache()
            except Exception:                                  # noqa: BLE001
                cache = SimpleNamespace(mel_remainder=None, n_mel_seen=0, n_frames_out=0)
        st = getattr(cache, '_ov_stream', None)
        if st is None:
            st = self.new_stream()
            cache._ov_stream = st
        elif (getattr(cache, 'n_mel_seen', 0) == 0 and getattr(cache, 'mel_remainder', None) is None
              and (st.bank.pos > 0 or st.remainder is not None)):
            st.reset()                     # VoxtralStreamCache.reset() re-runs __init__ but keeps our attribute
        if chunk_mel is None:
            return None, cache
        dtype = chunk_mel.dtype if torch.is_tensor(chunk_mel) else torch.float32
        if chunk_mel.numel() == 0:
            return torch.zeros(1, 0, self.out_dim, dtype=dtype), cache
        out, usable = self._encode(st, self._mel_np(chunk_mel))
        cache.mel_remainder = (torch.from_numpy(st.remainder)[None] if st.remainder is not None else None)
        cache.n_mel_seen = getattr(cache, 'n_mel_seen', 0) + usable
        cache.n_frames_out = getattr(cache, 'n_frames_out', 0) + out.shape[0]
        return torch.from_numpy(out)[None].to(dtype), cache
