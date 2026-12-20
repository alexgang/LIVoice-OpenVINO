"""OVFlow: drop-in for upstream CosyVoice3 `CausalMaskedDiffWithDiT` (model_si.speech_decoder[0]) on OpenVINO
(LIV-009).

What upstream touches on the flow object, and what OVFlow provides:
  * `flow.inference(token, token_len, prompt_token, prompt_token_len, prompt_feat, prompt_feat_len, embedding,
    streaming, finalize) -> (mel [1,80,T] float32, None)` -- same signature (SI._flow_infer inspects the
    parameter names `streaming` / `finalize`), same semantics: prompt tokens concatenated in front, mel of the
    prompt cut off, every call recomputes the whole history (`_stream_decode_speech_impl` / SlidingSpeechDecoder
    slice the new part themselves).
  * `flow.decoder` = OVCausalCFM (nn.Module): `forward(mu, mask, n_timesteps, temperature, spks, cond,
    streaming)` = CausalConditionalCFM.forward + ConditionalCFM.solve_euler on the host (fixed noise table,
    cosine t-schedule, CFG batch of 2, (1+r)*cond - r*uncond, Euler update in fp32) -- SI._set_ode_steps
    replaces `decoder.forward` on the instance exactly like on upstream; SlidingSpeechDecoder reads / swaps
    `decoder.rand_noise`.
  * `flow.decoder.estimator` = OVFlowEstimator (nn.Module, so ConditionalCFM.forward_estimator takes the
    module path): `forward(x, mask, mu, t, spks, cond, streaming=False)` = DiT.forward signature.  It can also be
    plugged into an upstream torch flow (`flow.decoder.estimator = OVFlowEstimator(...)`).
  * `token_mel_ratio`, `pre_lookahead_len`, `output_size`, `next(flow.parameters()).device` (a 1-element dummy
    parameter: cpu).
No torch flow weights are needed at run time (embedding / pre-lookahead / x-vector projection are in flow_pre.xml).

Static buckets: the estimator graph has a dynamic T; `buckets=(...)` compiles one static reshape per bucket
(lazily for lengths above the largest: rounded up to a multiple of `bucket_step`, logged), end-padding inside a
bucket is exact (see export/flow_step.py).  `buckets='dyn'` compiles the dynamic graph once instead.
LIV-015: `lazy=True` (or buckets='lazy' / ['lazy', 600, 800], runtime/buckets.py) compiles a candidate bucket only on
its first use (all 6 Flow fp16 buckets cost 5.1 GB on A vs 0.9 GB for T800 alone); `bucket_report()` lists what was
actually compiled.
"""
import json
import logging
import math
import os
import time

import numpy as np
import torch
from torch import nn

log = logging.getLogger('livoice_ov.flow')
NEG = np.float32(-np.inf)


def load_meta(ir_dir):
    with open(os.path.join(ir_dir, 'flow_meta.json'), encoding='utf-8') as f:
        return json.load(f)


def default_config(device, precision=None):
    cfg = {'PERFORMANCE_HINT': 'LATENCY'}
    if device == 'CPU':
        cfg['INFERENCE_PRECISION_HINT'] = 'f32'
    if precision:
        cfg['INFERENCE_PRECISION_HINT'] = precision
    return cfg


def chunk_bias(T, Tb, chunk, streaming, valid=None):
    """Additive attention bias [1,1,Tb,Tb] with upstream add_optional_chunk_mask semantics:
    key j visible from query i iff valid[j] and (not streaming or j < (i // chunk + 1) * chunk); rows with nothing
    visible are set all-visible (upstream: 'force set to true').  Positions >= T are padding (invalid keys)."""
    v = np.zeros(Tb, dtype=bool)
    v[:T] = True if valid is None else np.asarray(valid, dtype=bool)[:T]
    if streaming and chunk > 0:
        q = np.arange(Tb)[:, None]
        k = np.arange(Tb)[None]
        ok = (k < (q // chunk + 1) * chunk) & v[None]
    else:
        ok = np.broadcast_to(v[None], (Tb, Tb)).copy()
    empty = ~ok.any(axis=1)
    if empty.any():
        ok[empty] = True
    return np.where(ok, np.float32(0), NEG)[None, None]


class OVFlowEstimator(nn.Module):
    def __init__(self, ir_dir, device='GPU.0', buckets=None, config=None, core=None, bucket_step=200,
                 precision=None, lazy=False):
        super().__init__()
        import openvino as ov
        from runtime.buckets import parse_buckets
        if isinstance(buckets, str) or (buckets is not None and any(str(b).lower() == 'lazy' for b in buckets)):
            buckets, lz = parse_buckets(buckets)
            lazy = lazy or lz
        self.core = core or ov.Core()
        self.ir_dir = ir_dir
        self.meta = load_meta(ir_dir)
        self.device = device
        self.cfg = dict(config) if config is not None else default_config(device, precision)
        if precision and config is not None:
            self.cfg['INFERENCE_PRECISION_HINT'] = precision
        self.model = self.core.read_model(os.path.join(ir_dir, 'flow_dit.xml'))
        self.dyn = buckets == 'dyn'
        self.buckets = [] if self.dyn else sorted(int(b) for b in (buckets or self.meta.get('buckets') or [200]))
        self.lazy = bool(lazy) and not self.dyn
        self.bucket_step = int(bucket_step)
        self.chunk = int(self.meta['static_chunk_size'])
        inv = np.asarray(self.meta['inv_freq'], dtype=np.float32) / float(self.meta.get('interpolation_factor', 1.0))
        self.inv_freq = inv
        self.compiled, self.requests, self.compile_sec = {}, {}, {}
        self._rope_cache, self._bias_cache = {}, {}
        self.stats = dict(calls=0, sec=0.0, by_bucket={}, lazy_compiles=0, on_demand_compiles=0)
        if self.dyn:
            self._compile('dyn')
        elif not self.lazy:
            for b in self.buckets:
                self._compile(b)

    # ---------------------------------------------------------------- compile
    def _compile(self, key):
        import openvino as ov
        t0 = time.perf_counter()
        if key == 'dyn':
            cm = self.core.compile_model(self.model, self.device, self.cfg)
        else:
            n, r = self.meta['mel_dim'], self.meta['rot_dim']
            self.model.reshape({'x': ov.PartialShape([2, n, key]), 'mu': ov.PartialShape([2, n, key]),
                                'cond': ov.PartialShape([2, n, key]), 'cos': ov.PartialShape([1, key, r]),
                                'sin': ov.PartialShape([1, key, r]), 'bias': ov.PartialShape([1, 1, key, key])})
            cm = self.core.compile_model(self.model, self.device, self.cfg)
        self.compiled[key] = cm
        self.requests[key] = cm.create_infer_request()
        self.compile_sec[key] = round(time.perf_counter() - t0, 2)
        log.info('flow dit %s compiled on %s in %.1fs', key, self.device, self.compile_sec[key])

    def bucket_for(self, T):
        if self.dyn:
            return 'dyn'
        for b in self.buckets:
            if T <= b:
                if b not in self.compiled:                       # lazy: first use of this candidate
                    self._compile(b)
                    self.stats['on_demand_compiles'] += 1
                return b
        b = int(math.ceil(T / self.bucket_step) * self.bucket_step)
        log.warning('flow length %d above the largest bucket -> compiling %d', T, b)
        self.buckets = sorted(self.buckets + [b])
        self._compile(b)
        self.stats['lazy_compiles'] += 1
        return b

    def bucket_report(self):
        from runtime.buckets import bucket_report
        return bucket_report(self)

    # ---------------------------------------------------------------- host inputs
    def _rope(self, Tb):
        if Tb not in self._rope_cache:
            f = np.arange(Tb, dtype=np.float32)[:, None] * self.inv_freq[None]
            f = np.stack([f, f], axis=-1).reshape(Tb, -1)
            self._rope_cache[Tb] = (np.cos(f)[None].astype(np.float32), np.sin(f)[None].astype(np.float32))
        return self._rope_cache[Tb]

    def _bias(self, T, Tb, streaming, valid):
        allv = bool(valid.all())
        key = (T, Tb, bool(streaming))
        if allv and key in self._bias_cache:
            return self._bias_cache[key]
        b = chunk_bias(T, Tb, self.chunk, streaming, valid)
        if allv:
            self._bias_cache = {key: b}
        return b

    @staticmethod
    def _pad(a, Tb):
        T = a.shape[-1]
        if T == Tb:
            return np.ascontiguousarray(a)
        out = np.zeros(a.shape[:-1] + (Tb,), dtype=np.float32)
        out[..., :T] = a
        return out

    # ---------------------------------------------------------------- DiT.forward signature
    def forward(self, x, mask, mu, t, spks=None, cond=None, streaming=False):
        dtype = x.dtype
        T = int(x.shape[-1])
        key = self.bucket_for(T)
        Tb = T if key == 'dyn' else key
        f = lambda a: a.detach().to(torch.float32).cpu().numpy()      # noqa: E731
        valid = f(mask)[0, 0] > 0
        cos, sin = self._rope(Tb)
        t = f(t)
        if t.ndim == 0:
            t = np.repeat(t[None], x.shape[0])
        feeds = dict(x=self._pad(f(x), Tb), mu=self._pad(f(mu), Tb), t=t.astype(np.float32),
                     spks=np.ascontiguousarray(f(spks)), cond=self._pad(f(cond), Tb), cos=cos, sin=sin,
                     bias=self._bias(T, Tb, streaming is True, valid))
        req = self.requests[key]
        t0 = time.perf_counter()
        req.infer(feeds)
        dt = time.perf_counter() - t0
        self.stats['calls'] += 1
        self.stats['sec'] += dt
        bb = self.stats['by_bucket'].setdefault(str(key), [0, 0.0])
        bb[0] += 1
        bb[1] += dt
        out = np.array(req.get_tensor('dphi').data[:, :, :T], dtype=np.float32)
        return torch.from_numpy(out).to(dtype)


class OVCausalCFM(nn.Module):
    """CausalConditionalCFM.forward + ConditionalCFM.solve_euler on the host around OVFlowEstimator."""

    def __init__(self, estimator, meta, rand_noise):
        super().__init__()
        self.estimator = estimator
        self.inference_cfg_rate = float(meta['inference_cfg_rate'])
        self.t_scheduler = meta['t_scheduler']
        self.mel_dim = int(meta['mel_dim'])
        self.rand_noise = rand_noise

    @torch.inference_mode()
    def forward(self, mu, mask, n_timesteps, temperature=1.0, spks=None, cond=None, streaming=False):
        z = self.rand_noise[:, :, :mu.size(2)].to(mu.device).to(mu.dtype) * temperature
        t_span = torch.linspace(0, 1, n_timesteps + 1, device=mu.device, dtype=mu.dtype)
        if self.t_scheduler == 'cosine':
            t_span = 1 - torch.cos(t_span * 0.5 * torch.pi)
        return self.solve_euler(z, t_span=t_span, mu=mu, mask=mask, spks=spks, cond=cond, streaming=streaming), None

    def solve_euler(self, x, t_span, mu, mask, spks, cond, streaming=False):
        t, _, dt = t_span[0], t_span[-1], t_span[1] - t_span[0]
        t = t.unsqueeze(dim=0)
        sol = []
        n = self.mel_dim
        x_in = torch.zeros([2, n, x.size(2)], device=x.device, dtype=spks.dtype)
        mask_in = torch.zeros([2, 1, x.size(2)], device=x.device, dtype=spks.dtype)
        mu_in = torch.zeros([2, n, x.size(2)], device=x.device, dtype=spks.dtype)
        t_in = torch.zeros([2], device=x.device, dtype=spks.dtype)
        spks_in = torch.zeros([2, spks.size(-1)], device=x.device, dtype=spks.dtype)
        cond_in = torch.zeros([2, n, x.size(2)], device=x.device, dtype=spks.dtype)
        for step in range(1, len(t_span)):
            x_in[:] = x
            mask_in[:] = mask
            mu_in[0] = mu
            t_in[:] = t.unsqueeze(0)
            spks_in[0] = spks
            cond_in[0] = cond
            dphi_dt = self.estimator(x_in, mask_in, mu_in, t_in, spks_in, cond_in, streaming)
            dphi_dt, cfg_dphi_dt = torch.split(dphi_dt, [x.size(0), x.size(0)], dim=0)
            dphi_dt = ((1.0 + self.inference_cfg_rate) * dphi_dt - self.inference_cfg_rate * cfg_dphi_dt)
            x = x + dt * dphi_dt
            t = t + dt
            sol.append(x)
            if step < len(t_span) - 1:
                dt = t_span[step + 1] - t
        return sol[-1].float()


class OVFlowPre:
    """flow_pre.xml: tokens (+valid) and the x-vector -> mu [1,80,T], projected speaker vector [1,80]."""

    def __init__(self, ir_dir, device='CPU', config=None, core=None):
        import openvino as ov
        core = core or ov.Core()
        t0 = time.perf_counter()
        self.compiled = core.compile_model(os.path.join(ir_dir, 'flow_pre.xml'), device,
                                           config if config is not None else default_config(device))
        self.compile_sec = round(time.perf_counter() - t0, 2)
        self.req = self.compiled.create_infer_request()
        self.sec, self.calls = 0.0, 0

    def __call__(self, tokens, valid, embedding):
        t0 = time.perf_counter()
        self.req.infer({'tokens': np.ascontiguousarray(tokens, dtype=np.int64),
                        'valid': np.ascontiguousarray(valid, dtype=np.float32),
                        'embedding': np.ascontiguousarray(embedding, dtype=np.float32)})
        self.sec += time.perf_counter() - t0
        self.calls += 1
        return (np.array(self.req.get_tensor('mu').data, dtype=np.float32),
                np.array(self.req.get_tensor('spks').data, dtype=np.float32))


class OVFlow(nn.Module):
    def __init__(self, ir_dir, device='GPU.0', pre_device='CPU', buckets=None, config=None, pre_config=None,
                 core=None, precision=None, bucket_step=200, lazy=False):
        super().__init__()
        import openvino as ov
        core = core or ov.Core()
        self.ir_dir = ir_dir
        self.meta = load_meta(ir_dir)
        self.token_mel_ratio = int(self.meta['token_mel_ratio'])
        self.pre_lookahead_len = int(self.meta['pre_lookahead_len'])
        self.output_size = int(self.meta['output_size'])
        self.input_frame_rate = 25
        self._device_anchor = nn.Parameter(torch.zeros(1), requires_grad=False)   # next(flow.parameters())
        t0 = time.perf_counter()
        self.pre = OVFlowPre(ir_dir, pre_device, pre_config, core)
        est = OVFlowEstimator(ir_dir, device, buckets, config, core, bucket_step, precision, lazy=lazy)
        noise = torch.from_numpy(np.load(os.path.join(ir_dir, 'rand_noise.npy')))
        self.decoder = OVCausalCFM(est, self.meta, noise)
        self.compile_sec = dict(pre=self.pre.compile_sec, dit=est.compile_sec,
                                total=round(time.perf_counter() - t0, 2))

    @property
    def estimator(self):
        return self.decoder.estimator

    @torch.inference_mode()
    def inference(self, token, token_len, prompt_token, prompt_token_len, prompt_feat, prompt_feat_len,
                  embedding, streaming, finalize):
        assert token.shape[0] == 1
        la, ratio = self.pre_lookahead_len, self.token_mel_ratio
        tok = torch.cat([prompt_token, token], dim=1).reshape(-1).cpu().numpy().astype(np.int64)
        n = int((prompt_token_len + token_len).reshape(-1)[0])
        tok = tok[:n]
        valid = np.ones(n, dtype=np.float32)
        if finalize is True:
            tok = np.concatenate([tok, np.zeros(la, np.int64)])
            valid = np.concatenate([valid, np.zeros(la, np.float32)])
        emb = embedding.detach().to(torch.float32).cpu().numpy().reshape(1, -1)
        mu, spks = self.pre(tok[None], valid[None], emb)
        mu = torch.from_numpy(mu)
        spks = torch.from_numpy(spks)
        T = mu.shape[2]
        mel_len1 = int(prompt_feat.shape[1])
        mel_len2 = T - mel_len1
        conds = torch.zeros([1, T, self.output_size], dtype=mu.dtype)
        conds[:, :mel_len1] = prompt_feat.to(torch.float32).cpu()
        conds = conds.transpose(1, 2)
        mask = torch.ones(1, 1, T, dtype=mu.dtype)
        feat, _ = self.decoder(mu=mu.contiguous(), mask=mask, spks=spks, cond=conds, n_timesteps=10,
                               streaming=streaming)
        feat = feat[:, :, mel_len1:]
        assert feat.shape[2] == mel_len2
        return feat.float(), None
