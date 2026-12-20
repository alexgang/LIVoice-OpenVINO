"""OVHiFT: CosyVoice3 CausalHiFTGenerator with the conv body on OpenVINO (LIV-009).

Drop-in for the `hift` object of `model_si.speech_decoder[1]`, used by
  * inference/hift_stream.py::BoundedCausalHiFT (live path, SlidingSpeechDecoder): it reads hift.m_source
    (.l_sin_gen state/tables, l_linear, l_tanh), hift.f0_upsamp, hift.f0_predictor (run in float64),
    hift.sampling_rate and calls hift.decode(x=mel, s=source, finalize=...);
  * SI._hift_infer / _stream_decode_speech_impl (offline): hift.inference(speech_feat, finalize).
All of that state handling stays on the host exactly as upstream (F0 phase, absolute noise position, crops);
only `decode`'s conv body runs on OV (export/hift_step.py).  The torch generator passed in supplies the host
parts (small: f0_predictor + source module + STFT window; its sine/noise tables are random at construction
time, so they must come from the same in-process object the rest of the pipeline uses).

decode(x [1,80,T], s [1,1,T*480], finalize):
    host: s -> _stft (torch, as upstream) -> [1,n_fft+2,T*up+1]; streaming trims look_right*up frames;
    OV:   body(x end-padded to the bucket, s_stft end-padded) -> conv_post activations;
    host: keep the valid frames, magnitude = exp(.[:n_fft/2+1]), phase = sin(.[n_fft/2+1:]), _istft (torch),
          streaming trims up*hop samples, clamp(+-audio_limit).
Buckets: static T buckets, or 'dyn' (dynamic T, no reshape at all).  A bucket that has its own static IR from the
export (meta static_irs, hift_T<b>.xml, LIV-010) is compiled as is; any other bucket (lazy above the largest,
rounded to bucket_step, or IRs exported before LIV-010) reshapes hift.xml.  IRs exported before LIV-010 still
contain the Interpolate that the GPU plugin cannot build statically -> re-export, or use --buckets dyn.
LIV-015: `lazy=True` (or buckets='lazy' / ['lazy', 256], runtime/buckets.py) compiles a candidate bucket only on its
first use (6 HiFT CPU buckets 1.8 GB on A vs 0.23 GB for T256 alone); `bucket_report()` lists what was compiled.

LIV-011 (A, Panther Lake GPU, OV 2026.5.1): the LIV-010 IR still fails on GPU -- static buckets give all-zero /
NaN wav, the dynamic graph raises "could not create a primitive descriptor for the concat primitive" at infer.
Not reproducible on Iris Xe (see tools/hift_gpu_repro.py, tools/ov_bisect.py).  Until that is fixed the default
HiFT placement is CPU (runtime/devices.py DEFAULT_PLACEMENT; CPU: stream SNR 51.5 dB on A).  Extras here:
  * on_nan: 'count' (default: count non-finite outputs in stats['nonfinite_calls'], return them as is),
    'raise' (FloatingPointError) or 'fallback' (compile the same bucket on CPU f32 once, re-run, keep using CPU;
    stats['fallbacks']).
  * dump_feeds=DIR: the OV feeds (x, s_stft) of the first `dump_max` calls are written as npz
    (<tag>_<n>_T<bucket>.npz, keys = input names) -> tools/ov_bisect.py --inputs.
"""
import json
import logging
import math
import os
import time

import numpy as np
import torch

log = logging.getLogger('livoice_ov.hift')


def load_meta(ir_dir):
    with open(os.path.join(ir_dir, 'hift_meta.json'), encoding='utf-8') as f:
        return json.load(f)


def default_config(device, precision=None):
    cfg = {'PERFORMANCE_HINT': 'LATENCY'}
    if device == 'CPU':
        cfg['INFERENCE_PRECISION_HINT'] = 'f32'
    if precision:
        cfg['INFERENCE_PRECISION_HINT'] = precision
    return cfg


class OVHiFT:
    def __init__(self, ir_dir, hift, device='CPU', buckets=None, config=None, core=None, precision=None,
                 bucket_step=128, on_nan='count', dump_feeds=None, dump_tag='hift', dump_max=1, lazy=False):
        import openvino as ov
        from runtime.buckets import parse_buckets
        if isinstance(buckets, str) or (buckets is not None and any(str(b).lower() == 'lazy' for b in buckets)):
            buckets, lz = parse_buckets(buckets)
            lazy = lazy or lz
        self.core = core or ov.Core()
        self.ir_dir = ir_dir
        self.meta = load_meta(ir_dir)
        self._hift = hift
        self.device = device
        self.cfg = dict(config) if config is not None else default_config(device, precision)
        if precision and config is not None:
            self.cfg['INFERENCE_PRECISION_HINT'] = precision
        self.model = self.core.read_model(os.path.join(ir_dir, 'hift.xml'))
        self.up = int(self.meta['up'])
        self.n_fft = int(self.meta['n_fft'])
        self.hop = int(self.meta['hop_len'])
        self.look_right = int(self.meta['conv_pre_look_right'])
        self.audio_limit = float(self.meta['audio_limit'])
        if int(hift.istft_params['n_fft']) != self.n_fft or int(hift.conv_pre_look_right) != self.look_right:
            raise ValueError('torch hift does not match the exported IR (n_fft / conv_pre_look_right)')
        self.dyn = buckets == 'dyn'
        self.buckets = [] if self.dyn else sorted(int(b) for b in (buckets or self.meta.get('buckets') or [256]))
        self.lazy = bool(lazy) and not self.dyn
        self.bucket_step = int(bucket_step)
        if on_nan not in ('count', 'raise', 'fallback'):
            raise ValueError(f'on_nan must be count / raise / fallback, got {on_nan!r}')
        self.on_nan = on_nan
        self.dump_feeds, self.dump_tag, self.dump_max = dump_feeds, dump_tag, int(dump_max)
        self.compiled, self.requests, self.compile_sec, self.static_ir = {}, {}, {}, {}
        self.stats = dict(calls=0, sec=0.0, host_sec=0.0, by_bucket={}, lazy_compiles=0, nonfinite_calls=0,
                          fallbacks=0, dumped=0, on_demand_compiles=0)
        self._cpu = {}
        if self.dyn:
            self._compile('dyn')
        elif not self.lazy:
            for b in self.buckets:
                self._compile(b)

    def __getattr__(self, name):                 # host parts / attributes from the torch generator
        if name.startswith('__') or name == '_hift':
            raise AttributeError(name)
        return getattr(self._hift, name)

    # ---------------------------------------------------------------- compile
    def _compile(self, key):
        import openvino as ov
        t0 = time.perf_counter()
        model = self.model
        static_ir = (self.meta.get('static_irs') or {}).get(str(key)) if key != 'dyn' else None
        if static_ir:
            model = self.core.read_model(os.path.join(self.ir_dir, static_ir))
            got = [list(p.get_partial_shape().to_shape()) for p in model.inputs]
            if got[0] != [1, self.meta['n_mel'], key]:
                raise RuntimeError(f'{static_ir}: input shape {got[0]} != bucket {key}')
        elif key != 'dyn':
            model.reshape({'x': ov.PartialShape([1, self.meta['n_mel'], key]),
                           's_stft': ov.PartialShape([1, self.n_fft + 2, key * self.up + 1])})
        cm = self.core.compile_model(model, self.device, self.cfg)
        self.static_ir[key] = bool(static_ir)
        self.compiled[key] = cm
        self.requests[key] = cm.create_infer_request()
        self.compile_sec[key] = round(time.perf_counter() - t0, 2)
        log.info('hift %s compiled on %s in %.1fs', key, self.device, self.compile_sec[key])

    def _cpu_request(self, key):
        import openvino as ov
        static_ir = (self.meta.get('static_irs') or {}).get(str(key)) if key != 'dyn' else None
        model = self.core.read_model(os.path.join(self.ir_dir, static_ir or 'hift.xml'))
        if not static_ir and key != 'dyn':
            model.reshape({'x': ov.PartialShape([1, self.meta['n_mel'], key]),
                           's_stft': ov.PartialShape([1, self.n_fft + 2, key * self.up + 1])})
        return self.core.compile_model(model, 'CPU', {'INFERENCE_PRECISION_HINT': 'f32'}).create_infer_request()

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
        log.warning('hift length %d above the largest bucket -> compiling %d', T, b)
        self.buckets = sorted(self.buckets + [b])
        self._compile(b)
        self.stats['lazy_compiles'] += 1
        return b

    def bucket_report(self):
        from runtime.buckets import bucket_report
        return bucket_report(self)

    # ---------------------------------------------------------------- upstream API
    def decode(self, x, s=None, finalize=True):
        h = self._hift
        t0 = time.perf_counter()
        T = int(x.shape[2])
        s = torch.zeros(1, 1, 0) if s is None else s
        sr, si = h._stft(s.squeeze(1).to(torch.float32))
        if finalize is True:
            tv = T
        else:
            tv = T - self.look_right
            cut = self.up * self.look_right
            sr, si = sr[:, :, :-cut], si[:, :, :-cut]
        s_stft = torch.cat([sr, si], dim=1).numpy()
        nf = tv * self.up + 1
        if s_stft.shape[2] != nf:
            raise RuntimeError(f'source STFT frames {s_stft.shape[2]} != {nf} for {T} mel frames')
        key = self.bucket_for(T)
        Tb = T if key == 'dyn' else key
        xb = np.zeros((1, x.shape[1], Tb), np.float32)
        xb[..., :T] = x.detach().to(torch.float32).cpu().numpy()
        sb = np.zeros((1, self.n_fft + 2, Tb * self.up + 1), np.float32)
        sb[..., :nf] = s_stft
        feeds = {'x': xb, 's_stft': sb}
        if self.dump_feeds and self.stats['dumped'] < self.dump_max:
            os.makedirs(self.dump_feeds, exist_ok=True)
            np.savez(os.path.join(self.dump_feeds, f"{self.dump_tag}_{self.stats['dumped']}_T{key}.npz"), **feeds)
            self.stats['dumped'] += 1
        req = self._cpu[key] if key in self._cpu else self.requests[key]
        t1 = time.perf_counter()
        try:
            req.infer(feeds)
        except RuntimeError as e:                    # LIV-010 A: dyn graph "concat primitive" error at infer
            if self.on_nan != 'fallback' or key in self._cpu:
                raise
            log.warning('hift infer failed on %s (bucket %s): %s -> CPU f32 for this bucket', self.device, key,
                        str(e).splitlines()[-1] if str(e) else e)
            self._cpu[key] = req = self._cpu_request(key)
            self.stats['fallbacks'] += 1
            req.infer(feeds)
        t2 = time.perf_counter()
        y = np.array(req.get_tensor('y').data[:, :, :nf], dtype=np.float32)
        if not np.isfinite(y).all():
            self.stats['nonfinite_calls'] += 1
            if self.on_nan == 'raise':
                raise FloatingPointError(f'hift produced non-finite output on {self.device} (bucket {key})')
            if self.on_nan == 'fallback' and key not in self._cpu:
                log.warning('hift non-finite on %s (bucket %s) -> CPU f32 for this bucket', self.device, key)
                self._cpu[key] = self._cpu_request(key)
                self.stats['fallbacks'] += 1
                self._cpu[key].infer(feeds)
                y = np.array(self._cpu[key].get_tensor('y').data[:, :, :nf], dtype=np.float32)
        y = torch.from_numpy(y)
        k = self.n_fft // 2 + 1
        wav = h._istft(torch.exp(y[:, :k, :]), torch.sin(y[:, k:, :]))
        if finalize is False:
            wav = wav[:, :-int(self.up * self.hop)]
        wav = torch.clamp(wav, -self.audio_limit, self.audio_limit)
        t3 = time.perf_counter()
        self.stats['calls'] += 1
        self.stats['sec'] += t2 - t1
        self.stats['host_sec'] += (t1 - t0) + (t3 - t2)
        bb = self.stats['by_bucket'].setdefault(str(key), [0, 0.0])
        bb[0] += 1
        bb[1] += t2 - t1
        return wav.to(x.dtype)

    @torch.inference_mode()
    def inference(self, speech_feat, finalize=True):
        """= CausalHiFTGenerator.inference with decode on OV (f0 float64 + source on the host)."""
        h = self._hift
        h.f0_predictor.to(torch.float64)
        f0 = h.f0_predictor(speech_feat.to(torch.float64), finalize=finalize).to(speech_feat)
        s = h.f0_upsamp(f0[:, None]).transpose(1, 2)
        s, _, _ = h.m_source(s)
        s = s.transpose(1, 2)
        if finalize is True:
            wav = self.decode(x=speech_feat, s=s, finalize=finalize)
        else:
            wav = self.decode(x=speech_feat[:, :, :-h.f0_predictor.condnet[0].causal_padding], s=s,
                              finalize=finalize)
        return wav, s
