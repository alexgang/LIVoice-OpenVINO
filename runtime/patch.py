"""Unified OpenVINO E2E runtime & mock engine for LIVoice-Simul.

Provides:
- `OVLiveEngine`: compiles all 5 OV modules (encoder, thinker, talker+bridge,
  flow, hift) plus optional CPU frontends (CAMPPlus, SourcePrompt, SileroVAD)
  according to `runtime.device_config`, and patches upstream `LiveSession`
  without editing `third_party/LIVoice-Simul`.
- `MockLiveEngine`: zero-weight engine implementing the exact same API for fast
  GUI / browser-extension / bridge testing on any machine.
"""
from __future__ import annotations

import copy
import math
import os
import sys
import threading
import time
from dataclasses import asdict, dataclass
from typing import Callable, Dict, List, Optional

import numpy as np

from runtime.device_config import (
    REPO_ROOT,
    STAGES,
    build_compile_configs,
    load_config,
    probe_devices,
    resolve_ir_paths,
    save_config,
    validate_config,
)

UPSTREAM = os.path.join(REPO_ROOT, 'third_party', 'LIVoice-Simul')
for _p in (REPO_ROOT, UPSTREAM):
    if _p not in sys.path:
        sys.path.insert(0, _p)


@dataclass
class LiveMetrics:
    encoder_ms: float = 0.0
    thinker_ms: float = 0.0
    write_ms: float = 0.0
    hift_ms: float = 0.0
    chunks: int = 0
    writes: int = 0
    waits: int = 0
    in_sec: float = 0.0
    out_sec: float = 0.0
    avail_mem_mb: Optional[float] = None
    chunk_ms: int = 2560
    active_devices: Optional[Dict[str, str]] = None

    def to_dict(self) -> dict:
        return asdict(self)


def _sys_avail_mb() -> Optional[float]:
    try:
        import psutil
        return round(psutil.virtual_memory().available / (1024 * 1024), 1)
    except Exception:                                       # noqa: BLE001
        return None


def _build_ov_talker_adapter(model_talker, compiled_talker):
    """Attach `_ov_talker` and return a patched `decode_graph` factory for OVTalkerDecodeGraph."""
    from runtime.ov_talker import OVTalkerDecodeGraph

    model_talker._ov_talker = compiled_talker

    def _decode_graph(max_len=None, ring=False, pin_sos=False):
        return OVTalkerDecodeGraph(
            compiled=compiled_talker,
            max_len=max_len,
            ring=ring,
            pin_sos=pin_sos,
            on_nan='fallback',
            wrap_prefill='split2',
        )

    return _decode_graph


class MockStreamHandle:
    """Simulated simultaneous translation stream (zero model weights)."""

    _PHRASES = {
        'en2zh': ['正在', '实时', '同声传译', '测试流输出，', '当前', '运行正常。'],
        'zh2en': ['Streaming ', 'simultaneous ', 'translation ', 'demo output, ', 'pipeline ', 'is active. '],
        'zh2ja': ['リアル', 'タイム', '同時通訳', 'デモ出力、', '正常に', '動作中です。'],
    }

    def __init__(self, engine: 'MockLiveEngine', *, direction: str,
                 on_text: Optional[Callable[[str], None]] = None,
                 on_pcm: Optional[Callable[[np.ndarray], None]] = None,
                 on_metrics: Optional[Callable[[dict], None]] = None):
        self.engine = engine
        self.direction = direction
        self.on_text = on_text
        self.on_pcm = on_pcm
        self.on_metrics = on_metrics
        self.cfg = copy.deepcopy(engine.cfg)
        self.chunk_ms = int(self.cfg.get('chunk_ms') or 2560)
        self.chunk_samples = int(16000 * self.chunk_ms / 1000)
        self._buf = np.empty(0, dtype=np.float32)
        self._phase = 0.0
        self._idx = 0
        self._closed = False
        self.metrics = LiveMetrics(chunk_ms=self.chunk_ms, active_devices=dict(self.cfg['devices']))

    def _emit_chunk(self, wav_chunk: np.ndarray):
        phrases = self._PHRASES.get(self.direction, self._PHRASES['en2zh'])
        piece = phrases[self._idx % len(phrases)]
        is_write = True
        self._idx += 1
        self.metrics.chunks += 1
        if is_write:
            self.metrics.writes += 1
        else:
            self.metrics.waits += 1
        self.metrics.in_sec = round(self.metrics.in_sec + len(wav_chunk) / 16000.0, 2)
        self.metrics.encoder_ms = 85.0
        self.metrics.thinker_ms = 420.0
        self.metrics.write_ms = 610.0
        self.metrics.hift_ms = 390.0
        self.metrics.avail_mem_mb = _sys_avail_mb()
        if self.on_text:
            self.on_text(piece)
        # Synthesize gentle 24 kHz tone modulated by input RMS so audio path is audibly verifiable
        rms = float(np.sqrt(np.mean(wav_chunk * wav_chunk))) if wav_chunk.size else 0.0
        amp = min(0.25, max(0.02, rms * 0.8))
        n_out = int(24000 * 0.32)
        t = (np.arange(n_out, dtype=np.float32) / 24000.0)
        freq = 330.0 + (self._idx % 4) * 55.0
        env = np.hanning(n_out).astype(np.float32)
        pcm = (amp * env * np.sin(2.0 * math.pi * freq * t + self._phase)).astype(np.float32)
        self._phase += float(2.0 * math.pi * freq * n_out / 24000.0)
        self.metrics.out_sec = round(self.metrics.out_sec + n_out / 24000.0, 2)
        if self.on_pcm:
            self.on_pcm(pcm)
        if self.on_metrics:
            self.on_metrics(self.metrics.to_dict())

    def push_pcm(self, wav16: np.ndarray):
        if self._closed:
            return
        x = np.asarray(wav16, dtype=np.float32).reshape(-1)
        if not x.size:
            return
        self._buf = np.concatenate([self._buf, x])
        while self._buf.size >= self.chunk_samples:
            chunk = self._buf[:self.chunk_samples]
            self._buf = self._buf[self.chunk_samples:]
            self._emit_chunk(chunk)

    def finish(self):
        if self._closed:
            return
        if self._buf.size > 0:
            rem = self._buf
            self._buf = np.empty(0, dtype=np.float32)
            self._emit_chunk(rem)
        self.close()

    def close(self):
        self._closed = True
        self._buf = np.empty(0, dtype=np.float32)


class MockLiveEngine:
    """Zero-weight engine sharing the exact interface of OVLiveEngine."""

    def __init__(self, cfg: Optional[dict] = None, base_dir: Optional[str] = None,
                 on_log: Optional[Callable[[str], None]] = None):
        self.base_dir = base_dir or REPO_ROOT
        self.on_log = on_log or (lambda msg: None)
        self._lock = threading.RLock()
        self.available_devices = probe_devices()
        avail_ids = [d['id'] for d in self.available_devices]
        if cfg is None:
            self.cfg, self.warnings = load_config(available_ids=avail_ids)
        else:
            self.cfg, self.warnings = validate_config(cfg, available_ids=avail_ids)
        self._loaded = False
        self.compile_sec: Dict[str, float] = {}
        self.active_devices = dict(self.cfg['devices'])

    def load(self, cfg: Optional[dict] = None):
        with self._lock:
            if cfg is not None:
                avail_ids = [d['id'] for d in self.available_devices]
                self.cfg, self.warnings = validate_config(cfg, available_ids=avail_ids)
            self.active_devices = dict(self.cfg['devices'])
            self.compile_sec = {s: 0.01 for s in STAGES}
            self._loaded = True
            self.on_log(f'[Mock] 引擎已就绪：{self.active_devices}')

    def reconfigure(self, new_cfg: dict) -> dict:
        with self._lock:
            avail_ids = [d['id'] for d in self.available_devices]
            self.cfg, self.warnings = validate_config(new_cfg, available_ids=avail_ids)
            self.active_devices = dict(self.cfg['devices'])
            save_config(self.cfg)
            self._loaded = True
            self.on_log(f'[Mock] 已更新设备配置：{self.active_devices}')
            return self.status_dict()

    def create_session(self, *, direction: Optional[str] = None,
                       on_text: Optional[Callable[[str], None]] = None,
                       on_pcm: Optional[Callable[[np.ndarray], None]] = None,
                       on_metrics: Optional[Callable[[dict], None]] = None) -> MockStreamHandle:
        if not self._loaded:
            self.load()
        return MockStreamHandle(
            self,
            direction=direction or self.cfg.get('direction', 'en2zh'),
            on_text=on_text,
            on_pcm=on_pcm,
            on_metrics=on_metrics,
        )

    def status_dict(self) -> dict:
        return {
            'loaded': self._loaded,
            'mock': True,
            'config': copy.deepcopy(self.cfg),
            'active_devices': dict(self.active_devices),
            'warnings': list(self.warnings),
            'compile_sec': dict(self.compile_sec),
            'available_devices': list(self.available_devices),
            'ir_paths': resolve_ir_paths(self.cfg, self.base_dir),
        }


class OVStreamHandle:
    """Wraps upstream LiveSession configured with OpenVINO backends and AsyncHiFT."""

    def __init__(self, engine: 'OVLiveEngine', *, direction: str,
                 on_text: Optional[Callable[[str], None]] = None,
                 on_pcm: Optional[Callable[[np.ndarray], None]] = None,
                 on_metrics: Optional[Callable[[dict], None]] = None):
        import torch
        from inference.live_session import LiveSession
        from inference.realtime_protocol import WRITE_THRESHOLDS
        from inference.realtime_vad import ONSET_THRESHOLD, SilenceResetGate
        from runtime.async_hift import AsyncHiFT

        self.engine = engine
        self.cfg = copy.deepcopy(engine.cfg)
        self.direction = direction
        self.tgt_lang = direction.split('2')[-1] if '2' in direction else 'zh'
        self.on_text = on_text
        self.on_pcm = on_pcm
        self.on_metrics = on_metrics
        self._closed = False
        self._in_samples = 0
        self._out_samples = 0
        self._t_step = 0.0
        self.metrics = LiveMetrics(
            chunk_ms=int(self.cfg['chunk_ms']),
            active_devices=dict(engine.active_devices),
        )
        self.gate = SilenceResetGate(engine._vad) if engine._vad is not None else None

        def _handle_text(delta: str):
            if self.on_text and delta:
                self.on_text(delta)

        def _handle_pcm(samples):
            arr = np.asarray(samples, dtype=np.float32).reshape(-1)
            if arr.size:
                self._out_samples += int(arr.size)
                self.metrics.out_sec = round(self._out_samples / 24000.0, 2)
                if self.on_pcm:
                    self.on_pcm(arr)

        def _handle_trace(ev: dict):
            kind = ev.get('kind')
            if kind == 'WRITE':
                self.metrics.writes += 1
            elif kind == 'WAIT':
                self.metrics.waits += 1
            self.metrics.avail_mem_mb = _sys_avail_mb()
            if self.on_metrics:
                self.on_metrics(self.metrics.to_dict())

        # Override upstream cuda-only runner lookups cleanly inside session construction
        self._async_hift = None
        wt = WRITE_THRESHOLDS.get(direction, None)
        with engine._patch_scope():
            self.session = LiveSession(
                engine._model,
                engine._tokenizer,
                engine._stream_ids,
                self.tgt_lang,
                device='cpu',
                speaker=engine._speaker,
                prompter=engine._prompter,
                chunk_ms=int(self.cfg['chunk_ms']),
                write_threshold=wt,
                acoustic_window_sec=10.0,
                pin_talker_sos=True,
                flush_write_tail=True,
                dual=False,
                dual_thinker=False,
                on_text=_handle_text,
                on_pcm=_handle_pcm,
                on_trace=_handle_trace,
                keep_source=False,
                on_source=lambda _w: None,
            )
            if self.cfg.get('flow_context_sec') is not None:
                self.session.decoder.capacity = max(1, int(round(float(self.cfg['flow_context_sec']) * 25)))
            if self.cfg.get('hift_async', True):
                self._async_hift = AsyncHiFT(self.session.decoder.hift, emit=lambda _p: None, max_pending=4)
                self.session.decoder.hift = self._async_hift
        torch.set_num_threads(int(self.cfg.get('torch_threads') or 2))

    def push_pcm(self, wav16: np.ndarray):
        if self._closed:
            return
        x = np.asarray(wav16, dtype=np.float32).reshape(-1)
        if not x.size:
            return
        self._in_samples += int(x.size)
        self.metrics.in_sec = round(self._in_samples / 16000.0, 2)
        if self.gate is not None:
            chunks = list(self.gate.push(x, final=False))
        else:
            chunks = [x]
        for ch in chunks:
            if ch is None:
                self.session.reset_after_silence()
                continue
            t0 = time.perf_counter()
            self.session.push(ch)
            dt = (time.perf_counter() - t0) * 1000.0
            if dt > 150.0:
                self.metrics.chunks += 1
                self.metrics.write_ms = round(dt, 1)
                self.metrics.avail_mem_mb = _sys_avail_mb()
                if self.on_metrics:
                    self.on_metrics(self.metrics.to_dict())

    def finish(self):
        if self._closed:
            return
        try:
            if self.gate is not None:
                for ch in self.gate.push(np.empty(0, dtype=np.float32), final=True):
                    if ch is not None:
                        self.session.push(ch)
            self.session.finish()
            if self._async_hift is not None:
                self._async_hift.drain()
        finally:
            self.close()

    def close(self):
        if not self._closed:
            self._closed = True
            if self._async_hift is not None:
                try:
                    self._async_hift.close()
                except Exception:                           # noqa: BLE001
                    pass
                self._async_hift = None
            if self.session is not None:
                try:
                    self.session.close()
                except Exception:                           # noqa: BLE001
                    pass


class OVLiveEngine:
    """Real OpenVINO 5-module heterogeneous engine wired into upstream LiveSession."""

    def __init__(self, cfg: Optional[dict] = None, base_dir: Optional[str] = None,
                 core=None, on_log: Optional[Callable[[str], None]] = None):
        import openvino as ov

        self.base_dir = base_dir or REPO_ROOT
        self.core = core or ov.Core()
        self.on_log = on_log or (lambda msg: None)
        self._lock = threading.RLock()
        self.available_devices = probe_devices(self.core)
        avail_ids = [d['id'] for d in self.available_devices]
        if cfg is None:
            self.cfg, self.warnings = load_config(available_ids=avail_ids)
        else:
            self.cfg, self.warnings = validate_config(
                cfg, available_ids=avail_ids,
                ir_root=os.path.join(self.base_dir, 'ir'),
            )
        self._loaded = False
        self.compile_sec: Dict[str, float] = {}
        self.active_devices: Dict[str, str] = {}
        self.ir_paths: Dict[str, str] = {}
        # Host assets reused across device reloads
        self._model = None
        self._tokenizer = None
        self._stream_ids = None
        self._torch_hift = None
        self._decoder_dir = None
        # Compiled OV modules
        self._ov_encoder = None
        self._ov_thinker_comp = None
        self._ov_lm_head = None
        self._ov_talker_comp = None
        self._ov_bridge = None
        self._ov_flow = None
        self._ov_hift = None
        self._speaker = None
        self._prompter = None
        self._vad = None
        self._keepalive = None

    def _log(self, msg: str):
        self.on_log(msg)

    def _ensure_host_assets(self):
        if self._model is not None:
            return
        from types import SimpleNamespace
        import torch
        from export.upstream_load import load_flow_hift, load_si
        from inference.infer_common import setup_runtime
        from model.speech_decoder import resolve_speech_decoder

        model_dir = self.cfg.get('model_dir') or os.path.join('models', 'LIVoice-Simul-4B')
        if not os.path.isabs(model_dir):
            model_dir = os.path.join(self.base_dir, model_dir)
        self._log(f'加载主机端权重壳与 tokenizer：{model_dir}')
        args = SimpleNamespace(
            model_dir=model_dir, device='cpu', dtype='bfloat16',
            cosyvoice_dir=None, cosyvoice_repo=None,
            no_vocoder=True, no_speaker=True, source_prompt=False, prompt_tokenizer=None,
        )
        setup_runtime(args)
        model = load_si(model_dir, dtype='bfloat16', keep=())
        # Keep encoder config stub before dropping heavy torch encoder weights
        enc_cfg = getattr(getattr(model, 'audio_encoder', None), 'encoder', None)
        enc_cfg = getattr(enc_cfg, 'config', None)
        model.audio_encoder = SimpleNamespace(encoder=SimpleNamespace(config=enc_cfg))
        from transformers import AutoProcessor, AutoTokenizer
        self._tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
        model.audio_processor = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True)
        tok = self._tokenizer
        self._stream_ids = (
            tok.convert_tokens_to_ids('<|wait|>'),
            tok.convert_tokens_to_ids('<|W|>'),
            tok.convert_tokens_to_ids('<|chunk|>'),
            tok.convert_tokens_to_ids('<|src_end|>'),
        )
        self._model = model
        _, self._torch_hift, self._decoder_dir, _ = load_flow_hift(model_dir, keep=('hift',))
        self._model.talker.speech_embedding = self._model.talker.speech_embedding.to(torch.float32)

    def _compile_stage(self, stage: str, ir_dir: str, device: str, ccfg: dict):
        from runtime.ov_encoder import OVVoxtralEncoder, compile_encoder
        from runtime.ov_flow import OVFlow
        from runtime.ov_hift import OVHiFT
        from runtime.ov_talker import OVTalkerBridge, load_meta as talker_meta, make_talker
        from runtime.ov_thinker import OVLmHead, compile_thinker

        t0 = time.perf_counter()
        if stage == 'encoder':
            comp = compile_encoder(ir_dir, device=device, config=ccfg, core=self.core)
            self._ov_encoder = OVVoxtralEncoder(compiled=comp)
            self._model.encode_audio_chunk = self._ov_encoder.encode_audio_chunk
        elif stage == 'thinker':
            self._ov_thinker_comp = compile_thinker(ir_dir, device=device, config=ccfg, core=self.core)
            self._ov_lm_head = OVLmHead(ir_dir, device=device, core=self.core, config=ccfg)
            self._model.lm_head = self._ov_lm_head
        elif stage == 'talker':
            tm = talker_meta(ir_dir)
            lens = ('dyn',) if tm.get('dyn_len') else None
            self._ov_talker_comp = make_talker(ir_dir, device=device, config=ccfg, core=self.core, lens=lens)
            self._ov_bridge = OVTalkerBridge(ir_dir, device=device, core=self.core, config=ccfg)
            self._model.talker.decode_graph = _build_ov_talker_adapter(self._model.talker, self._ov_talker_comp)
            self._model._fuse_talker_condition = self._ov_bridge
        elif stage == 'flow':
            try:
                self._ov_flow = OVFlow(ir_dir, device=device, config=ccfg, core=self.core, buckets='lazy')
            except Exception as exc:                        # noqa: BLE001
                fb = 'GPU.0' if any(d['id'] == 'GPU.0' for d in self.available_devices) and device != 'GPU.0' else 'CPU'
                msg = f'Flow 在 {device} 编译失败（{exc}），已自动回退至 {fb}'
                self._log(msg)
                self.warnings.append(msg)
                fb_cfg = {'PERFORMANCE_HINT': 'LATENCY'} if fb != 'CPU' else {'PERFORMANCE_HINT': 'LATENCY', 'INFERENCE_PRECISION_HINT': 'f32'}
                self._ov_flow = OVFlow(ir_dir, device=fb, config=fb_cfg, core=self.core, buckets='lazy')
                device = fb
        elif stage == 'hift':
            try:
                self._ov_hift = OVHiFT(ir_dir, self._torch_hift, device=device, config=ccfg, core=self.core,
                                       buckets='lazy', on_nan='fallback')
            except Exception as exc:                        # noqa: BLE001
                msg = f'HiFT 在 {device} 编译失败（{exc}），已自动回退至 CPU'
                self._log(msg)
                self.warnings.append(msg)
                fb_cfg = {'PERFORMANCE_HINT': 'LATENCY', 'INFERENCE_PRECISION_HINT': 'f32'}
                self._ov_hift = OVHiFT(ir_dir, self._torch_hift, device='CPU', config=fb_cfg, core=self.core,
                                       buckets='lazy', on_nan='fallback')
                device = 'CPU'
        self.compile_sec[stage] = round(time.perf_counter() - t0, 2)
        self.active_devices[stage] = device
        self._log(f'  [{stage}] {device} 编译完成 ({self.compile_sec[stage]}s) <- {ir_dir}')

    def _load_frontends(self):
        from runtime.ov_frontend import OVCampPlus, OVSileroVad, OVSourcePrompt

        if not self.cfg.get('speaker_follow', True) or not self._decoder_dir:
            self._speaker = None
            self._prompter = None
        else:
            cp = os.path.join(self._decoder_dir, 'campplus.onnx')
            st = os.path.join(self._decoder_dir, 'speech_tokenizer_v3.onnx')
            if os.path.isfile(cp):
                self._speaker = OVCampPlus(cp, device='CPU', core=self.core, threads=2)
            if os.path.isfile(st):
                self._prompter = OVSourcePrompt(st, device='CPU', core=self.core, threads=2)
        try:
            self._vad = OVSileroVad(device='CPU', core=self.core)
        except Exception:                                   # noqa: BLE001
            self._vad = None

    def load(self, cfg: Optional[dict] = None, force: bool = False):
        import torch
        from contextlib import contextmanager

        with self._lock:
            avail_ids = [d['id'] for d in self.available_devices]
            new_cfg, warnings = validate_config(
                cfg if cfg is not None else self.cfg,
                available_ids=avail_ids,
                ir_root=os.path.join(self.base_dir, 'ir'),
            )
            old_devices = dict(self.active_devices)
            old_irs = dict(self.ir_paths)
            self.cfg = new_cfg
            self.warnings = warnings
            torch.set_num_threads(int(self.cfg.get('torch_threads') or 2))

            self._ensure_host_assets()
            ir_paths = resolve_ir_paths(self.cfg, self.base_dir)
            ccfgs = build_compile_configs(self.core, self.cfg)
            self.ir_paths = ir_paths

            for stage in STAGES:
                dev = self.cfg['devices'][stage]
                need = force or (not self._loaded) or (old_devices.get(stage) != dev) or (old_irs.get(stage) != ir_paths[stage])
                if need:
                    self._compile_stage(stage, ir_paths[stage], dev, ccfgs[stage])
            self._model.speech_decoder = (self._ov_flow, self._ov_hift)
            self._load_frontends()

            ka_ms = float(self.cfg.get('gpu_keepalive_ms') or 0.0)
            tk_dev = self.active_devices.get('talker', 'CPU')
            if ka_ms > 0 and tk_dev.upper().startswith('GPU'):
                from runtime.gpu_keepalive import GPUKeepAlive
                self._keepalive = GPUKeepAlive(
                    device=tk_dev,
                    core=self.core,
                    interval_ms=ka_ms,
                    guard_ms=float(self.cfg.get('gpu_keepalive_guard_ms') or 120.0),
                )
            else:
                self._keepalive = None

            self._loaded = True
            self._log(f'OV 引擎已就绪：{self.active_devices}')

    def reconfigure(self, new_cfg: dict) -> dict:
        with self._lock:
            if self._loaded:
                self.load(new_cfg, force=True)
            else:
                avail_ids = [d['id'] for d in self.available_devices]
                self.cfg, self.warnings = validate_config(
                    new_cfg, available_ids=avail_ids,
                    ir_root=os.path.join(self.base_dir, 'ir'),
                )
            save_config(self.cfg)
            return self.status_dict()

    def _patch_scope(self):
        """Temporarily route upstream LiveSession's thinker_static_runner / TalkerStreamState to OV."""
        import contextlib
        import inference.infer_streaming as inf_s
        import inference.live_session as live_s
        from runtime.ov_thinker import make_thinker

        engine = self

        @contextlib.contextmanager
        def _ctx():
            orig_tsr = inf_s.thinker_static_runner
            orig_tss = live_s.TalkerStreamState

            def _ov_tsr(model, max_len=2048, graph_lens=(1, 9, 10), *, ring=False, slot=0):
                return make_thinker(engine._ov_thinker_comp)

            class _OVTalkerStreamState(orig_tss):
                def __init__(self, talker, prompt_tokens=None, dtype=None, device=None, cuda_graph=False,
                             max_len=2048, ring=False, pin_sos=False):
                    super().__init__(talker, prompt_tokens=prompt_tokens, dtype=dtype, device='cpu',
                                     cuda_graph=False, max_len=max_len, ring=ring, pin_sos=pin_sos)
                    if cuda_graph:
                        self.graph = talker.decode_graph(max_len=engine._ov_talker_comp['meta']['max_len'],
                                                         ring=True, pin_sos=pin_sos)

            inf_s.thinker_static_runner = _ov_tsr
            live_s.TalkerStreamState = _OVTalkerStreamState
            try:
                yield
            finally:
                inf_s.thinker_static_runner = orig_tsr
                live_s.TalkerStreamState = orig_tss

        return _ctx()

    def create_session(self, *, direction: Optional[str] = None,
                       on_text: Optional[Callable[[str], None]] = None,
                       on_pcm: Optional[Callable[[np.ndarray], None]] = None,
                       on_metrics: Optional[Callable[[dict], None]] = None) -> OVStreamHandle:
        if not self._loaded:
            self.load()
        return OVStreamHandle(
            self,
            direction=direction or self.cfg.get('direction', 'en2zh'),
            on_text=on_text,
            on_pcm=on_pcm,
            on_metrics=on_metrics,
        )

    def status_dict(self) -> dict:
        return {
            'loaded': self._loaded,
            'mock': False,
            'config': copy.deepcopy(self.cfg),
            'active_devices': dict(self.active_devices),
            'warnings': list(self.warnings),
            'compile_sec': dict(self.compile_sec),
            'available_devices': list(self.available_devices),
            'ir_paths': dict(self.ir_paths or resolve_ir_paths(self.cfg, self.base_dir)),
        }
