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
import json
import logging
import math
import os
import queue
import sys
import threading
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from types import SimpleNamespace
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

log = logging.getLogger('livoice_ov.patch')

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


_FADE_IN_24K = (0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, 240))).astype(np.float32)


def _adaptive_talker_cap(cond_len: int, max_speech_tokens: int) -> int:
    """Upper bound on speech tokens for a single WRITE segment."""
    if cond_len <= 0:
        return int(max_speech_tokens)
    return min(int(max_speech_tokens), max(56, int(cond_len) * 14 + 20))


def _detect_talker_collapse(seg_tokens: List[int], next_token: int,
                            cond_len: int, adaptive_cap: int,
                            ras_history: Optional[List[tuple]] = None) -> Optional[str]:
    """Detect runaway/repeating/RAS-masked Talker speech tokens before yielding next_token."""
    if len(seg_tokens) >= adaptive_cap:
        return 'ratio_cap'
    if ras_history is not None and len(ras_history) >= 24 and len(seg_tokens) >= max(36, int(cond_len) * 8):
        win = ras_history[-24:]
        fb_rate = sum(1 for fb, _rm in win if fb) / 24.0
        rm_mean = sum(rm for _fb, rm in win) / 24.0
        if fb_rate >= 0.75 and rm_mean >= 0.58:
            return 'ras_collapse'
    cand = seg_tokens + [int(next_token)]
    n = len(cand)
    if n >= 15 and len(set(cand[-12:])) == 1:
        return 'repeat_stall'
    for p in range(2, 9):
        if (n >= p * 4
                and len(set(cand[-p:])) > 1
                and cand[-p:] == cand[-2 * p:-p] == cand[-3 * p:-2 * p] == cand[-4 * p:-3 * p]):
            return 'repeat_loop'
    if n >= 32 and len(set(cand[-32:])) / 32.0 < 0.30:
        return 'low_diversity'
    if cond_len > 0 and n > max(50, cond_len * 13) and n >= 24 and len(set(cand[-24:])) / 24.0 < 0.45:
        return 'stretch_collapse'
    return None


def _dual_thinker_limits(max_len: int) -> dict:
    """Return DualThinker handoff thresholds scaled for the compiled cache capacity."""
    if max_len >= 2048:
        return {}
    if max_len >= 1024:
        return dict(start_soft=448, start_hard=576, switch_soft=704, switch_hard=832, min_context=128)
    s_soft = max(64, int(max_len * 0.375))
    s_hard = max(s_soft, int(max_len * 0.5))
    sw_soft = max(s_hard + 16, int(max_len * 0.625))
    sw_hard = max(sw_soft, int(max_len * 0.8125))
    return dict(start_soft=s_soft, start_hard=s_hard, switch_soft=sw_soft, switch_hard=sw_hard,
                min_context=max(32, int(max_len * 0.125)))


_TALKER_SENTENCE_RESET_POS = 1024
_TALKER_HARD_RESET_POS = 2048
_SENTENCE_END_CHARS = ('.', '?', '!', '。', '？', '！')
_TRAILING_QUOTES = '"\'”’»）)]」』 '


def _should_reset_talker(talker_pos: int, piece: str, guard_reason: Optional[str]) -> Optional[str]:
    """Decide whether to reset Talker KV after a WRITE (without touching Flow acoustic state)."""
    if guard_reason:
        return 'guard'
    if talker_pos >= _TALKER_HARD_RESET_POS:
        return 'hard'
    if talker_pos >= _TALKER_SENTENCE_RESET_POS:
        tail = (piece or '').rstrip().rstrip(_TRAILING_QUOTES).rstrip()
        if tail.endswith(_SENTENCE_END_CHARS):
            return 'sentence'
    return None


def _talker_lens_for_device(tm: dict, device: str):
    """NPU rejects talker_dyn.xml dynamic shapes; use static IRs on NPU."""
    if tm.get('dyn_len') and not str(device).upper().startswith('NPU'):
        return ('dyn',)
    return None


def _load_safetensor(model_dir: str, key: str, *, required: bool = True):
    """Load a single tensor from a sharded or single safetensors checkpoint."""
    from safetensors import safe_open

    index_path = os.path.join(model_dir, 'model.safetensors.index.json')
    if os.path.isfile(index_path):
        with open(index_path, encoding='utf-8') as f:
            weight_map = json.load(f)['weight_map']
        shard = weight_map.get(key)
        if not shard:
            if required:
                raise KeyError(f'Checkpoint index missing key: {key}')
            return None
        shard_path = os.path.join(model_dir, shard)
    else:
        shard_path = os.path.join(model_dir, 'model.safetensors')
        if not os.path.isfile(shard_path):
            raise FileNotFoundError(f'未找到 safetensors 权重文件：{model_dir}')
    with safe_open(shard_path, framework='pt', device='cpu') as f:
        if key not in f.keys():
            if required:
                raise KeyError(f'Tensor {key} not found in {shard_path}')
            return None
        return f.get_tensor(key)


class _OVHostTalker:
    """Lightweight host shell for SITalker (embeddings + head + sampling only).

    Avoids instantiating 28 PyTorch transformer layers when Talker runs on OV IR.
    """

    def __init__(self, config, speech_embed_w, llm_decoder_w):
        import torch
        from torch import nn
        from model.model_si import SITalker

        self.config = config
        self.speech_embedding = nn.Embedding.from_pretrained(
            speech_embed_w.to(torch.float32).contiguous(), freeze=True
        )
        head_w = llm_decoder_w.to(torch.float32).contiguous()
        self.llm_decoder = nn.Linear(head_w.shape[1], head_w.shape[0], bias=False)
        self.llm_decoder.weight = nn.Parameter(head_w, requires_grad=False)
        self.sos_token = int(config.talker_sos_token)
        self.eos_token = int(config.talker_eos_token)
        self.task_token = int(config.talker_task_token)
        self.fill_token = int(config.talker_fill_token)
        self.stop_token_ids = list(range(int(config.speech_token_size), int(config.talker_vocab_size)))
        self._ov_talker = None
        self.decode_graph = None
        self._gpu_keeper = None
        self._abort_evt = None
        self._SITalker = SITalker

    @property
    def speech_head(self):
        return self.llm_decoder

    def special_embed(self, token_id, dtype=None, device=None):
        return self._SITalker.special_embed(self, token_id, dtype=dtype, device=device)

    def sos_embed(self, dtype=None, device=None):
        return self._SITalker.sos_embed(self, dtype=dtype, device=device)

    def task_embed(self, dtype=None, device=None):
        return self._SITalker.task_embed(self, dtype=dtype, device=device)

    def stream_generate(self, state, cond_chunk=None, finalize=False,
                        max_speech_tokens=750, top_k=25, top_p=0.8,
                        win_size=10, tau_r=0.1, input_observer=None):
        ctx = self._gpu_keeper.busy() if self._gpu_keeper is not None else nullcontext()
        with ctx:
            if finalize:
                state.guard_stop_reason = None
                yield from self._SITalker.stream_generate(
                    self, state, cond_chunk=cond_chunk, finalize=True,
                    max_speech_tokens=max_speech_tokens, top_k=top_k, top_p=top_p,
                    win_size=win_size, tau_r=tau_r, input_observer=input_observer,
                )
                return

            import torch

            dtype = state.dtype
            pieces = []
            if cond_chunk is not None:
                pieces.append(cond_chunk.to(dtype))
                state.cond_consumed += cond_chunk.size(1)
            if state.pending is not None:
                pieces.insert(0, state.pending)
                state.pending = None
            if not pieces:
                return

            lm_input = torch.cat(pieces, dim=1)
            cond_len = int(cond_chunk.size(1)) if cond_chunk is not None else 0
            adaptive_cap = _adaptive_talker_cap(cond_len, max_speech_tokens)
            state.n_seg += 1
            state.last_stop_reason = None
            state.guard_stop_reason = None
            seg_tokens: List[int] = []
            ras_history: List[tuple] = []

            with torch.inference_mode():
                for _ in range(adaptive_cap + 1):
                    if self._abort_evt is not None and self._abort_evt.is_set():
                        state.last_stop_reason = 'fill'
                        state.seg_lens.append(len(seg_tokens))
                        return
                    if input_observer is not None:
                        input_observer(lm_input)
                    if state.graph is not None:
                        hidden = (state.graph.step(lm_input) if lm_input.size(1) == 1
                                  else state.graph.prefill(lm_input))
                    else:
                        out = self.backbone(
                            inputs_embeds=lm_input,
                            past_key_values=state.past_key_values,
                            use_cache=True,
                        )
                        state.past_key_values = out.past_key_values
                        hidden = out.last_hidden_state
                    logp = self.llm_decoder(hidden[:, -1]).log_softmax(dim=-1)
                    step_trace: list = []
                    token = self._ras_sampling(
                        logp[0], state.decoded, top_k, top_p, win_size, tau_r,
                        ignore_eos=True, allow_tokens=(self.fill_token,),
                        trace=step_trace,
                    )
                    ext_trace = getattr(state, 'sampling_trace', None)
                    if ext_trace is not None and step_trace:
                        ext_trace.extend(step_trace)
                    if step_trace:
                        _primary, _tok, used_fb, metrics = step_trace[0]
                        ras_history.append((bool(used_fb), float(metrics[3])))
                    if token == self.fill_token:
                        state.n_fill += 1
                        state.last_stop_reason = 'fill'
                        state.seg_lens.append(len(seg_tokens))
                        return
                    if token == self.eos_token:
                        state.finished = True
                        state.last_stop_reason = 'eos'
                        state.seg_lens.append(len(seg_tokens))
                        return
                    reason = _detect_talker_collapse(
                        seg_tokens, token, cond_len, adaptive_cap, ras_history=ras_history,
                    )
                    if reason is not None:
                        # Stop cleanly before yielding or appending token: previous token
                        # is already in KV and state.pending is None, matching a fill stop.
                        state.guard_stop_reason = reason
                        state.n_fill += 1
                        state.last_stop_reason = 'fill'
                        state.seg_lens.append(len(seg_tokens))
                        return
                    state.decoded.append(token)
                    seg_tokens.append(int(token))
                    yield token
                    lm_input = self.speech_embedding.weight[token].reshape(1, 1, -1).to(dtype)

            state.guard_stop_reason = 'ratio_cap'
            state.n_fill += 1
            state.last_stop_reason = 'fill'
            state.seg_lens.append(len(seg_tokens))

    def _ras_sampling(self, *args, **kwargs):
        return self._SITalker._ras_sampling(self, *args, **kwargs)

    @staticmethod
    def _nucleus_sampling(scores, top_k, top_p, dist=None):
        from model.model_si import SITalker
        return SITalker._nucleus_sampling(scores, top_k, top_p, dist=dist)


class _OVHostSI:
    """Plain Python host shell matching the exact contract LiveSession uses on SI.

    Not a torch.nn.Module so OpenVINO stubs/adapters can be attached freely
    without nn.Module.__setattr__ TypeErrors.
    """

    def __init__(self, config, thinker_embed_w, talker_text_embed_w, talker: _OVHostTalker,
                 audio_encoder_cfg, audio_processor):
        from torch import nn
        from model.base_model import AudioEncoderMixin
        from model.model_si import SI

        self._AudioEncoderMixin = AudioEncoderMixin
        self._SI = SI

        self.STREAM_TOKEN_HOP_LEN = SI.STREAM_TOKEN_HOP_LEN
        self.STREAM_TOKEN_MAX_HOP_LEN = SI.STREAM_TOKEN_MAX_HOP_LEN
        self.STREAM_SCALE_FACTOR = SI.STREAM_SCALE_FACTOR
        self.STREAM_MEL_CACHE_LEN = SI.STREAM_MEL_CACHE_LEN
        self.STREAM_SAMPLES_PER_MEL = SI.STREAM_SAMPLES_PER_MEL
        self.DEFAULT_ODE_STEPS = SI.DEFAULT_ODE_STEPS

        self.config = config
        self.thinker = SimpleNamespace(
            embed_tokens=nn.Embedding.from_pretrained(thinker_embed_w.contiguous(), freeze=True)
        )
        self.talker_text_embed = nn.Embedding.from_pretrained(
            talker_text_embed_w.contiguous(), freeze=True
        )
        self.talker = talker
        self.audio_encoder = SimpleNamespace(encoder=SimpleNamespace(config=audio_encoder_cfg))
        self.audio_processor = audio_processor

        self.lm_head = None
        self.encode_audio_chunk = None
        self._fuse_talker_condition = None
        self.speech_decoder = None
        self._gpu_keeper = None

    def inject_audio_features(self, *args, **kwargs):
        return self._AudioEncoderMixin.inject_audio_features(self, *args, **kwargs)

    @staticmethod
    def _check_audio_segments(*args, **kwargs):
        from model.base_model import AudioEncoderMixin
        return AudioEncoderMixin._check_audio_segments(*args, **kwargs)

    def pick_bridge_hidden(self, thinker_out):
        return self._SI.pick_bridge_hidden(self, thinker_out)

    @staticmethod
    def gather_answer_hidden(hidden, answer_mask):
        from model.model_si import SI
        return SI.gather_answer_hidden(hidden, answer_mask)

    def build_stream_talker_condition(self, bridge_hidden, text_ids):
        return self._SI.build_stream_talker_condition(self, bridge_hidden, text_ids)

    def _prep_decode_inputs(self, spk_emb, prompt_speech_tokens, prompt_feat, device, token_mel_ratio):
        return self._SI._prep_decode_inputs(self, spk_emb, prompt_speech_tokens, prompt_feat, device, token_mel_ratio)

    @staticmethod
    def _set_ode_steps(flow, k):
        from model.model_si import SI
        return SI._set_ode_steps(flow, k)

    def _flow_infer(self, flow, token, token_len, prompt_token, prompt_token_len,
                    prompt_feat, prompt_feat_len, embedding, streaming, finalize):
        ctx = self._gpu_keeper.busy() if self._gpu_keeper is not None else nullcontext()
        with ctx:
            return self._SI._flow_infer(
                flow, token, token_len, prompt_token, prompt_token_len,
                prompt_feat, prompt_feat_len, embedding, streaming, finalize,
            )

    @staticmethod
    def _hift_infer(hift, mel, cache_source=None, finalize=True):
        from model.model_si import SI
        return SI._hift_infer(hift, mel, cache_source=cache_source, finalize=finalize)


def _fallback_compile_cfg(core, cfg: dict, stage: str, fb_dev: str) -> dict:
    """Build a clean compile config for fallback device fb_dev (never leaking NPU_TURBO)."""
    fb_cfg = copy.deepcopy(cfg)
    fb_cfg.setdefault('devices', {})
    fb_cfg['devices'][stage] = fb_dev
    if not str(fb_dev).upper().startswith('NPU'):
        fb_cfg['thinker_turbo'] = False
    return build_compile_configs(core, fb_cfg)[stage]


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
        'zh': ['正在', '实时', '同声传译', '测试流输出，', '当前', '运行正常。'],
        'en': ['Streaming ', 'simultaneous ', 'translation ', 'demo output, ', 'pipeline ', 'is active. '],
        'ja': ['リアル', 'タイム', '同時通訳', 'デモ出力、', '正常に', '動作中です。'],
        'ko': ['실시간 ', '동시통역 ', '데모 출력, ', '현재 ', '정상 ', '작동 중입니다. '],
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
        tgt = self.direction.split('2')[-1] if '2' in self.direction else 'zh'
        phrases = self._PHRASES.get(tgt, self._PHRASES['zh'])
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

    def request_abort(self):
        self._closed = True

    def close(self):
        self._closed = True
        self._buf = np.empty(0, dtype=np.float32)

    def session_summary(self) -> dict:
        return {
            'direction': self.direction,
            'chunks': self.metrics.chunks,
            'writes': self.metrics.writes,
            'waits': self.metrics.waits,
            'in_sec': self.metrics.in_sec,
            'out_sec': self.metrics.out_sec,
            'guard_triggers': 0,
            'write_log': [],
            'active_devices': dict(self.metrics.active_devices or {}),
        }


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
        from inference.infer_common import _pick, sample_delta
        from inference.infer_streaming import repeat_constraint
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
        self._abort = threading.Event()
        self._push_lock = threading.Lock()
        self._speech_q: 'queue.Queue' = queue.Queue(maxsize=4)
        self._speech_thread: Optional[threading.Thread] = None
        self._speech_err: Optional[Exception] = None
        self._text_history: List[int] = []
        self._text_constrain = repeat_constraint(no_repeat_ngram_size=0, max_consecutive_repeats=3)
        self._sample_delta = sample_delta
        self._pick_fn = _pick
        self._dual_thinker_active = False
        self._ka_bg = None
        self._ka_stats = None
        self._in_samples = 0
        self._out_samples = 0
        self._pcm_lock = threading.Lock()
        self._fade_pos = _FADE_IN_24K.size
        self.write_log: List[dict] = []
        self.guard_triggers = 0
        self.talker_resets: Dict[str, int] = {'guard': 0, 'sentence': 0, 'hard': 0}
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
                with self._pcm_lock:
                    if self._fade_pos < _FADE_IN_24K.size:
                        n = min(arr.size, _FADE_IN_24K.size - self._fade_pos)
                        arr = arr.copy()
                        arr[:n] *= _FADE_IN_24K[self._fade_pos:self._fade_pos + n]
                        self._fade_pos += n
                    self._out_samples += int(arr.size)
                    self.metrics.out_sec = round(self._out_samples / 24000.0, 2)
                if self.on_pcm:
                    self.on_pcm(arr)

        def _async_emit(chunk):
            if chunk is None:
                return
            arr = chunk.detach().float().cpu().numpy().reshape(-1)
            if arr.size:
                _handle_pcm(arr)

        def _on_hift_done(_tag, _t_sub, t_start, t_end, _n_samples, _tail):
            self.metrics.hift_ms = round((t_end - t_start) * 1000.0, 1)

        def _handle_trace(ev: dict):
            kind = ev.get('kind')
            if kind == 'WRITE':
                self.metrics.writes += 1
            elif kind == 'WAIT':
                self.metrics.waits += 1
            elif kind == 'SPEECH':
                codes = int(ev.get('codes', 0))
                clen = int(ev.get('cond_len', 0))
                sess = getattr(self, 'session', None)
                tk = getattr(sess, 'talker', None) if sess is not None else None
                guard_reason = getattr(tk, 'guard_stop_reason', None) if tk is not None else None
                st_th = getattr(getattr(sess, 'run', None), 'static', None) if sess is not None else None
                entry = {
                    'write_id': int(ev.get('write_id', 0)),
                    'cond_len': clen,
                    'codes': codes,
                    'ratio': round(codes / max(1, clen), 2),
                    'stop_reason': ev.get('stop_reason'),
                    'guard_reason': guard_reason,
                    'src_done': bool(getattr(sess, 'src_done', False)) if sess is not None else False,
                    'talker_pos': ev.get('after'),
                    'thinker_pos': int(st_th.pos) if st_th is not None else None,
                }
                self.write_log.append(entry)
                if guard_reason:
                    self.guard_triggers += 1
                    self.engine._log(
                        f'  [guard] WRITE #{entry["write_id"]} 触发 Talker 保护：{guard_reason} '
                        f'(cond={clen}, codes={codes})'
                    )
            self.metrics.avail_mem_mb = _sys_avail_mb()
            if self.on_metrics:
                self.on_metrics(self.metrics.to_dict())

        # Override upstream cuda-only runner lookups cleanly inside session construction
        self._async_hift = None
        use_async_hift = bool(self.cfg.get('hift_async', True))
        flow_ctx_sec = self.cfg.get('flow_context_sec')

        def _wrap_decoder(dec):
            if flow_ctx_sec is not None:
                dec.capacity = max(1, int(round(float(flow_ctx_sec) * 25)))
            if use_async_hift:
                if self._async_hift is not None:
                    old_ah, self._async_hift = self._async_hift, None
                    try:
                        old_ah.drain()
                    except Exception:                       # noqa: BLE001
                        pass
                    try:
                        old_ah.close()
                    except Exception:                       # noqa: BLE001
                        pass
                ah = AsyncHiFT(dec.hift, emit=_async_emit, max_pending=4, on_done=_on_hift_done)
                dec.hift = ah
                self._async_hift = ah
            orig_finish = dec.finish

            def _wrapped_finish(emit):
                self._drain_speech()
                if not self._abort.is_set():
                    return orig_finish(emit)

            dec.finish = _wrapped_finish
            return dec

        wt = WRITE_THRESHOLDS.get(direction, None)
        sess_kwargs = dict(
            device='cpu',
            speaker=engine._speaker,
            prompter=engine._prompter,
            chunk_ms=int(self.cfg['chunk_ms']),
            max_text_tokens=96,
            max_tail_steps=3,
            write_threshold=wt,
            acoustic_window_sec=10.0,
            anchor_sec=0.0,
            pin_talker_sos=True,
            flush_write_tail=True,
            dual=False,
            on_text=_handle_text,
            on_pcm=_handle_pcm,
            on_trace=_handle_trace,
            keep_source=False,
            on_source=lambda _w: None,
        )
        with engine._patch_scope():
            try:
                self.session = LiveSession(
                    engine._model, engine._tokenizer, engine._stream_ids, self.tgt_lang,
                    dual_thinker=True, **sess_kwargs,
                )
                self._dual_thinker_active = True
            except Exception as exc:                        # noqa: BLE001
                self.engine._log(f'  [warn] DualThinker 启动失败，回退单 Thinker：{exc}')
                self.session = LiveSession(
                    engine._model, engine._tokenizer, engine._stream_ids, self.tgt_lang,
                    dual_thinker=False, **sess_kwargs,
                )
                self._dual_thinker_active = False
            if self.gate is not None:
                self.session._awaiting_speech = True
            orig_new_decoder = self.session._new_decoder

            def _wrapped_new_decoder(*a, **kw):
                return _wrap_decoder(orig_new_decoder(*a, **kw))

            self.session._new_decoder = _wrapped_new_decoder
            _wrap_decoder(self.session.decoder)
            self.session._write_step = self._pipelined_write_step
        if engine._model is not None and getattr(engine._model, 'talker', None) is not None:
            engine._model.talker._abort_evt = self._abort
        if engine._keepalive is not None:
            from runtime.gpu_keepalive import BackgroundGPUKeepAlive
            self._ka_bg = BackgroundGPUKeepAlive(engine._keepalive)
            if engine._model is not None:
                engine._model._gpu_keeper = self._ka_bg
                if getattr(engine._model, 'talker', None) is not None:
                    engine._model.talker._gpu_keeper = self._ka_bg
            self._ka_bg.start()
        self._speech_thread = threading.Thread(
            target=self._speech_worker_loop, name='liv-speech-stage2', daemon=True,
        )
        self._speech_thread.start()
        torch.set_num_threads(int(self.cfg.get('torch_threads') or 2))

    def _put_speech(self, item) -> bool:
        while not self._abort.is_set():
            try:
                self._speech_q.put(item, timeout=0.05)
                return True
            except queue.Full:
                continue
        return False

    def _pipelined_write_step(self, emit):
        """Stage 1 WRITE: sample constrained translation delta & enqueue Talker+Flow to Stage 2."""
        sess = self.session
        max_tok = min(
            int(sess.max_text_tokens),
            max(0, int(sess.max_text_tokens) - (sess.tail_tokens if sess.src_done else 0)),
        )
        delta, out, term = self._sample_delta(
            sess.embeds, sess._thinker_forward, sess._tok_emb, self._pick_fn,
            sess.chunk_id, sess.eos_id, sess.wait_id,
            ban_above=sess.ban_above, temperature=1.0, top_p=0.0,
            max_tokens=max_tok,
            history=self._text_history[-24:],
            constrain=self._text_constrain,
        )
        sess.n_text += len(delta)
        if delta:
            self._text_history.extend(int(t) for t in delta)
            if len(self._text_history) > 64:
                del self._text_history[:-64]
        if sess.src_done:
            sess.tail_tokens += len(delta)
        sess._observe_caches()
        if not delta:
            pos = sess.talker.graph.pos if sess.talker.graph is not None else 0
            sess._trace(
                'SPEECH', 'Talker', text='', codes=0, cond_len=0, initial_input_len=0,
                first_q_len=None, forwards=0, single_q=0, q_total=0, mismatches=0,
                before=pos, after=pos, held=min(pos, sess.talker.graph.max_len) if sess.talker.graph else 0,
                capacity=sess.talker.graph.max_len if sess.talker.graph else 0,
                stop_reason='no_text_delta', code_start=sess.total_codes, code_end=sess.total_codes,
            )
            return [], term
        cond, piece = sess._translation_condition(delta, out)
        ref_snap = sess.reference.for_write()
        wid = int(sess.write_index)
        src_sec = float(sess.reference.consumed / 16000.0)
        src_done = bool(sess.src_done)
        st_th = getattr(getattr(sess, 'run', None), 'static', None)
        th_pos = int(st_th.pos) if st_th is not None else None
        if not self._abort.is_set():
            self._put_speech((
                'synth', cond.detach().clone(), piece, ref_snap,
                wid, src_sec, src_done, th_pos, emit,
            ))
        return ([piece] if piece else []), term

    def _speech_worker_loop(self):
        """Stage 2 worker: runs Talker+Flow on GPU.0 overlapping with next chunk's Encoder+Thinker."""
        while True:
            item = self._speech_q.get()
            kind = item[0]
            if kind == 'stop':
                return
            if kind == 'barrier':
                item[1].set()
                continue
            if kind == 'synth':
                if self._abort.is_set():
                    continue
                _k, cond, piece, ref_snap, wid, src_sec, src_done, th_pos, emit = item
                t0 = time.perf_counter()
                try:
                    self._run_speech_synth(cond, piece, ref_snap, wid, src_sec, src_done, th_pos, emit)
                except Exception as exc:                    # noqa: BLE001
                    self._speech_err = exc
                    if not self._abort.is_set():
                        self.engine._log(f'  [error] 语音合成线程异常：{type(exc).__name__}: {exc}')
                else:
                    if not self._abort.is_set():
                        self.metrics.write_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                        self.metrics.avail_mem_mb = _sys_avail_mb()
                        if self.on_metrics:
                            self.on_metrics(self.metrics.to_dict())

    def _run_speech_synth(self, cond, piece, ref_snap, wid, src_sec, src_done, th_pos, emit):
        import torch

        sess = self.session
        if sess is None or self._abort.is_set():
            return
        with torch.inference_mode():
            talker_start, _oldest, _prior_id, trace_start = sess._begin_talker_write(cond)
            decoded_start = len(sess.talker.decoded)
            tokens = sess.model.talker.stream_generate(
                sess.talker, cond_chunk=cond, max_speech_tokens=sess.max_speech_tokens,
                top_k=sess.talker_top_k, top_p=sess.talker_top_p,
            )
            sess.decoder.feed(tokens, ref_snap, emit)
            graph = sess.talker.graph
            codes = len(sess.talker.decoded) - decoded_start
            sess.total_codes += codes
            clen = int(cond.size(1))
            guard_reason = getattr(sess.talker, 'guard_stop_reason', None)
            entry = {
                'write_id': wid,
                'cond_len': clen,
                'codes': codes,
                'ratio': round(codes / max(1, clen), 2),
                'stop_reason': sess.talker.last_stop_reason,
                'guard_reason': guard_reason,
                'src_done': src_done,
                'talker_pos': int(graph.pos) if graph is not None else None,
                'thinker_pos': th_pos,
            }
            self.write_log.append(entry)
            if guard_reason:
                self.guard_triggers += 1
                log.warning(
                    'WRITE #%d triggered Talker guard=%s (cond=%d, codes=%d, talker_pos=%s)',
                    wid, guard_reason, clen, codes, entry['talker_pos'],
                )
            if sess.flush_write_tail and sess.talker.last_stop_reason == 'fill' and not self._abort.is_set():
                sess.decoder.flush_write(emit)
            if sess.talker_history is not None and sess.talker_history.maxlen:
                if sess.talker.last_stop_reason == 'fill':
                    sess.talker_history.append((cond.detach().clone(), sess.talker.decoded[decoded_start:]))
                else:
                    sess.talker_history.clear()
            del sess.talker.decoded[:-10]
            if sess.dual and graph is not None:
                graph.finish_write(sess.talker.last_stop_reason)
            if not self._abort.is_set():
                cur_pos = int(graph.pos) if graph is not None else 0
                reset_why = _should_reset_talker(cur_pos, piece, guard_reason)
                if reset_why is not None:
                    self._reset_talker_state()
                    self.talker_resets[reset_why] = self.talker_resets.get(reset_why, 0) + 1
                    entry['talker_reset'] = reset_why

    def _reset_talker_state(self):
        """Reset Talker KV/RoPE to pos=0 while keeping Flow's acoustic window & speaker ref intact."""
        sess = self.session
        if sess is None:
            return
        from model.model_si import TalkerStreamState
        graph = sess.talker.graph
        if graph is not None:
            graph.reset()
        pin_sos = bool(getattr(graph, 'pin_sos', True)) if graph is not None else True
        new_talker = TalkerStreamState(sess.model.talker, ring=True, pin_sos=pin_sos)
        new_talker.graph = graph
        sess.talker = new_talker
        sess.previous_talker_write = (0, None)
        if sess.talker_history is not None:
            sess.talker_history.clear()
        sess._sentence_reset_pending = False

    def _drain_speech(self, timeout: float = 60.0):
        t = self._speech_thread
        if t is None or not t.is_alive() or self._abort.is_set():
            return
        evt = threading.Event()
        if not self._put_speech(('barrier', evt)):
            return
        t_end = time.perf_counter() + float(timeout)
        while not evt.is_set() and not self._abort.is_set() and t.is_alive() and time.perf_counter() < t_end:
            evt.wait(0.05)

    def _stats_snapshot(self):
        enc = self.engine._ov_encoder
        enc_s = float(enc.stats.get('sec', 0.0)) if enc is not None else 0.0
        st_th = getattr(getattr(self.session, 'run', None), 'static', None)
        if st_th is None:
            th_s = 0.0
        elif hasattr(st_th, 'runners'):
            th_s = float(sum(sum(r.stats.get('sec', {}).values()) for r in st_th.runners))
        else:
            th_s = float(sum(st_th.stats.get('sec', {}).values()))
        hift = self.engine._ov_hift
        hift_s = (float(hift.stats.get('sec', 0.0)) + float(hift.stats.get('host_sec', 0.0))) if hift is not None else 0.0
        return enc_s, th_s, hift_s

    def _reset_silence(self):
        self._drain_speech()
        self._text_history.clear()
        if not self._abort.is_set():
            self.session.reset_after_silence()
        with self._pcm_lock:
            self._fade_pos = 0

    def request_abort(self):
        self._abort.set()

    def push_pcm(self, wav16: np.ndarray):
        if self._closed or self._abort.is_set():
            return
        with self._push_lock:
            if self._closed or self._abort.is_set():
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
                if self._abort.is_set():
                    break
                if ch is None:
                    self._reset_silence()
                    continue
                enc0, th0, hf0 = self._stats_snapshot()
                t0 = time.perf_counter()
                self.session.push(ch)
                dt = (time.perf_counter() - t0) * 1000.0
                enc1, th1, hf1 = self._stats_snapshot()
                d_enc = (enc1 - enc0) * 1000.0
                d_th = (th1 - th0) * 1000.0
                d_hf = (hf1 - hf0) * 1000.0
                if dt > 150.0 or d_enc > 1.0 or d_th > 1.0:
                    self.metrics.chunks += 1
                    if self._speech_thread is None:
                        self.metrics.write_ms = round(dt, 1)
                    if d_enc > 0.0:
                        self.metrics.encoder_ms = round(d_enc, 1)
                    if d_th > 0.0:
                        self.metrics.thinker_ms = round(d_th, 1)
                    if self._async_hift is None and d_hf > 0.0:
                        self.metrics.hift_ms = round(d_hf, 1)
                    self.metrics.avail_mem_mb = _sys_avail_mb()
                    if self.on_metrics and not self._abort.is_set():
                        self.on_metrics(self.metrics.to_dict())

    def finish(self):
        if self._closed:
            return
        try:
            with self._push_lock:
                if self._closed or self._abort.is_set():
                    return
                if self.gate is not None:
                    for ch in self.gate.push(np.empty(0, dtype=np.float32), final=True):
                        if self._abort.is_set():
                            break
                        if ch is None:
                            self._reset_silence()
                        else:
                            self.session.push(ch)
                if not self._abort.is_set():
                    self.session.finish()
                self._drain_speech()
                if self._async_hift is not None:
                    self._async_hift.drain()
        finally:
            self.close()

    def session_summary(self) -> dict:
        return {
            'direction': self.direction,
            'dual_thinker': self._dual_thinker_active,
            'chunks': self.metrics.chunks,
            'writes': self.metrics.writes,
            'waits': self.metrics.waits,
            'in_sec': self.metrics.in_sec,
            'out_sec': self.metrics.out_sec,
            'guard_triggers': self.guard_triggers,
            'talker_resets': dict(self.talker_resets),
            'write_log': list(self.write_log),
            'active_devices': dict(self.metrics.active_devices or {}),
            'keepalive': self._ka_stats,
        }

    def close(self):
        self._abort.set()
        if self._speech_thread is not None:
            while True:
                try:
                    self._speech_q.get_nowait()
                except queue.Empty:
                    break
            try:
                self._speech_q.put_nowait(('stop',))
            except queue.Full:
                pass
            if self._speech_thread is not threading.current_thread():
                self._speech_thread.join(timeout=5.0)
            self._speech_thread = None
        with self._push_lock:
            if self._closed:
                return
            self._closed = True
            model = getattr(self.engine, '_model', None)
            if model is not None:
                model._gpu_keeper = None
                talker = getattr(model, 'talker', None)
                if talker is not None:
                    talker._gpu_keeper = None
                    if getattr(talker, '_abort_evt', None) is self._abort:
                        talker._abort_evt = None
            if self._ka_bg is not None:
                try:
                    self._ka_bg.stop()
                except Exception:                           # noqa: BLE001
                    pass
                ka = getattr(self.engine, '_keepalive', None)
                if ka is not None:
                    try:
                        self._ka_stats = ka.take_stats()
                    except Exception:                       # noqa: BLE001
                        pass
                self._ka_bg = None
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
        self._frontends_speaker_mode = None
        self._keepalive = None

    def _log(self, msg: str):
        self.on_log(msg)

    def _has_device(self, dev_id: str) -> bool:
        return any(d['id'] == dev_id for d in self.available_devices)

    def _ensure_host_assets(self):
        if self._model is not None:
            return
        from transformers import AutoTokenizer
        from data.stream_tokens import register_stream_tokens, streaming_token_ids
        from export.upstream_load import load_flow_hift
        from model.base_model import VoxtralAudioProcessor
        from model.modeling_streaming_si import StreamingSIConfig
        from model.voxtral_compat import VoxtralEncoderConfig, VoxtralFeatureExtractor

        model_dir = self.cfg.get('model_dir') or os.path.join('models', 'LIVoice-Simul-4B')
        if not os.path.isabs(model_dir):
            model_dir = os.path.join(self.base_dir, model_dir)
        cfg_file = os.path.join(model_dir, 'config.json')
        if not os.path.isdir(model_dir) or not os.path.isfile(cfg_file):
            raise FileNotFoundError(
                f'未找到模型目录或 config.json：{model_dir}\n'
                f'请确认从 C:\\Users\\Trekker-PTL\\livoice_ov 启动，或在配置中指定正确的 model_dir。'
            )

        t0 = time.perf_counter()
        self._log(f'加载主机端轻量权重与 tokenizer：{model_dir}')
        cfg = StreamingSIConfig.from_pretrained(model_dir)
        tok = AutoTokenizer.from_pretrained(model_dir)
        register_stream_tokens(tok, capacity=int(cfg.vocab_size))
        stream_ids = streaming_token_ids(tok)
        if any(x is None or x < 0 for x in stream_ids):
            raise RuntimeError(f'流式特殊 token 注册失败：{stream_ids}')
        audio_processor = VoxtralAudioProcessor(VoxtralFeatureExtractor.from_pretrained(model_dir))
        enc_cfg = VoxtralEncoderConfig(**cfg.voxtral_audio_config)

        th_emb = _load_safetensor(model_dir, 'thinker_model.model.embed_tokens.weight')
        tk_txt = _load_safetensor(model_dir, 'talker_text_embed.weight', required=False)
        if tk_txt is None:
            tk_txt = th_emb.detach().clone()
        tk_emb = _load_safetensor(model_dir, 'talker.decoder.embed_tokens.weight')
        tk_head = _load_safetensor(model_dir, 'talker.llm_decoder.weight')

        talker_shell = _OVHostTalker(cfg, tk_emb, tk_head)
        self._model = _OVHostSI(cfg, th_emb, tk_txt, talker_shell, enc_cfg, audio_processor)
        self._tokenizer = tok
        self._stream_ids = tuple(int(x) for x in stream_ids)
        t1 = time.perf_counter()

        _, self._torch_hift, self._decoder_dir, _ = load_flow_hift(model_dir, keep=('hift',))
        t2 = time.perf_counter()
        avail = _sys_avail_mb()
        mem_s = f'，可用内存 {avail:.0f} MB' if avail is not None else ''
        self._log(f'主机端加载完成：embed/tok {t1 - t0:.2f}s + HiFT {t2 - t1:.2f}s{mem_s}')

    def _compile_stage(self, stage: str, ir_dir: str, device: str, ccfg: dict):
        from runtime.ov_encoder import OVVoxtralEncoder, compile_encoder
        from runtime.ov_flow import OVFlow
        from runtime.ov_hift import OVHiFT
        from runtime.ov_talker import OVTalkerBridge, load_meta as talker_meta, make_talker
        from runtime.ov_thinker import OVLmHead, compile_thinker

        if not os.path.isdir(ir_dir):
            raise FileNotFoundError(f'[{stage}] 未找到 IR 目录：{ir_dir}')

        t0 = time.perf_counter()
        if stage == 'encoder':
            try:
                comp = compile_encoder(ir_dir, device=device, config=ccfg, core=self.core)
            except Exception as exc:                        # noqa: BLE001
                if device.upper() == 'CPU':
                    raise
                msg = f'Encoder 在 {device} 编译失败（{exc}），已自动回退至 CPU'
                self._log(msg)
                self.warnings.append(msg)
                device = 'CPU'
                comp = compile_encoder(
                    ir_dir, device=device,
                    config=_fallback_compile_cfg(self.core, self.cfg, 'encoder', device),
                    core=self.core,
                )
            self._ov_encoder = OVVoxtralEncoder(compiled=comp)
            self._model.encode_audio_chunk = self._ov_encoder.encode_audio_chunk
        elif stage == 'thinker':
            try:
                self._ov_thinker_comp = compile_thinker(ir_dir, device=device, config=ccfg, core=self.core)
                self._ov_lm_head = OVLmHead(ir_dir, device=device, core=self.core, config=ccfg)
            except Exception as exc:                        # noqa: BLE001
                fb = 'GPU.0' if self._has_device('GPU.0') and device != 'GPU.0' else 'CPU'
                if device.upper() == fb:
                    raise
                fb_ir = ir_dir
                if fb == 'GPU.0':
                    cand = os.path.join(self.base_dir, self.cfg.get('ir_root') or 'ir', 'thinker_v5sf')
                    if os.path.isdir(cand):
                        fb_ir = cand
                msg = f'Thinker 在 {device} 编译失败（{exc}），已自动回退至 {fb}'
                self._log(msg)
                self.warnings.append(msg)
                fb_cfg = _fallback_compile_cfg(self.core, self.cfg, 'thinker', fb)
                self._ov_thinker_comp = compile_thinker(fb_ir, device=fb, config=fb_cfg, core=self.core)
                self._ov_lm_head = OVLmHead(fb_ir, device=fb, core=self.core, config=fb_cfg)
                ir_dir = fb_ir
                device = fb
            self._model.lm_head = self._ov_lm_head
        elif stage == 'talker':
            tm = talker_meta(ir_dir)
            fb_target = 'GPU.0' if self._has_device('GPU.0') and device != 'GPU.0' else 'CPU'
            lens = _talker_lens_for_device(tm, device)
            try:
                self._ov_talker_comp = make_talker(
                    ir_dir, device=device, config=ccfg, core=self.core,
                    lens=lens, fallback_device=fb_target,
                )
            except Exception as exc:                        # noqa: BLE001
                if device.upper() == fb_target:
                    raise
                msg = f'Talker 在 {device} 编译失败（{exc}），已自动回退至 {fb_target}'
                self._log(msg)
                self.warnings.append(msg)
                device = fb_target
                fb_cfg = _fallback_compile_cfg(self.core, self.cfg, 'talker', device)
                self._ov_talker_comp = make_talker(
                    ir_dir, device=device, config=fb_cfg, core=self.core,
                    lens=_talker_lens_for_device(tm, device), fallback_device=None,
                )
            actual_dev = self._ov_talker_comp['device']
            if actual_dev != device:
                msg = f'Talker 自检未通过（{device}），已自动回退至 {actual_dev}'
                self._log(msg)
                self.warnings.append(msg)
                bridge_cfg = _fallback_compile_cfg(self.core, self.cfg, 'talker', actual_dev)
                device = actual_dev
            else:
                bridge_cfg = ccfg
            try:
                self._ov_bridge = OVTalkerBridge(ir_dir, device=device, core=self.core, config=bridge_cfg)
            except Exception as exc:                        # noqa: BLE001
                if device.upper() == 'CPU':
                    raise
                msg = f'Talker Bridge 在 {device} 编译失败（{exc}），Bridge 已自动回退至 CPU'
                self._log(msg)
                self.warnings.append(msg)
                self._ov_bridge = OVTalkerBridge(
                    ir_dir, device='CPU', core=self.core,
                    config=_fallback_compile_cfg(self.core, self.cfg, 'talker', 'CPU'),
                )
            self._model.talker.decode_graph = _build_ov_talker_adapter(self._model.talker, self._ov_talker_comp)
            self._model._fuse_talker_condition = self._ov_bridge
        elif stage == 'flow':
            try:
                self._ov_flow = OVFlow(ir_dir, device=device, config=ccfg, core=self.core, buckets='lazy')
            except Exception as exc:                        # noqa: BLE001
                fb = 'GPU.0' if self._has_device('GPU.0') and device != 'GPU.0' else 'CPU'
                msg = f'Flow 在 {device} 编译失败（{exc}），已自动回退至 {fb}'
                self._log(msg)
                self.warnings.append(msg)
                fb_cfg = _fallback_compile_cfg(self.core, self.cfg, 'flow', fb)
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
                fb_cfg = _fallback_compile_cfg(self.core, self.cfg, 'hift', 'CPU')
                self._ov_hift = OVHiFT(ir_dir, self._torch_hift, device='CPU', config=fb_cfg, core=self.core,
                                       buckets='lazy', on_nan='fallback')
                device = 'CPU'
        self.compile_sec[stage] = round(time.perf_counter() - t0, 2)
        self.active_devices[stage] = device
        self._log(f'  [{stage}] {device} 编译完成 ({self.compile_sec[stage]}s) <- {ir_dir}')

    def _load_frontends(self):
        from runtime.ov_frontend import OVCampPlus, OVSileroVad, OVSourcePrompt

        want_spk = bool(self.cfg.get('speaker_follow', True)) and bool(self._decoder_dir)
        if self._frontends_speaker_mode != want_spk:
            if not want_spk:
                self._speaker = None
                self._prompter = None
            else:
                cp = os.path.join(self._decoder_dir, 'campplus.onnx')
                st = os.path.join(self._decoder_dir, 'speech_tokenizer_v3.onnx')
                if os.path.isfile(cp) and self._speaker is None:
                    try:
                        self._speaker = OVCampPlus(cp, device='CPU', core=self.core, threads=2)
                    except Exception as exc:                # noqa: BLE001
                        self._log(f'  [frontend] CAMPPlus 加载失败，已跳过音色提取：{exc}')
                        self._speaker = None
                if os.path.isfile(st) and self._prompter is None:
                    try:
                        self._prompter = OVSourcePrompt(st, device='CPU', core=self.core, threads=2)
                    except Exception as exc:                # noqa: BLE001
                        self._log(f'  [frontend] SourcePrompt 加载失败，已跳过源参考：{exc}')
                        self._prompter = None
            self._frontends_speaker_mode = want_spk
        if self._vad is None:
            try:
                self._vad = OVSileroVad(device='CPU', core=self.core)
            except Exception as exc:                        # noqa: BLE001
                self._log(f'  [frontend] SileroVAD 加载失败，已禁用静音重置：{exc}')
                self._vad = None

    def load(self, cfg: Optional[dict] = None, force: bool = False):
        import torch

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

            if self._keepalive is not None:
                for fn_name in ('close', 'stop'):
                    fn = getattr(self._keepalive, fn_name, None)
                    if callable(fn):
                        try:
                            fn()
                        except Exception:                   # noqa: BLE001
                            pass
                        break
                self._keepalive = None

            ka_ms = float(self.cfg.get('gpu_keepalive_ms') or 0.0)
            ka_g_raw = self.cfg.get('gpu_keepalive_guard_ms')
            ka_guard = float(25.0 if ka_g_raw is None else ka_g_raw)
            ka_dev = next(
                (self.active_devices.get(st, '') for st in ('talker', 'flow')
                 if str(self.active_devices.get(st, '')).upper().startswith('GPU')),
                None,
            )
            if ka_ms > 0 and ka_dev:
                from runtime.gpu_keepalive import GPUKeepAlive
                self._keepalive = GPUKeepAlive(
                    device=ka_dev,
                    core=self.core,
                    interval_ms=ka_ms,
                    guard_ms=ka_guard,
                    async_ping=True,
                )
                self._log(f'  GPU 异步保活已就绪：{ka_dev} (interval={ka_ms:.0f}ms, guard={ka_guard:.0f}ms)')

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
        """Temporarily route upstream LiveSession's thinker_static_runner / DualThinkerRunner / TalkerStreamState to OV."""
        import contextlib
        import inference.dual_thinker as dual_th
        import inference.infer_streaming as inf_s
        import inference.live_session as live_s
        from runtime.ov_thinker import make_thinker

        engine = self

        @contextlib.contextmanager
        def _ctx():
            orig_tsr = inf_s.thinker_static_runner
            orig_dual_tsr = dual_th.thinker_static_runner
            orig_dual_cls = dual_th.DualThinkerRunner
            orig_tss = live_s.TalkerStreamState

            def _ov_tsr(model, max_len=2048, graph_lens=(1, 9, 10), *, ring=False, slot=0):
                return make_thinker(engine._ov_thinker_comp)

            class _OVDualThinkerRunner(orig_dual_cls):
                def __init__(self, model, embeds, *, graph_lens=None, **limits):
                    if not limits:
                        limits = _dual_thinker_limits(int(engine._ov_thinker_comp['meta']['max_len']))
                    super().__init__(model, embeds, graph_lens=graph_lens, **limits)

            class _OVTalkerStreamState(orig_tss):
                def __init__(self, talker, prompt_tokens=None, dtype=None, device=None, cuda_graph=False,
                             max_len=2048, ring=False, pin_sos=False):
                    super().__init__(talker, prompt_tokens=prompt_tokens, dtype=dtype, device='cpu',
                                     cuda_graph=False, max_len=max_len, ring=ring, pin_sos=pin_sos)
                    if cuda_graph:
                        self.graph = talker.decode_graph(max_len=engine._ov_talker_comp['meta']['max_len'],
                                                         ring=True, pin_sos=pin_sos)

            inf_s.thinker_static_runner = _ov_tsr
            dual_th.thinker_static_runner = _ov_tsr
            dual_th.DualThinkerRunner = _OVDualThinkerRunner
            live_s.TalkerStreamState = _OVTalkerStreamState
            try:
                yield
            finally:
                inf_s.thinker_static_runner = orig_tsr
                dual_th.thinker_static_runner = orig_dual_tsr
                dual_th.DualThinkerRunner = orig_dual_cls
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
