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
from collections import deque
from contextlib import nullcontext
from dataclasses import asdict, dataclass
import re
from types import SimpleNamespace
from typing import Callable, Dict, List, Optional

import numpy as np

from runtime.device_config import (
    REPO_ROOT,
    STAGES,
    STAGE_LABELS,
    build_compile_configs,
    default_device_cache_dir,
    default_npu_cache_dir,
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
    enc_q: int = 0
    speech_q: int = 0
    hift_q: int = 0
    in_backlog_s: float = 0.0
    dropped_in_s: float = 0.0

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


_MAX_DECODER_YAML_CHARS = 1 << 20
_HIFT_DECODE_UNUSED = (
    'llm', 'mel_spec_transform1', 'hifigan',
    'parquet_opener', 'get_tokenizer', 'tokenize', 'filter',
    'resample', 'truncate', 'feat_extractor', 'compute_fbank',
    'compute_f0', 'parse_embedding', 'shuffle', 'sort', 'batch',
    'padding', 'data_pipeline', 'data_pipeline_gan',
)


def _load_host_hift_only(model_dir: str):
    """Instantiate ONLY CosyVoice3 HiFT host module from speech_decoder/hift.pt.

    Avoids loading the unused 1.33 GB flow.pt shard in OV runtime deployments
    (both slimmed customer MVP packages and full developer checkpoints).
    """
    import torch
    from export.upstream_load import cosy_path

    cosy_path()
    from model.hyperpyyaml_guard import load_hyperpyyaml_checked

    dec_dir = os.path.join(model_dir, 'speech_decoder')
    yaml_path = os.path.join(dec_dir, 'cosyvoice3.yaml')
    if not os.path.isfile(yaml_path):
        from model.speech_decoder import resolve_speech_decoder
        dec_dir, yaml_name = resolve_speech_decoder(model_dir, None, None)
        yaml_path = os.path.join(dec_dir, yaml_name)
    hift_path = os.path.join(dec_dir, 'hift.pt')
    if not os.path.isfile(hift_path):
        raise FileNotFoundError(f'未找到 HiFT 权重文件：{hift_path}')

    with open(yaml_path, encoding='utf-8') as f:
        yaml_text = f.read(_MAX_DECODER_YAML_CHARS + 1)
    if len(yaml_text) > _MAX_DECODER_YAML_CHARS:
        raise ValueError(f'声码器 yaml 过大（超过 {_MAX_DECODER_YAML_CHARS} 字符）：{yaml_path}')

    configs = load_hyperpyyaml_checked(
        yaml_text, source=yaml_path,
        overrides={
            'qwen_pretrain_path': os.path.join(dec_dir, 'CosyVoice-BlankEN'),
            'flow': None,
            **{name: None for name in _HIFT_DECODE_UNUSED},
        },
    )
    hift = configs['hift']
    sd = torch.load(hift_path, map_location='cpu', weights_only=True)
    hift.load_state_dict({k.replace('generator.', ''): v for k, v in sd.items()}, strict=True)
    return hift.to('cpu').eval(), dec_dir


def _snapshot_process_mem(core=None, gpu_dev: Optional[str] = None) -> dict:
    """Capture lightweight process + system + optional GPU memory snapshot."""
    out: dict = {'sys_avail_mb': _sys_avail_mb()}
    try:
        import psutil
        mi = psutil.Process().memory_info()
        priv = getattr(mi, 'private', None)
        out['rss_mb'] = round(mi.rss / (1024 * 1024), 1)
        out['private_mb'] = round((priv if priv is not None else mi.vms) / (1024 * 1024), 1)
        pk = getattr(mi, 'peak_wset', 0)
        out['peak_wset_mb'] = round(pk / (1024 * 1024), 1) if pk else None
    except Exception:                                       # noqa: BLE001
        pass
    if core is not None and gpu_dev and str(gpu_dev).upper().startswith('GPU'):
        try:
            st = core.get_property(gpu_dev, 'GPU_MEMORY_STATISTICS')
            out['gpu_mem_mb'] = round(sum(int(v) for v in dict(st).values()) / (1024 * 1024), 1)
        except Exception:                                   # noqa: BLE001
            pass
    return out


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
        # Restore upstream max hop (100 = 4.0 s) so 53-102 token WRITEs run a single Flow T600 call on GPU.0
        # instead of doubling GPU.0 Flow latency; BoundedCausalHiFT stays capped at context_frames=100 (2.0 s).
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
                 on_pcm_stamped: Optional[Callable[[np.ndarray, dict], None]] = None,
                 on_metrics: Optional[Callable[[dict], None]] = None):
        self.engine = engine
        self.direction = direction
        self.on_text = on_text
        self.on_pcm = on_pcm
        self.on_pcm_stamped = on_pcm_stamped
        self.on_metrics = on_metrics
        self.cfg = copy.deepcopy(engine.cfg)
        self.chunk_ms = int(self.cfg.get('chunk_ms') or 2560)
        self.chunk_samples = int(16000 * self.chunk_ms / 1000)
        self._buf = np.empty(0, dtype=np.float32)
        self._phase = 0.0
        self._idx = 0
        self._closed = False
        self.last_text_t_start_s: Optional[float] = None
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
        t_start = max(0.0, (self._idx - 1) * self.chunk_ms / 1000.0)
        self.last_text_t_start_s = round(t_start, 4)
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
        if self.on_pcm_stamped is not None:
            self.on_pcm_stamped(pcm, {'write_id': self._idx, 't_start': round(t_start, 4), 'sub_idx': 0})
        elif self.on_pcm:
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
            'silence_resets': 0,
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
        self._loading: bool = False
        self._load_stage: str = ''
        self._load_message: str = ''
        self._load_error: Optional[str] = None
        self._stage_states: Dict[str, str] = {s: 'pending' for s in STAGES}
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
            self._loading = False
            self._load_error = None
            self._load_stage = 'done'
            self._load_message = 'Mock 引擎已就绪'
            self._stage_states = {s: 'ready' for s in STAGES}
            self.on_log(f'[Mock] 引擎已就绪：{self.active_devices}')

    def reconfigure(self, new_cfg: dict) -> dict:
        with self._lock:
            avail_ids = [d['id'] for d in self.available_devices]
            self.cfg, self.warnings = validate_config(new_cfg, available_ids=avail_ids)
            self.active_devices = dict(self.cfg['devices'])
            save_config(self.cfg)
            self._loaded = True
            self._loading = False
            self._load_error = None
            self._load_stage = 'done'
            self._load_message = 'Mock 引擎已就绪'
            self._stage_states = {s: 'ready' for s in STAGES}
            self.on_log(f'[Mock] 已更新设备配置：{self.active_devices}')
            return self.status_dict()

    def create_session(self, *, direction: Optional[str] = None,
                       on_text: Optional[Callable[[str], None]] = None,
                       on_pcm: Optional[Callable[[np.ndarray], None]] = None,
                       on_pcm_stamped: Optional[Callable[[np.ndarray, dict], None]] = None,
                       on_metrics: Optional[Callable[[dict], None]] = None) -> MockStreamHandle:
        if not self._loaded:
            self.load()
        return MockStreamHandle(
            self,
            direction=direction or self.cfg.get('direction', 'en2zh'),
            on_text=on_text,
            on_pcm=on_pcm,
            on_pcm_stamped=on_pcm_stamped,
            on_metrics=on_metrics,
        )

    def status_dict(self) -> dict:
        return {
            'loaded': self._loaded,
            'loading': bool(self._loading),
            'load_stage': str(self._load_stage),
            'load_message': str(self._load_message),
            'load_error': self._load_error,
            'stage_states': dict(self._stage_states),
            'mock': True,
            'config': copy.deepcopy(self.cfg),
            'active_devices': dict(self.active_devices),
            'warnings': list(self.warnings),
            'compile_sec': dict(self.compile_sec),
            'available_devices': list(self.available_devices),
            'ir_paths': resolve_ir_paths(self.cfg, self.base_dir),
        }


_GREETING_ONLY_RE = re.compile(
    r'^\s*(?:hello|hi|hey|welcome|good\s+(?:morning|afternoon|evening))'
    r'(?:\s*,?\s*(?:everyone|everybody|all|folks|guys|friends|ladies\s+and\s+gentlemen))?'
    r'\s*[!.,。！，？?]*\s*$',
    re.IGNORECASE,
)
_GREETING_ZH_RE = re.compile(r'^\s*(?:大家好|各位好|欢迎大家|嗨大家好)\s*[!.,。！，？?]*\s*$')


def _is_hallucinated_greeting(piece: str) -> bool:
    """Return True if piece is strictly a standalone greeting (no substantive words)."""
    s = (piece or '').strip()
    if not s or len(s) > 48:
        return False
    return bool(_GREETING_ONLY_RE.match(s) or _GREETING_ZH_RE.match(s))


def is_noise_burst(arr: np.ndarray, sr: int = 24000) -> bool:
    """True when >=50% of 20 ms frames look like broadband static (loud + high zero-crossing rate).

    Measured on the HiFT static bursts: rms~0.4, peak 0.99, zcr 0.35-0.5. Normal TTS speech sits at
    rms 0.02-0.15 with zcr <0.2, so the thresholds leave a wide margin.
    """
    a = np.asarray(arr, dtype=np.float32).reshape(-1)
    fl = max(1, int(sr * 0.02))
    n = a.size // fl
    if n < 5:
        return False
    fr = a[:n * fl].reshape(n, fl)
    rms = np.sqrt(np.mean(fr * fr, axis=1))
    sgn = np.signbit(fr)
    zcr = np.mean(sgn[:, 1:] != sgn[:, :-1], axis=1)
    return bool(np.mean((rms > 0.22) & (zcr > 0.30)) >= 0.5)


_PIECE_STRIP_RE = re.compile(r'[\W_]+', re.UNICODE)


def _norm_piece(piece: str) -> str:
    return _PIECE_STRIP_RE.sub('', (piece or '').lower())


def is_repeated_piece(piece: str, recent: List[str], min_chars: int = 10) -> bool:
    """True if piece repeats a recent piece or is itself a k-fold repetition of a substring."""
    s = _norm_piece(piece)
    if len(s) < min_chars:
        return False
    for r in recent:
        if s == r or (len(r) >= min_chars and (s in r or r in s) and min(len(s), len(r)) >= 0.8 * max(len(s), len(r))):
            return True
    for k in (2, 3, 4):
        if len(s) % k == 0:
            u = len(s) // k
            if u >= 6 and s == s[:u] * k:
                return True
    return False


class _LiveSilenceGate:
    """Calibrated Silero VAD gate for live playback (avoids BGM/pause false resets).

    Upstream SilenceResetGate uses module constants (0.03/0.08/3.0s) suited for
    clean studio turns. Live videos with BGM/natural pauses need slightly stricter
    onset/voice thresholds and a longer silence reset window without editing third_party/.
    """

    ONSET_THRESHOLD = 0.25
    VOICE_THRESHOLD = 0.15
    PREROLL_FRAMES = 10
    SILENCE_RESET_SEC = 6.0

    def __init__(self, detector, *,
                 onset_threshold: float = ONSET_THRESHOLD,
                 voice_threshold: float = VOICE_THRESHOLD,
                 silence_reset_sec: float = SILENCE_RESET_SEC,
                 preroll_frames: int = PREROLL_FRAMES):
        from inference.realtime_protocol import IN_RATE
        from inference.silero_vad import FRAME

        self._frame = int(FRAME)
        self.onset_threshold = float(onset_threshold)
        self.voice_threshold = float(voice_threshold)
        self.silence_samples = round(float(silence_reset_sec) * int(IN_RATE))
        self.detector = detector
        detector.reset()
        self.tail = np.empty(0, dtype=np.float32)
        maxlen = int(preroll_frames) + 2
        self.history = deque(maxlen=maxlen)
        self._hist_scores = deque(maxlen=maxlen)
        self.active = self.onset = self.voiced = False
        self.candidate = None
        self._cand_score = 0.0
        self.quiet = 0
        self._cur_max_score = 0.0
        self.last_chunk_max_score = 0.0

    def _accept(self, frame, voiced, score, parts):
        self.voiced = voiced
        if voiced:
            self.quiet = 0
        remaining = self.silence_samples - self.quiet
        if voiced or frame.size < remaining:
            parts.append(frame)
            if score > self._cur_max_score:
                self._cur_max_score = score
            if not voiced:
                self.quiet += frame.size
            return

        # Sample-accurate silence reset boundary inside a 32 ms Silero frame.
        if remaining > 0:
            parts.append(frame[:remaining])
            if score > self._cur_max_score:
                self._cur_max_score = score
        if parts:
            self.last_chunk_max_score = float(self._cur_max_score)
            self._cur_max_score = 0.0
            yield np.concatenate(parts)
            parts.clear()
        self.active = False
        self.quiet = 0
        if remaining < frame.size:
            self.history.append(frame[remaining:].copy())
            self._hist_scores.append(score)
        yield None

    def push(self, samples, *, final=False):
        audio = np.concatenate((self.tail, samples)) if self.tail.size else samples
        end = audio.size if final else (audio.size // self._frame) * self._frame
        self.tail = audio[end:].copy()
        parts = []
        self._cur_max_score = 0.0
        for offset in range(0, end, self._frame):
            frame = audio[offset:min(offset + self._frame, end)]
            query = frame if frame.size == self._frame else np.pad(frame, (0, self._frame - frame.size))
            score = float(self.detector.score(query))
            strong = score >= self.voice_threshold

            if self.candidate is not None:
                cand, cand_score, self.candidate = self.candidate, self._cand_score, None
                yield from self._accept(cand, strong, cand_score, parts)
            if not self.active:
                self.history.append(frame.copy())
                self._hist_scores.append(score)
                if self.onset and score >= self.onset_threshold:
                    parts.extend(self.history)
                    if self._hist_scores:
                        self._cur_max_score = max(self._cur_max_score, max(self._hist_scores))
                    self.history.clear()
                    self._hist_scores.clear()
                    self.active, self.onset, self.voiced = True, False, strong
                else:
                    self.onset = score >= self.onset_threshold
            elif strong and not self.voiced:
                self.candidate = frame.copy()
                self._cand_score = score
            else:
                yield from self._accept(frame, strong, score, parts)

        if final and self.candidate is not None:
            cand, cand_score, self.candidate = self.candidate, self._cand_score, None
            yield from self._accept(cand, False, cand_score, parts)
        if parts:
            self.last_chunk_max_score = float(self._cur_max_score)
            self._cur_max_score = 0.0
            yield np.concatenate(parts)


class OVStreamHandle:
    """Wraps upstream LiveSession configured with OpenVINO backends and AsyncHiFT."""

    def __init__(self, engine: 'OVLiveEngine', *, direction: str,
                 on_text: Optional[Callable[[str], None]] = None,
                 on_pcm: Optional[Callable[[np.ndarray], None]] = None,
                 on_pcm_stamped: Optional[Callable[[np.ndarray, dict], None]] = None,
                 on_metrics: Optional[Callable[[dict], None]] = None):
        import torch
        from inference.infer_common import _pick, sample_delta
        from inference.infer_streaming import repeat_constraint
        from inference.live_session import LiveSession
        from inference.realtime_protocol import WRITE_THRESHOLDS
        from runtime.async_hift import AsyncHiFT

        self.engine = engine
        self.cfg = copy.deepcopy(engine.cfg)
        self.direction = direction
        self.tgt_lang = direction.split('2')[-1] if '2' in direction else 'zh'
        self.on_text = on_text
        self.on_pcm = on_pcm
        self.on_pcm_stamped = on_pcm_stamped
        self.on_metrics = on_metrics
        self._enc_chunk_start_s: Optional[float] = None
        self._pending_write_t_start_s: Optional[float] = None
        self.last_text_t_start_s: Optional[float] = None
        self._cur_write_meta: dict = {'write_id': 0, 't_start': 0.0}
        self._write_pcm_sub: Dict[int, int] = {}
        self._closed = False
        self._abort = threading.Event()
        self._push_lock = threading.Lock()
        self._thinker_q: 'queue.Queue' = queue.Queue(maxsize=1)
        self._thinker_thread: Optional[threading.Thread] = None
        self._thinker_err: Optional[Exception] = None
        self._speech_q: 'queue.Queue' = queue.Queue(maxsize=1)
        self._speech_thread: Optional[threading.Thread] = None
        self._speech_err: Optional[Exception] = None
        self._precomputed_feats = None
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
        self.silence_resets = 0
        self._just_reset_silence = False
        self._cur_chunk_vad_max = 1.0
        self.talker_resets: Dict[str, int] = {'guard': 0, 'sentence': 0, 'hard': 0}
        self._session_t0 = time.perf_counter()
        self.chunk_log: List[dict] = []
        self.speech_log: List[dict] = []
        self.hift_log: List[dict] = []
        self.text_events: List[tuple] = []
        self.pcm_events: List[tuple] = []
        self.dual_thinker_handoffs: int = 0
        self._last_th_pos: Optional[int] = None
        self._chunk_idx: int = 0
        self._t_step = 0.0
        self.metrics = LiveMetrics(
            chunk_ms=int(self.cfg['chunk_ms']),
            active_devices=dict(engine.active_devices),
        )
        self.gate = _LiveSilenceGate(engine._vad) if engine._vad is not None else None

        def _handle_text(delta: str):
            if delta:
                self.text_events.append((
                    round(time.perf_counter() - self._session_t0, 4),
                    round(self._in_samples / 16000.0, 3),
                    len(delta),
                ))
            if self.on_text and delta:
                self.on_text(delta)

        def _handle_pcm(samples, meta=None):
            arr = np.asarray(samples, dtype=np.float32).reshape(-1)
            if arr.size:
                self.pcm_events.append((
                    round(time.perf_counter() - self._session_t0, 4),
                    round(self._in_samples / 16000.0, 3),
                    int(arr.size),
                ))
                wid = 0
                ts = max(0.0, self._in_samples / 16000.0 - float(self.cfg.get('chunk_ms') or 2560) / 1000.0)
                if isinstance(meta, tuple) and len(meta) >= 2:
                    wid, ts = int(meta[0]), float(meta[1])
                elif isinstance(meta, int):
                    wid = int(meta)
                    ts = float(self._cur_write_meta.get('t_start', ts))
                elif isinstance(meta, dict):
                    wid = int(meta.get('write_id', 0))
                    ts = float(meta.get('t_start', ts))
                else:
                    wid = int(self._cur_write_meta.get('write_id', 0))
                    ts = float(self._cur_write_meta.get('t_start', ts))
                if arr.size >= 2400 and is_noise_burst(arr):
                    self.noise_blocks = getattr(self, 'noise_blocks', 0) + 1
                    rms = float(np.sqrt(np.mean(arr * arr)))
                    sgn = np.signbit(arr)
                    zcr = float(np.mean(sgn[1:] != sgn[:-1])) if arr.size > 1 else 0.0
                    self.engine._log(
                        f'  [guard] 检测到广频带静电噪声块，已静音替换 '
                        f'(wid={wid}, dur={arr.size / 24000.0:.2f}s, rms={rms:.3f}, zcr={zcr:.3f}, count={self.noise_blocks})'
                    )
                    arr = np.zeros_like(arr)
                with self._pcm_lock:
                    if self._fade_pos < _FADE_IN_24K.size:
                        n = min(arr.size, _FADE_IN_24K.size - self._fade_pos)
                        arr = arr.copy()
                        arr[:n] *= _FADE_IN_24K[self._fade_pos:self._fade_pos + n]
                        self._fade_pos += n
                    self._out_samples += int(arr.size)
                    self.metrics.out_sec = round(self._out_samples / 24000.0, 2)
                    sub_idx = self._write_pcm_sub.get(wid, 0)
                    self._write_pcm_sub[wid] = sub_idx + 1
                if self.on_pcm_stamped is not None:
                    self.on_pcm_stamped(arr, {'write_id': wid, 't_start': round(ts, 4), 'sub_idx': sub_idx})
                if self.on_pcm:
                    self.on_pcm(arr)

        def _async_emit(chunk):
            if chunk is None:
                return
            arr = chunk.detach().float().cpu().numpy().reshape(-1)
            if arr.size:
                ah = getattr(self, '_async_hift', None)
                active_tag = getattr(ah, '_active_tag', None) if ah is not None else None
                _handle_pcm(arr, meta=active_tag)

        def _on_hift_done(_tag, t_sub, t_start, t_end, n_samples, _tail):
            hf_ms = round((t_end - t_start) * 1000.0, 1)
            self.metrics.hift_ms = hf_ms
            self.hift_log.append({
                'submit_wall_s': round(t_sub - self._session_t0, 4),
                'start_wall_s': round(t_start - self._session_t0, 4),
                'end_wall_s': round(t_end - self._session_t0, 4),
                'queue_ms': round(max(0.0, (t_start - t_sub) * 1000.0), 1),
                'hift_ms': hf_ms,
                'n_samples': int(n_samples),
            })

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
            # Keep BoundedCausalHiFT causal left context at 2.0 s (100 frames) instead of
            # inheriting acoustic_window_sec=10.0 s (500 frames), cutting HiFT CPU bucket 640->256.
            raw_hift = getattr(dec, 'hift', None)
            if raw_hift is not None and hasattr(raw_hift, 'context_frames'):
                if int(raw_hift.context_frames) > 100:
                    raw_hift.context_frames = 100
                if hasattr(raw_hift, 'capacity_frames'):
                    raw_hift.capacity_frames = min(int(raw_hift.capacity_frames), 3100)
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
                ah = AsyncHiFT(dec.hift, emit=_async_emit, max_pending=2, on_done=_on_hift_done)
                dec.hift = ah
                self._async_hift = ah
            orig_finish = dec.finish

            def _wrapped_finish(emit):
                self._drain_speech()
                if not self._abort.is_set():
                    return orig_finish(emit)

            dec.finish = _wrapped_finish
            return dec

        self._handle_pcm_cb = _handle_pcm

        wt = WRITE_THRESHOLDS.get(direction, None)
        sess_kwargs = dict(
            device='cpu',
            speaker=engine._speaker,
            prompter=engine._prompter,
            chunk_ms=int(self.cfg['chunk_ms']),
            max_text_tokens=64,
            max_speech_tokens=300,
            max_tail_steps=3,
            write_threshold=wt,
            acoustic_window_sec=10.0,
            anchor_sec=0.0,
            reference_refresh_sec=15.0,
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
            self.session._feed_source_step = self._pipelined_feed_source_step
            self.session._write_step = self._pipelined_write_step
        # Stage 0 Encoder state lives outside LiveSession so CPU E-core encoding overlaps NPU Thinker.
        from model.base_model import VoxtralStreamCache, VoxtralWaveformStream
        from transformers import DynamicCache
        self._enc_wave = VoxtralWaveformStream(engine._model.audio_processor)
        self._enc_mel_pending = torch.zeros(128, 0)
        self._enc_pending_src = np.empty(0, dtype=np.float32)
        self._enc_vcache = VoxtralStreamCache(bounded_cache=False, rebase_at=16384)
        self._enc_vcache.past_key_values = DynamicCache(
            config=engine._model.audio_encoder.encoder.config
        )
        self._enc_chunk_mel = int(self.session.chunk_mel)
        self._enc_vad_max = 0.0
        self._enc_has_audio = False
        self._enc_chunk_start_s = None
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
        self._thinker_thread = threading.Thread(
            target=self._thinker_worker_loop, name='liv-thinker-stage1', daemon=True,
        )
        self._thinker_thread.start()
        torch.set_num_threads(int(self.cfg.get('torch_threads') or 2))

    def _put_thinker(self, item) -> bool:
        while not self._abort.is_set():
            try:
                self._thinker_q.put(item, timeout=0.05)
                return True
            except queue.Full:
                continue
        return False

    def _drain_thinker(self, timeout: float = 60.0):
        t = getattr(self, '_thinker_thread', None)
        q = getattr(self, '_thinker_q', None)
        if t is None or q is None or not t.is_alive() or self._abort.is_set():
            return
        evt = threading.Event()
        if not self._put_thinker(('barrier', evt)):
            return
        t_end = time.perf_counter() + float(timeout)
        while not evt.is_set() and not self._abort.is_set() and t.is_alive() and time.perf_counter() < t_end:
            evt.wait(0.05)

    def _emit_session_pcm(self, chunk):
        sess = self.session
        audio = chunk.detach().float().cpu().numpy().reshape(-1)
        if audio.size:
            if sess is not None:
                sess._observe_caches()
                if not sess.src_done:
                    sess.last_live_pcm_sec = sess.reference.consumed / 16000
                    if sess._both_full():
                        sess.pcm_after_eviction += audio.size
            cb = getattr(self, '_handle_pcm_cb', None)
            if cb is not None:
                cb(audio)
            elif self.on_pcm is not None:
                self.on_pcm(audio)

    def _reset_stage0_encoder(self):
        import torch
        from model.base_model import VoxtralStreamCache
        from transformers import DynamicCache

        if getattr(self, '_enc_wave', None) is not None:
            self._enc_wave.reset()
        self._enc_mel_pending = torch.zeros(128, 0)
        self._enc_pending_src = np.empty(0, dtype=np.float32)
        vcache = getattr(self, '_enc_vcache', None)
        if vcache is not None:
            vcache.reset()
            vcache.past_key_values = DynamicCache(
                config=self.engine._model.audio_encoder.encoder.config
            )
        else:
            self._enc_vcache = VoxtralStreamCache(bounded_cache=False, rebase_at=16384)
            self._enc_vcache.past_key_values = DynamicCache(
                config=self.engine._model.audio_encoder.encoder.config
            )
        self._enc_vad_max = 0.0
        self._enc_has_audio = False
        self._enc_chunk_start_s = None

    def _pipelined_feed_source_step(self, mel_frames, is_last):
        import torch

        sess = self.session
        n_mel = int(mel_frames.size(-1))
        n_source = (
            sess.pending_source.size
            if is_last
            else min(n_mel * sess.wave.hop_length, sess.pending_source.size)
        )
        sess.reference.advance(sess.pending_source[:n_source])
        sess.pending_source = sess.pending_source[n_source:]
        sess.embeds.append(sess._tok_emb(sess.chunk_id))
        if n_mel > 0:
            feats = self._precomputed_feats
            self._precomputed_feats = None
            if feats is None:
                mel = mel_frames.unsqueeze(0).to(sess.device)
                feats, sess.vcache = sess.model.encode_audio_chunk(mel, cache=sess.vcache)
            if feats.size(1) > 0:
                pad_ids = torch.full((1, int(feats.size(1))), sess.audio_pad_id, device=sess.device)
                filled = sess.model.inject_audio_features(
                    pad_ids, sess.model.thinker.embed_tokens(pad_ids), [feats[0]])
                sess.embeds.append(filled.to(sess.dtype))
        if is_last and not sess.src_done:
            sess.embeds.append(sess._tok_emb(sess.src_end_id))
            sess.src_done = True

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
        recent = getattr(self, '_recent_pieces', None)
        if recent is None:
            recent = self._recent_pieces = deque(maxlen=4)
        if is_repeated_piece(piece, list(recent)):
            self.dup_pieces_dropped = getattr(self, 'dup_pieces_dropped', 0) + 1
            self.engine._log(f'  [guard] 跳过重复译句 (第 {self.dup_pieces_dropped} 次)')
            return [], term
        if _norm_piece(piece):
            recent.append(_norm_piece(piece))
        if (
            (self.metrics.writes >= 2 or self._just_reset_silence)
            and self._cur_chunk_vad_max < 0.20
            and _is_hallucinated_greeting(piece)
        ):
            self.engine._log(
                f'  [guard] 忽略低人声段幻觉问候 (vad_max={self._cur_chunk_vad_max:.2f}): {piece!r}'
            )
            return [], term
        ref_snap = sess.reference.for_write()
        wid = int(sess.write_index)
        src_sec = float(sess.reference.consumed / 16000.0)
        src_done = bool(sess.src_done)
        st_th = getattr(getattr(sess, 'run', None), 'static', None)
        th_pos = int(st_th.pos) if st_th is not None else None
        if th_pos is not None:
            if self._last_th_pos is not None and th_pos < self._last_th_pos:
                self.dual_thinker_handoffs += 1
            self._last_th_pos = th_pos
        if not self._abort.is_set():
            enqueue_wall_s = time.perf_counter() - self._session_t0
            pend_ts = getattr(self, '_pending_write_t_start_s', None)
            if pend_ts is not None:
                write_t_start_s = float(pend_ts)
                self._pending_write_t_start_s = None
            else:
                write_t_start_s = max(0.0, self._in_samples / 16000.0 - float(self.cfg.get('chunk_ms') or 2560) / 1000.0)
            self.last_text_t_start_s = round(write_t_start_s, 4)
            self._put_speech((
                'synth', cond.detach().clone(), piece, ref_snap,
                wid, src_sec, src_done, th_pos, emit, enqueue_wall_s, write_t_start_s,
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
                if len(item) >= 11:
                    _k, cond, piece, ref_snap, wid, src_sec, src_done, th_pos, emit, enqueue_wall_s, write_t_start_s = item[:11]
                    call_kwargs = {'enqueue_wall_s': enqueue_wall_s, 'write_t_start_s': write_t_start_s}
                elif len(item) >= 10:
                    _k, cond, piece, ref_snap, wid, src_sec, src_done, th_pos, emit, enqueue_wall_s = item[:10]
                    call_kwargs = {'enqueue_wall_s': enqueue_wall_s}
                else:
                    _k, cond, piece, ref_snap, wid, src_sec, src_done, th_pos, emit = item
                    call_kwargs = {}
                t0 = time.perf_counter()
                try:
                    self._run_speech_synth(
                        cond, piece, ref_snap, wid, src_sec, src_done, th_pos, emit,
                        **call_kwargs,
                    )
                except Exception as exc:                    # noqa: BLE001
                    self._speech_err = exc
                    if not self._abort.is_set():
                        self.engine._log(f'  [error] 语音合成线程异常：{type(exc).__name__}: {exc}')
                else:
                    if not self._abort.is_set():
                        self.metrics.write_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                        self._refresh_queue_metrics()
                        self.metrics.avail_mem_mb = _sys_avail_mb()
                        if self.on_metrics:
                            self.on_metrics(self.metrics.to_dict())

    def _run_speech_synth(self, cond, piece, ref_snap, wid, src_sec, src_done, th_pos, emit,
                          enqueue_wall_s: Optional[float] = None,
                          write_t_start_s: Optional[float] = None):
        import torch

        sess = self.session
        if sess is None or self._abort.is_set():
            return
        ts = (
            float(write_t_start_s)
            if write_t_start_s is not None
            else max(0.0, float(src_sec) - float(self.cfg.get('chunk_ms') or 2560) / 1000.0)
        )
        self._cur_write_meta = {'write_id': int(wid), 't_start': round(ts, 4)}
        ah = getattr(self, '_async_hift', None)
        if ah is not None:
            ah.tag = (int(wid), round(ts, 4))
        t_base = getattr(self, '_session_t0', time.perf_counter())
        start_wall_s = time.perf_counter() - t_base
        enq_s = start_wall_s if enqueue_wall_s is None else float(enqueue_wall_s)
        first_pcm_wall: List[Optional[float]] = [None]

        def _timed_emit(samples):
            if first_pcm_wall[0] is None and samples is not None:
                try:
                    if len(samples) > 0:
                        first_pcm_wall[0] = round(time.perf_counter() - t_base, 4)
                except Exception:                           # noqa: BLE001
                    first_pcm_wall[0] = round(time.perf_counter() - t_base, 4)
            return emit(samples)

        with torch.inference_mode():
            talker_start, _oldest, _prior_id, trace_start = sess._begin_talker_write(cond)
            decoded_start = len(sess.talker.decoded)
            tokens = sess.model.talker.stream_generate(
                sess.talker, cond_chunk=cond, max_speech_tokens=sess.max_speech_tokens,
                top_k=sess.talker_top_k, top_p=sess.talker_top_p,
            )
            sess.decoder.feed(tokens, ref_snap, _timed_emit)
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
                sess.decoder.flush_write(_timed_emit)
            if sess.talker_history is not None and sess.talker_history.maxlen:
                if sess.talker.last_stop_reason == 'fill':
                    sess.talker_history.append((cond.detach().clone(), sess.talker.decoded[decoded_start:]))
                else:
                    sess.talker_history.clear()
            del sess.talker.decoded[:-10]
            if sess.dual and graph is not None:
                graph.finish_write(sess.talker.last_stop_reason)
            reset_why = None
            if not self._abort.is_set():
                cur_pos = int(graph.pos) if graph is not None else 0
                reset_why = _should_reset_talker(cur_pos, piece, guard_reason)
                if reset_why is not None:
                    self._reset_talker_state()
                    self.talker_resets[reset_why] = self.talker_resets.get(reset_why, 0) + 1
                    entry['talker_reset'] = reset_why
            end_wall_s = time.perf_counter() - t_base
            if not hasattr(self, 'speech_log'):
                self.speech_log = []
            self.speech_log.append({
                'write_id': wid,
                'src_sec': round(float(src_sec), 3),
                't_start_s': round(ts, 4),
                'cond_len': clen,
                'codes': codes,
                'enqueue_wall_s': round(enq_s, 4),
                'start_wall_s': round(start_wall_s, 4),
                'end_wall_s': round(end_wall_s, 4),
                'queue_wait_ms': round(max(0.0, (start_wall_s - enq_s) * 1000.0), 1),
                'write_ms': round(max(0.0, (end_wall_s - start_wall_s) * 1000.0), 1),
                'first_pcm_wall_s': first_pcm_wall[0],
                'guard_reason': guard_reason,
                'talker_reset_reason': reset_why,
                'thinker_pos': th_pos,
                'talker_pos': entry['talker_pos'],
            })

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

    def _refresh_queue_metrics(self):
        tq = getattr(self, '_thinker_q', None)
        sq = getattr(self, '_speech_q', None)
        ah = getattr(self, '_async_hift', None)
        self.metrics.enc_q = tq.qsize() if tq is not None else 0
        self.metrics.speech_q = sq.qsize() if sq is not None else 0
        self.metrics.hift_q = ah.q.qsize() if ah is not None else 0

    def _thinker_worker_loop(self):
        """Stage 1 worker: runs NPU Thinker overlapping with Stage 0 Encoder (CPU) and Stage 2 Talker+Flow (GPU.0)."""
        import torch

        while True:
            item = self._thinker_q.get()
            kind = item[0]
            if kind == 'stop':
                return
            if kind == 'barrier':
                item[1].set()
                continue
            if kind == 'silence_reset':
                if not self._abort.is_set():
                    try:
                        self._reset_silence()
                    except Exception as exc:                # noqa: BLE001
                        self._thinker_err = exc
                        self.engine._log(f'  [error] Thinker 静音重置异常：{type(exc).__name__}: {exc}')
                continue
            if kind == 'chunk':
                if self._abort.is_set():
                    continue
                if len(item) >= 8:
                    _k, src_slice, mel_chunk, feats, enc_ms, audio_in_s, vad_max, chunk_t_start_s = item[:8]
                else:
                    _k, src_slice, mel_chunk, feats, enc_ms, audio_in_s, vad_max = item[:7]
                    _cm = (getattr(self, 'cfg', None) or {}).get('chunk_ms') or 2560
                    chunk_t_start_s = max(0.0, float(audio_in_s) - float(_cm) / 1000.0)
                try:
                    self._run_thinker_chunk(src_slice, mel_chunk, feats, enc_ms, audio_in_s, vad_max, chunk_t_start_s=chunk_t_start_s)
                except Exception as exc:                    # noqa: BLE001
                    self._thinker_err = exc
                    if not self._abort.is_set():
                        self.engine._log(f'  [error] Thinker 线程异常：{type(exc).__name__}: {exc}')
                continue
            if kind == 'finish':
                if self._abort.is_set():
                    continue
                _k, rem_src, rem_mel, rem_feats, vad_max = item
                try:
                    sess = self.session
                    if sess is None:
                        continue
                    has_rem_mel = rem_mel is not None and int(rem_mel.size(-1)) > 0
                    has_rem_src = rem_src is not None and int(rem_src.size) > 0
                    if sess._awaiting_speech and not has_rem_mel and not has_rem_src:
                        sess.finish()
                    else:
                        self._cur_chunk_vad_max = float(vad_max)
                        if has_rem_src:
                            sess._awaiting_speech = False
                            sess.pending_source = np.concatenate((sess.pending_source, rem_src))
                        if has_rem_mel:
                            sess.mel_pending = torch.cat([sess.mel_pending, rem_mel.cpu()], dim=-1)
                        self._precomputed_feats = rem_feats
                        try:
                            with torch.inference_mode():
                                sess._drain(True)
                        finally:
                            self._precomputed_feats = None
                        sess.finish()
                except Exception as exc:                    # noqa: BLE001
                    self._thinker_err = exc
                    if not self._abort.is_set():
                        self.engine._log(f'  [error] Thinker 收尾异常：{type(exc).__name__}: {exc}')

    def _run_thinker_chunk(self, src_slice, mel_chunk, feats, enc_ms: float,
                           audio_in_s: float, vad_max: float,
                           chunk_t_start_s: Optional[float] = None):
        import torch

        sess = self.session
        if sess is None or self._abort.is_set() or sess.stop is not None:
            return
        if getattr(self, '_pending_write_t_start_s', None) is None:
            _cm = (getattr(self, 'cfg', None) or {}).get('chunk_ms') or 2560
            self._pending_write_t_start_s = (
                float(chunk_t_start_s)
                if chunk_t_start_s is not None
                else max(0.0, float(audio_in_s) - float(_cm) / 1000.0)
            )
        self._cur_chunk_vad_max = float(vad_max)
        if self._cur_chunk_vad_max >= 0.25:
            self._just_reset_silence = False
        sess._awaiting_speech = False
        if src_slice is not None and int(src_slice.size):
            sess.pending_source = np.concatenate((sess.pending_source, src_slice))
        enc0, th0, hf0 = self._stats_snapshot()
        writes0 = self.metrics.writes
        text_ev0 = len(self.text_events)
        t0 = time.perf_counter()
        self._precomputed_feats = feats
        try:
            with torch.inference_mode():
                sess.heard_frames += int(mel_chunk.size(-1))
                sess._step(mel_chunk, is_last=False, emit=self._emit_session_pcm)
        finally:
            self._precomputed_feats = None
        t1 = time.perf_counter()
        enc1, th1, hf1 = self._stats_snapshot()
        dt = (t1 - t0) * 1000.0
        d_th = (th1 - th0) * 1000.0
        d_hf = (hf1 - hf0) * 1000.0
        self.metrics.chunks += 1
        self._chunk_idx += 1
        text_chars = sum(ev[2] for ev in self.text_events[text_ev0:])
        self.chunk_log.append({
            'chunk_idx': self._chunk_idx,
            'audio_in_s': round(float(audio_in_s), 3),
            'wall_start_s': round(t0 - self._session_t0, 4),
            'wall_end_s': round(t1 - self._session_t0, 4),
            'encoder_ms': round(float(enc_ms), 1),
            'thinker_ms': round(d_th if d_th > 0.0 else max(0.0, dt), 1),
            'stage1_ms': round(dt, 1),
            'wrote': bool(self.metrics.writes > writes0),
            'text_chars': int(text_chars),
        })
        if self._speech_thread is None:
            self.metrics.write_ms = round(dt, 1)
        self.metrics.encoder_ms = round(float(enc_ms), 1)
        self.metrics.thinker_ms = round(d_th if d_th > 0.0 else max(0.0, dt), 1)
        if self._async_hift is None and d_hf > 0.0:
            self.metrics.hift_ms = round(d_hf, 1)
        self._refresh_queue_metrics()
        self.metrics.avail_mem_mb = _sys_avail_mb()
        if self.on_metrics and not self._abort.is_set():
            self.on_metrics(self.metrics.to_dict())

    def _stage0_encode_ready_chunks(self):
        import torch

        while self._enc_mel_pending.size(-1) >= self._enc_chunk_mel and not self._abort.is_set():
            take = self._enc_chunk_mel
            mel_chunk = self._enc_mel_pending[:, :take].clone()
            self._enc_mel_pending = self._enc_mel_pending[:, take:]
            n_src = min(take * self._enc_wave.hop_length, self._enc_pending_src.size)
            chunk_t_start_s = (
                self._enc_chunk_start_s
                if self._enc_chunk_start_s is not None
                else max(0.0, (self._in_samples - n_src) / 16000.0)
            )
            src_slice = self._enc_pending_src[:n_src].copy()
            self._enc_pending_src = self._enc_pending_src[n_src:]
            if self._enc_pending_src.size > 0:
                self._enc_chunk_start_s = chunk_t_start_s + n_src / 16000.0
            else:
                self._enc_chunk_start_s = None
            vad_for_chunk = float(self._enc_vad_max)
            self._enc_vad_max = 0.0
            t0 = time.perf_counter()
            with torch.inference_mode():
                feats, self._enc_vcache = self.engine._model.encode_audio_chunk(
                    mel_chunk.unsqueeze(0), cache=self._enc_vcache,
                )
            enc_ms = (time.perf_counter() - t0) * 1000.0
            self.metrics.encoder_ms = round(enc_ms, 1)
            self._refresh_queue_metrics()
            audio_in_s = round(self._in_samples / 16000.0, 3)
            if not self._put_thinker(('chunk', src_slice, mel_chunk, feats, enc_ms, audio_in_s, vad_for_chunk, chunk_t_start_s)):
                break
            self._refresh_queue_metrics()

    def _reset_silence(self):
        self._drain_speech()
        self._text_history.clear()
        self._pending_write_t_start_s = None
        self.silence_resets += 1
        self._just_reset_silence = True
        if not self._abort.is_set():
            self.session.reset_after_silence()
        with self._pcm_lock:
            self._fade_pos = 0

    def request_abort(self):
        self._abort.set()

    def push_pcm(self, wav16: np.ndarray):
        import torch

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
                    self._reset_stage0_encoder()
                    self._put_thinker(('silence_reset',))
                    continue
                vad_score = float(self.gate.last_chunk_max_score) if self.gate is not None else 1.0
                if vad_score > self._enc_vad_max:
                    self._enc_vad_max = vad_score
                self._enc_has_audio = True
                if ch.size:
                    if self._enc_pending_src.size == 0:
                        self._enc_chunk_start_s = max(0.0, (self._in_samples - int(ch.size)) / 16000.0)
                    self._enc_pending_src = (
                        np.concatenate((self._enc_pending_src, ch))
                        if self._enc_pending_src.size else ch.copy()
                    )
                mel = self._enc_wave.feed(ch, finalize=False)
                if mel.numel():
                    self._enc_mel_pending = torch.cat([self._enc_mel_pending, mel.cpu()], dim=-1)
                self._stage0_encode_ready_chunks()

    def finish(self):
        import torch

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
                            self._reset_stage0_encoder()
                            self._put_thinker(('silence_reset',))
                        else:
                            vad_score = float(self.gate.last_chunk_max_score)
                            if vad_score > self._enc_vad_max:
                                self._enc_vad_max = vad_score
                            self._enc_has_audio = True
                            if ch.size:
                                if self._enc_pending_src.size == 0:
                                    self._enc_chunk_start_s = max(0.0, (self._in_samples - int(ch.size)) / 16000.0)
                                self._enc_pending_src = (
                                    np.concatenate((self._enc_pending_src, ch))
                                    if self._enc_pending_src.size else ch.copy()
                                )
                            mel = self._enc_wave.feed(ch, finalize=False)
                            if mel.numel():
                                self._enc_mel_pending = torch.cat([self._enc_mel_pending, mel.cpu()], dim=-1)
                            self._stage0_encode_ready_chunks()
                if not self._abort.is_set():
                    has_audio = bool(
                        self._enc_has_audio
                        or self._enc_pending_src.size > 0
                        or self._enc_mel_pending.size(-1) > 0
                    )
                    if has_audio:
                        mel_tail = self._enc_wave.feed(np.zeros(0, dtype=np.float32), finalize=True)
                        if mel_tail.numel():
                            self._enc_mel_pending = torch.cat([self._enc_mel_pending, mel_tail.cpu()], dim=-1)
                        self._stage0_encode_ready_chunks()
                    rem_mel = self._enc_mel_pending.clone()
                    self._enc_mel_pending = torch.zeros(128, 0)
                    rem_src = self._enc_pending_src.copy()
                    self._enc_pending_src = np.empty(0, dtype=np.float32)
                    rem_feats = None
                    if rem_mel.size(-1) > 0 and not self._abort.is_set():
                        with torch.inference_mode():
                            rem_feats, self._enc_vcache = self.engine._model.encode_audio_chunk(
                                rem_mel.unsqueeze(0), cache=self._enc_vcache,
                            )
                    self._put_thinker(('finish', rem_src, rem_mel, rem_feats, float(self._enc_vad_max)))
                self._drain_thinker()
                self._drain_speech()
                if self._async_hift is not None:
                    self._async_hift.drain()
        finally:
            self.close()

    def telemetry_dict(self) -> dict:
        ka_stats = self._ka_stats
        if ka_stats is None and self._ka_bg is not None:
            ka = getattr(self.engine, '_keepalive', None)
            if ka is not None and hasattr(ka, 'take_stats'):
                try:
                    ka_stats = ka.take_stats()
                except Exception:                           # noqa: BLE001
                    ka_stats = None
        return {
            'direction': self.direction,
            'dual_thinker': self._dual_thinker_active,
            'dual_thinker_handoffs': int(self.dual_thinker_handoffs),
            'guard_triggers': int(self.guard_triggers),
            'talker_resets': dict(self.talker_resets),
            'keepalive': ka_stats,
            'metrics': self.metrics.to_dict(),
            'chunk_log': list(self.chunk_log),
            'speech_log': list(self.speech_log),
            'hift_log': list(self.hift_log),
            'text_events': list(self.text_events),
            'pcm_events': list(self.pcm_events),
        }

    def session_summary(self) -> dict:
        return {
            'direction': self.direction,
            'dual_thinker': self._dual_thinker_active,
            'dual_thinker_handoffs': int(self.dual_thinker_handoffs),
            'chunks': self.metrics.chunks,
            'writes': self.metrics.writes,
            'waits': self.metrics.waits,
            'in_sec': self.metrics.in_sec,
            'out_sec': self.metrics.out_sec,
            'guard_triggers': self.guard_triggers,
            'silence_resets': int(self.silence_resets),
            'talker_resets': dict(self.talker_resets),
            'write_log': list(self.write_log),
            'active_devices': dict(self.metrics.active_devices or {}),
            'keepalive': self._ka_stats,
        }

    def close(self):
        self._abort.set()
        t_th = getattr(self, '_thinker_thread', None)
        q_th = getattr(self, '_thinker_q', None)
        if t_th is not None:
            if q_th is not None:
                while True:
                    try:
                        q_th.get_nowait()
                    except queue.Empty:
                        break
                try:
                    q_th.put_nowait(('stop',))
                except queue.Full:
                    pass
            if t_th is not threading.current_thread():
                t_th.join(timeout=5.0)
            self._thinker_thread = None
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
            raw_cfg, self.warnings = load_config(available_ids=avail_ids)
            self.cfg, self.warnings = validate_config(
                raw_cfg, available_ids=avail_ids,
                ir_root=os.path.join(self.base_dir, 'ir'),
            )
        else:
            self.cfg, self.warnings = validate_config(
                cfg, available_ids=avail_ids,
                ir_root=os.path.join(self.base_dir, 'ir'),
            )
        self._loaded = False
        self._loading: bool = False
        self._load_stage: str = ''
        self._load_message: str = ''
        self._load_error: Optional[str] = None
        self._stage_states: Dict[str, str] = {s: 'pending' for s in STAGES}
        self.compile_sec: Dict[str, float] = {}
        self.stage_mem: Dict[str, dict] = {}
        self.active_devices: Dict[str, str] = {}
        self.ir_paths: Dict[str, str] = {}
        self._compiled_ccfgs: Dict[str, dict] = {}
        self._keepalive_sig: Optional[tuple] = None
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
                f'请确认模型目录 models/LIVoice-Simul-4B 完整，或在配置中指定正确的 model_dir。'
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

        self._torch_hift, self._decoder_dir = _load_host_hift_only(model_dir)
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
        cache_tag = ''

        def _strip_cache(cfg_in: dict) -> dict:
            return {k: v for k, v in cfg_in.items() if k not in ('CACHE_DIR', 'CACHE_MODE')}

        def _run_with_npu_cache_retry(fn):
            nonlocal cache_tag
            use_cache = 'CACHE_DIR' in ccfg
            if use_cache:
                cache_tag = f' [cache={ccfg.get("CACHE_MODE", "DEFAULT")}]'
            try:
                return fn(ccfg)
            except Exception as exc:                        # noqa: BLE001
                if not use_cache:
                    raise
                cache_tag = ' [cache=retry-nocache]'
                self._log(f'  [{stage}] {device} 缓存加载/编译失败，已自动跳过缓存重试：{exc}')
                return fn(_strip_cache(ccfg))

        if stage == 'encoder':
            try:
                comp = _run_with_npu_cache_retry(
                    lambda c: compile_encoder(ir_dir, device=device, config=c, core=self.core)
                )
            except Exception as exc:                        # noqa: BLE001
                if device.upper() == 'CPU':
                    raise
                cache_tag = ''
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
                def _compile_th(c):
                    th = compile_thinker(ir_dir, device=device, config=c, core=self.core)
                    hd = OVLmHead(ir_dir, device=device, core=self.core, config=c)
                    return th, hd
                self._ov_thinker_comp, self._ov_lm_head = _run_with_npu_cache_retry(_compile_th)
            except Exception as exc:                        # noqa: BLE001
                fb = 'GPU.0' if self._has_device('GPU.0') and device != 'GPU.0' else 'CPU'
                if device.upper() == fb:
                    raise
                cache_tag = ''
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
                self._ov_talker_comp = _run_with_npu_cache_retry(
                    lambda c: make_talker(
                        ir_dir, device=device, config=c, core=self.core,
                        lens=lens, fallback_device=fb_target,
                    )
                )
            except Exception as exc:                        # noqa: BLE001
                if device.upper() == fb_target:
                    raise
                cache_tag = ''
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
                cache_tag = ''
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
                self._ov_flow = _run_with_npu_cache_retry(
                    lambda c: OVFlow(ir_dir, device=device, config=c, core=self.core, buckets='lazy')
                )
            except Exception as exc:                        # noqa: BLE001
                cache_tag = ''
                fb = 'GPU.0' if self._has_device('GPU.0') and device != 'GPU.0' else 'CPU'
                msg = f'Flow 在 {device} 编译失败（{exc}），已自动回退至 {fb}'
                self._log(msg)
                self.warnings.append(msg)
                fb_cfg = _fallback_compile_cfg(self.core, self.cfg, 'flow', fb)
                self._ov_flow = OVFlow(ir_dir, device=fb, config=fb_cfg, core=self.core, buckets='lazy')
                device = fb
            if self.cfg.get('prewarm_buckets', True) and self._ov_flow is not None:
                est = getattr(getattr(self._ov_flow, 'decoder', None), 'estimator', None)
                if est is not None and hasattr(est, 'bucket_for') and hasattr(est, 'buckets'):
                    for tb in (200, 400, 600):
                        if tb in est.buckets:
                            try:
                                est.bucket_for(tb)
                            except Exception:               # noqa: BLE001
                                pass
        elif stage == 'hift':
            try:
                self._ov_hift = _run_with_npu_cache_retry(
                    lambda c: OVHiFT(ir_dir, self._torch_hift, device=device, config=c, core=self.core,
                                     buckets='lazy', on_nan='fallback')
                )
            except Exception as exc:                        # noqa: BLE001
                cache_tag = ''
                msg = f'HiFT 在 {device} 编译失败（{exc}），已自动回退至 CPU'
                self._log(msg)
                self.warnings.append(msg)
                fb_cfg = _fallback_compile_cfg(self.core, self.cfg, 'hift', 'CPU')
                self._ov_hift = OVHiFT(ir_dir, self._torch_hift, device='CPU', config=fb_cfg, core=self.core,
                                       buckets='lazy', on_nan='fallback')
                device = 'CPU'
            if self.cfg.get('prewarm_buckets', True) and self._ov_hift is not None:
                if hasattr(self._ov_hift, 'bucket_for'):
                    for tb in (256, 384):
                        if tb in getattr(self._ov_hift, 'buckets', []):
                            try:
                                self._ov_hift.bucket_for(tb)
                            except Exception:               # noqa: BLE001
                                pass
        self.compile_sec[stage] = round(time.perf_counter() - t0, 2)
        self.active_devices[stage] = device
        self._compiled_ccfgs[stage] = copy.deepcopy(ccfg)
        self._log(f'  [{stage}] {device} 编译完成 ({self.compile_sec[stage]}s){cache_tag} <- {ir_dir}')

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

    def load(self, cfg: Optional[dict] = None, force: bool = False,
             on_stage_loaded: Optional[Callable[[str, dict], None]] = None):
        import torch

        def _rec(name: str, gpu_dev: Optional[str] = None):
            snap = _snapshot_process_mem(self.core, gpu_dev)
            self.stage_mem[name] = snap
            if on_stage_loaded is not None:
                on_stage_loaded(name, snap)

        with self._lock:
            self._load_error = None
            try:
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

                ir_paths = resolve_ir_paths(self.cfg, self.base_dir)
                ccfgs = build_compile_configs(self.core, self.cfg)
                self.ir_paths = ir_paths

                same_map = {
                    stage: (
                        (not force)
                        and self._loaded
                        and (old_devices.get(stage) == self.cfg['devices'][stage])
                        and (old_irs.get(stage) == ir_paths[stage])
                        and (self._compiled_ccfgs.get(stage) == ccfgs[stage])
                    )
                    for stage in STAGES
                }
                need_any = any(not v for v in same_map.values())
                gpu_dev = 'GPU.0' if self._has_device('GPU.0') else None

                if need_any or not self._loaded or self._model is None:
                    self._loading = True
                    self._load_stage = 'host_assets'
                    self._load_message = '正在加载主机端轻量权重与 tokenizer…'
                    _rec('0_init', gpu_dev)
                    self._ensure_host_assets()
                    _rec('1_host_assets', gpu_dev)

                    for stage in STAGES:
                        self._stage_states[stage] = 'ready' if same_map[stage] else 'pending'

                    for idx, stage in enumerate(STAGES, start=2):
                        dev = self.cfg['devices'][stage]
                        if not same_map[stage]:
                            self._load_stage = stage
                            self._stage_states[stage] = 'loading'
                            self._load_message = f'正在编译 {STAGE_LABELS.get(stage, stage)} ({dev})…'
                            self._compile_stage(stage, ir_paths[stage], dev, ccfgs[stage])
                            self._stage_states[stage] = 'ready'
                        _rec(f'{idx}_{stage}', gpu_dev)
                    self._model.speech_decoder = (self._ov_flow, self._ov_hift)

                want_spk = bool(self.cfg.get('speaker_follow', True)) and bool(self._decoder_dir)
                if need_any or not self._loaded or self._frontends_speaker_mode != want_spk or self._vad is None:
                    self._loading = True
                    self._load_stage = 'frontends'
                    self._load_message = '正在加载声纹与音频前端…'
                    self._load_frontends()
                    _rec('7_frontends', gpu_dev)

                ka_ms = float(self.cfg.get('gpu_keepalive_ms') or 0.0)
                ka_g_raw = self.cfg.get('gpu_keepalive_guard_ms')
                ka_guard = float(25.0 if ka_g_raw is None else ka_g_raw)
                ka_dev = next(
                    (self.active_devices.get(st, '') for st in ('talker', 'flow')
                     if str(self.active_devices.get(st, '')).upper().startswith('GPU')),
                    None,
                )
                ka_sig = (ka_ms, ka_guard, ka_dev)
                if force or ka_sig != self._keepalive_sig:
                    if self._keepalive is not None:
                        for fn_name in ('close', 'stop'):
                            fn = getattr(self._keepalive, fn_name, None)
                            if callable(fn):
                                try:
                                    fn()
                                except Exception:           # noqa: BLE001
                                    pass
                                break
                        self._keepalive = None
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
                    self._keepalive_sig = ka_sig

                self._loaded = True
                self._load_stage = 'done'
                self._load_message = '全部 5 模块已就绪'
                if need_any:
                    self._log(f'OV 引擎已就绪：{self.active_devices}')
            except Exception as exc:
                if self._load_stage in STAGES:
                    self._stage_states[self._load_stage] = 'error'
                self._load_error = f'{type(exc).__name__}: {exc}'
                self._load_message = f'加载失败：{self._load_error}'
                raise
            finally:
                self._loading = False

    def reconfigure(self, new_cfg: dict) -> dict:
        with self._lock:
            if self._loaded:
                self.load(new_cfg, force=False)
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
                       on_pcm_stamped: Optional[Callable[[np.ndarray, dict], None]] = None,
                       on_metrics: Optional[Callable[[dict], None]] = None) -> OVStreamHandle:
        if not self._loaded:
            self.load()
        return OVStreamHandle(
            self,
            direction=direction or self.cfg.get('direction', 'en2zh'),
            on_text=on_text,
            on_pcm=on_pcm,
            on_pcm_stamped=on_pcm_stamped,
            on_metrics=on_metrics,
        )

    def status_dict(self) -> dict:
        cache_en = bool(self.cfg.get('cache_enabled', self.cfg.get('npu_cache_enabled', True)))
        exp = self.cfg.get('npu_cache_dir') or None
        mode = self.cfg.get('cache_mode', self.cfg.get('npu_cache_mode', 'OPTIMIZE_SIZE'))
        return {
            'loaded': self._loaded,
            'loading': bool(self._loading),
            'load_stage': str(self._load_stage),
            'load_message': str(self._load_message),
            'load_error': self._load_error,
            'stage_states': dict(self._stage_states),
            'mock': False,
            'config': copy.deepcopy(self.cfg),
            'active_devices': dict(self.active_devices),
            'warnings': list(self.warnings),
            'compile_sec': dict(self.compile_sec),
            'npu_cache': {
                'enabled': cache_en and bool(self.cfg.get('npu_cache_enabled', True)),
                'mode': mode,
                'dir': default_npu_cache_dir(exp) if (cache_en and self.cfg.get('npu_cache_enabled', True)) else None,
            },
            'device_caches': {
                'NPU': default_device_cache_dir('NPU', exp) if (cache_en and self.cfg.get('npu_cache_enabled', True)) else None,
                'GPU.0': default_device_cache_dir('GPU.0', exp) if (cache_en and self.cfg.get('gpu_cache_enabled', True)) else None,
                'CPU': default_device_cache_dir('CPU', exp) if (cache_en and self.cfg.get('cpu_cache_enabled', True)) else None,
                'mode': mode,
            },
            'available_devices': list(self.available_devices),
            'ir_paths': dict(self.ir_paths or resolve_ir_paths(self.cfg, self.base_dir)),
        }
