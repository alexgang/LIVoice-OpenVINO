"""WebSocket + HTTP bridge server for LIVoice-Simul (EXT-style protocol).

Endpoints:
- GET  /health       -> {ok, ready, busy, mock, active_devices, chunk_ms, direction, version}
- GET  /api/devices  -> {ok, available_devices, presets, core_types, directions, chunk_options,
                         config, warnings, ir_status, busy, mock}
- POST /api/config   -> validate & apply 5-module device config (409 if session active)
- GET  /ws           -> binary/JSON simultaneous translation WebSocket:
    * Client text JSON:
        {"event": "get_devices"}
        {"event": "start", "direction": "en2zh", "chunk_ms": 2560, "devices": {...}}
        {"event": "stop"}
        {"event": "ping"}
    * Client binary:
        0x01 + int16 LE 16 kHz mono PCM
    * Server text JSON:
        {"event": "devices", ...}
        {"event": "ready", "in_rate": 16000, "out_rate": 24000, ...}
        {"event": "text", "text": "..."}
        {"event": "metrics", ...}
        {"event": "done", ...}
        {"event": "pong"}
        {"event": "error", "message": "..."}
    * Server binary:
        0x02 + int16 LE 24 kHz mono PCM

Requires `aiohttp` (installed in `.venv_rt`).
"""
from __future__ import annotations

import argparse
import asyncio
import collections
import json
import logging
import os
import struct
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from runtime.bg_separator import StreamingSeparator, default_model_path as bg_default_model_path  # noqa: E402
from runtime.device_config import (  # noqa: E402
    APP_VERSION,
    BG_DELAY_OPTIONS,
    CHUNK_OPTIONS,
    CORE_TYPES,
    CUSTOM_PRESET_KEY,
    CUSTOM_PRESET_LABEL,
    DIRECTIONS,
    DIRECTION_LABELS,
    PRESETS,
    STAGES,
    STAGE_LABELS,
    apply_preset,
    resolve_ir_paths,
    save_config,
)

log = logging.getLogger('livoice_ov.bridge')

VERSION = APP_VERSION
PROTO_PCM_IN = 0x01
PROTO_PCM_OUT = 0x02
PROTO_BG_IN = 0x03
PROTO_BG_OUT = 0x04
PROTO_DUB_OUT = 0x05
IN_RATE = 16000
OUT_RATE = 24000
BG_RATE = 48000

_BG_IN_STRUCT = struct.Struct('<B3xQHBB')     # 16 B: op, sample_index_48k, sample_rate, channels, reserved
_BG_OUT_STRUCT = struct.Struct('<B3xdHH')     # 16 B: op, t_start_sec, sample_rate, channels
_DUB_OUT_STRUCT = struct.Struct('<B3xdII4x')  # 24 B: op, t_start_sec, write_id, sub_idx


def pack_bg_in(sample_index: int, sample_rate: int, channels: int, pcm_bytes: bytes) -> bytes:
    """Pack 48 kHz stereo uplink frame (0x03)."""
    return _BG_IN_STRUCT.pack(PROTO_BG_IN, int(sample_index), int(sample_rate), int(channels), 0) + pcm_bytes


def unpack_bg_in(raw: bytes) -> tuple:
    """Return (sample_index, sample_rate, channels, pcm_bytes)."""
    if len(raw) < _BG_IN_STRUCT.size or raw[0] != PROTO_BG_IN:
        raise ValueError('invalid PROTO_BG_IN packet')
    _op, sample_index, sample_rate, channels, _res = _BG_IN_STRUCT.unpack_from(raw, 0)
    return int(sample_index), int(sample_rate), int(channels), raw[_BG_IN_STRUCT.size:]


def pack_bg_out(t_start: float, sample_rate: int, channels: int, pcm_bytes: bytes) -> bytes:
    """Pack separated 48 kHz stereo BGM block (0x04)."""
    return _BG_OUT_STRUCT.pack(PROTO_BG_OUT, float(t_start), int(sample_rate), int(channels)) + pcm_bytes


def unpack_bg_out(raw: bytes) -> tuple:
    """Return (t_start, sample_rate, channels, pcm_bytes)."""
    if len(raw) < _BG_OUT_STRUCT.size or raw[0] != PROTO_BG_OUT:
        raise ValueError('invalid PROTO_BG_OUT packet')
    _op, t_start, sample_rate, channels = _BG_OUT_STRUCT.unpack_from(raw, 0)
    return float(t_start), int(sample_rate), int(channels), raw[_BG_OUT_STRUCT.size:]


def pack_dub_out(t_start: float, write_id: int, sub_idx: int, pcm_bytes: bytes) -> bytes:
    """Pack timestamped 24 kHz mono dubbing PCM block (0x05)."""
    return _DUB_OUT_STRUCT.pack(PROTO_DUB_OUT, float(t_start), int(write_id), int(sub_idx)) + pcm_bytes


def unpack_dub_out(raw: bytes) -> tuple:
    """Return (t_start, write_id, sub_idx, pcm_bytes)."""
    if len(raw) < _DUB_OUT_STRUCT.size or raw[0] != PROTO_DUB_OUT:
        raise ValueError('invalid PROTO_DUB_OUT packet')
    _op, t_start, write_id, sub_idx = _DUB_OUT_STRUCT.unpack_from(raw, 0)
    return float(t_start), int(write_id), int(sub_idx), raw[_DUB_OUT_STRUCT.size:]


def _merge_config_patch(current: dict, patch: dict) -> dict:
    """Merge partial UI/extension config update into current config dict."""
    import copy

    out = copy.deepcopy(current)
    if not isinstance(patch, dict):
        return out
    preset = patch.get('preset')
    if preset and preset != CUSTOM_PRESET_KEY and preset in PRESETS and 'devices' not in patch:
        out = apply_preset(out, preset)
    elif preset and (preset == CUSTOM_PRESET_KEY or preset in PRESETS):
        out['preset'] = preset
    for k, v in patch.items():
        if k == 'devices' and isinstance(v, dict):
            out.setdefault('devices', {})
            for s in STAGES:
                if s in v and v[s]:
                    out['devices'][s] = str(v[s])
        elif k in out and k != 'preset':
            out[k] = v
    return out


class _WSSessionPump:
    """Decouples WS receive from session.push_pcm() with bounded live backlog coalescing."""

    def __init__(self, session, *, realtime: bool = True, max_backlog_sec: float = 4.0,
                 on_error=None):
        self.session = session
        self.realtime = bool(realtime)
        self._max_samples = int(round(IN_RATE * max(0.5, float(max_backlog_sec)))) if self.realtime else 0
        self._on_error = on_error
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._chunks: collections.deque = collections.deque()
        self._buffered = 0
        self._eof = False
        self._abort = False
        self._last_drop_log = 0.0
        self.dropped_samples = 0
        self._thread = threading.Thread(target=self._run, name='liv-ws-pump', daemon=True)
        self._thread.start()

    @property
    def backlog_sec(self) -> float:
        with self._lock:
            return round(self._buffered / IN_RATE, 2)

    def push(self, samples: np.ndarray):
        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        if not arr.size:
            return
        with self._cond:
            if self._eof or self._abort:
                return
            self._chunks.append(arr)
            self._buffered += int(arr.size)
            if self._max_samples > 0 and self._buffered > self._max_samples:
                while self._buffered > self._max_samples and self._chunks:
                    excess = self._buffered - self._max_samples
                    head = self._chunks[0]
                    if head.size <= excess:
                        self._chunks.popleft()
                        self._buffered -= int(head.size)
                        self.dropped_samples += int(head.size)
                    else:
                        self._chunks[0] = head[excess:].copy()
                        self._buffered -= excess
                        self.dropped_samples += excess
                now = time.monotonic()
                if now - self._last_drop_log >= 3.0:
                    self._last_drop_log = now
                    log.warning(
                        'WS live input backlog capped (max=%.1fs); dropped %.2fs total stale audio',
                        self._max_samples / IN_RATE,
                        self.dropped_samples / IN_RATE,
                    )
            self._cond.notify()

    def _run(self):
        while True:
            with self._cond:
                while not self._chunks and not self._eof and not self._abort:
                    self._cond.wait()
                if self._abort:
                    return
                if not self._chunks and self._eof:
                    return
                if len(self._chunks) == 1:
                    batch = self._chunks.popleft()
                else:
                    batch = np.concatenate(list(self._chunks))
                    self._chunks.clear()
                self._buffered = 0
            try:
                self.session.push_pcm(batch)
            except Exception as exc:                        # noqa: BLE001
                log.exception('WS pump push_pcm failed')
                if self._on_error is not None:
                    try:
                        self._on_error(exc)
                    except Exception:                       # noqa: BLE001
                        pass
                return

    def stop(self, drain: bool = True):
        with self._cond:
            if not drain:
                self._abort = True
                self._chunks.clear()
                self._buffered = 0
            self._eof = True
            self._cond.notify_all()
        if self._thread.is_alive():
            self._thread.join(timeout=15.0 if drain else 3.0)


class BridgeApp:
    """aiohttp application wrapping an OVLiveEngine or MockLiveEngine."""

    def __init__(self, engine, host: str = '127.0.0.1', port: int = 8765, allow_lan: bool = False):
        self.engine = engine
        self.host = '0.0.0.0' if allow_lan else host
        self.port = int(port)
        self.allow_lan = bool(allow_lan)
        self.busy = False
        self._active_session = None
        self._active_pump: Optional[_WSSessionPump] = None
        self._active_bg_sep: Optional[StreamingSeparator] = None
        self._last_metrics: Optional[dict] = None
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='liv-bridge')
        self._preload_thread: Optional[threading.Thread] = None
        self._preload_lock = threading.Lock()

    def start_preload_async(self) -> bool:
        """Start engine.load() in a background thread if not loaded/loading."""
        with self._preload_lock:
            st = self.engine.status_dict()
            if st.get('loaded') or st.get('loading'):
                return False
            if self._preload_thread is not None and self._preload_thread.is_alive():
                return False

            def _worker():
                try:
                    self.engine.load()
                except Exception:                           # noqa: BLE001
                    log.exception('Background preload failed')

            self._preload_thread = threading.Thread(target=_worker, name='liv-preload', daemon=True)
            self._preload_thread.start()
            return True

    def _cors_headers(self, request) -> dict:
        origin = request.headers.get('Origin') or '*'
        allow = origin if (
            self.allow_lan
            or origin == '*'
            or origin.startswith('chrome-extension://')
            or origin.startswith('http://127.0.0.1')
            or origin.startswith('http://localhost')
        ) else 'http://127.0.0.1'
        return {
            'Access-Control-Allow-Origin': allow,
            'Access-Control-Allow-Methods': 'GET, POST, OPTIONS',
            'Access-Control-Allow-Headers': 'Content-Type',
        }

    def _bg_model_available(self) -> bool:
        return bool(bg_default_model_path(getattr(self.engine, 'base_dir', None)) is not None)

    def _bg_status_payload(self) -> dict:
        sep = self._active_bg_sep
        if sep is not None:
            return sep.status()
        return {
            'state': 'off',
            'device': None,
            'reason': '',
            'rtf': None,
            'lead_sec': None,
            'model_available': self._bg_model_available(),
        }

    def _devices_payload(self) -> dict:
        st = self.engine.status_dict()
        loading = bool(st.get('loading'))
        loaded = bool(st.get('loaded'))
        ready = loaded and not loading
        ir_paths = st.get('ir_paths') or resolve_ir_paths(st['config'])
        ir_status = {s: {'path': p, 'exists': os.path.isdir(p)} for s, p in ir_paths.items()}
        return {
            'ok': True,
            'version': VERSION,
            'mock': bool(st.get('mock')),
            'ready': ready,
            'loaded': loaded,
            'loading': loading,
            'load_stage': str(st.get('load_stage') or ''),
            'load_message': str(st.get('load_message') or ''),
            'load_error': st.get('load_error'),
            'stage_states': dict(st.get('stage_states') or {}),
            'compile_sec': dict(st.get('compile_sec') or {}),
            'busy': self.busy,
            'stages': list(STAGES),
            'stage_labels': dict(STAGE_LABELS),
            'available_devices': st.get('available_devices') or [],
            'presets': {
                **{k: {'label': v['label'], 'devices': v['devices'],
                       'encoder_core_type': v['encoder_core_type'],
                       'hift_core_type': v['hift_core_type'],
                       'hift_async': v['hift_async'],
                       'chunk_ms': v['chunk_ms']}
                   for k, v in PRESETS.items()},
                CUSTOM_PRESET_KEY: {'label': CUSTOM_PRESET_LABEL},
            },
            'core_types': list(CORE_TYPES),
            'directions': list(DIRECTIONS),
            'direction_labels': dict(DIRECTION_LABELS),
            'chunk_options': list(CHUNK_OPTIONS),
            'bg_model_available': self._bg_model_available(),
            'bg_delay_options': list(BG_DELAY_OPTIONS),
            'bg_status': self._bg_status_payload(),
            'config': st['config'],
            'active_devices': st.get('active_devices') or st['config']['devices'],
            'warnings': st.get('warnings') or [],
            'ir_status': ir_status,
        }

    def make_aiohttp_app(self):
        from aiohttp import web

        @web.middleware
        async def cors_mw(request, handler):
            if request.method == 'OPTIONS':
                return web.Response(status=204, headers=self._cors_headers(request))
            resp = await handler(request)
            for k, v in self._cors_headers(request).items():
                resp.headers.setdefault(k, v)
            return resp

        app = web.Application(middlewares=[cors_mw])
        app.router.add_get('/health', self.handle_health)
        app.router.add_get('/api/devices', self.handle_get_devices)
        app.router.add_post('/api/load', self.handle_post_load)
        app.router.add_post('/api/config', self.handle_post_config)
        app.router.add_post('/api/auto_tune', self.handle_post_auto_tune)
        app.router.add_get('/ws', self.handle_ws)
        return app

    async def handle_health(self, request):
        from aiohttp import web

        st = self.engine.status_dict()
        loading = bool(st.get('loading'))
        loaded = bool(st.get('loaded'))
        ready = loaded and not loading
        stats = None
        if self.busy and self._last_metrics is not None:
            stats = dict(self._last_metrics)
            ap = self._active_pump
            if ap is not None:
                stats['in_backlog_s'] = ap.backlog_sec
                stats['dropped_in_s'] = round(ap.dropped_samples / IN_RATE, 2)
        return web.json_response({
            'ok': True,
            'version': VERSION,
            'ready': ready,
            'loaded': loaded,
            'loading': loading,
            'load_stage': str(st.get('load_stage') or ''),
            'load_message': str(st.get('load_message') or ''),
            'load_error': st.get('load_error'),
            'stage_states': dict(st.get('stage_states') or {}),
            'compile_sec': dict(st.get('compile_sec') or {}),
            'busy': self.busy,
            'mock': bool(st.get('mock')),
            'active_devices': st.get('active_devices') or st['config']['devices'],
            'chunk_ms': st['config'].get('chunk_ms'),
            'direction': st['config'].get('direction'),
            'bg_model_available': self._bg_model_available(),
            'bg_status': self._bg_status_payload(),
            'session_stats': stats,
        })

    async def handle_post_load(self, request):
        from aiohttp import web

        if self.busy:
            return web.json_response(
                {'ok': False, 'error': '当前有正在进行的会话，请先停止后再加载模型'},
                status=409,
            )
        started = self.start_preload_async()
        st = self.engine.status_dict()
        loading = bool(st.get('loading'))
        loaded = bool(st.get('loaded'))
        return web.json_response({
            'ok': True,
            'started': started,
            'ready': loaded and not loading,
            'loaded': loaded,
            'loading': loading,
            'load_stage': str(st.get('load_stage') or ''),
            'load_message': str(st.get('load_message') or ''),
            'load_error': st.get('load_error'),
            'stage_states': dict(st.get('stage_states') or {}),
        })

    async def handle_get_devices(self, request):
        from aiohttp import web

        return web.json_response(self._devices_payload())

    async def handle_post_config(self, request):
        from aiohttp import web

        if self.busy:
            return web.json_response(
                {'ok': False, 'error': '当前有正在进行的会话，请先停止后再修改设备配置'},
                status=409,
            )
        if self.engine.status_dict().get('loading'):
            return web.json_response(
                {'ok': False, 'error': '引擎正在编译/加载模型，请等待加载完成后再修改配置'},
                status=409,
            )
        try:
            patch = await request.json()
        except Exception as exc:                            # noqa: BLE001
            return web.json_response({'ok': False, 'error': f'JSON 解析失败: {exc}'}, status=400)
        loop = asyncio.get_running_loop()
        merged = _merge_config_patch(self.engine.status_dict()['config'], patch)
        try:
            st = await loop.run_in_executor(self._executor, self.engine.reconfigure, merged)
            save_config(st['config'])
        except Exception as exc:                            # noqa: BLE001
            log.exception('POST /api/config failed')
            return web.json_response({'ok': False, 'error': repr(exc)}, status=500)
        return web.json_response({
            'ok': True,
            'config': st['config'],
            'active_devices': st.get('active_devices') or st['config']['devices'],
            'warnings': st.get('warnings') or [],
        })

    async def handle_post_auto_tune(self, request):
        from aiohttp import web

        if self.busy:
            return web.json_response(
                {'ok': False, 'error': '当前有正在进行的会话，请先停止后再测速推荐'},
                status=409,
            )
        if self.engine.status_dict().get('loading'):
            return web.json_response(
                {'ok': False, 'error': '引擎正在编译/加载模型，请等待加载完成后再测速推荐'},
                status=409,
            )
        st = self.engine.status_dict()
        if st.get('mock'):
            from runtime.auto_tune import recommend_placement
            fake = {
                'NPU': {'prefill_gemm': {'ok': True, 'median_ms': 4.5}, 'decode_ar': {'ok': True, 'median_ms': 14.0}, 'conv_vocoder': {'ok': True, 'median_ms': 6.0}},
                'GPU.0': {'prefill_gemm': {'ok': True, 'median_ms': 3.2}, 'decode_ar': {'ok': True, 'median_ms': 2.5}, 'conv_vocoder': {'ok': True, 'median_ms': 1.8}},
                'CPU': {'prefill_gemm': {'ok': True, 'median_ms': 12.0}, 'decode_ar': {'ok': True, 'median_ms': 6.0}, 'conv_vocoder': {'ok': True, 'median_ms': 4.2}},
            }
            avail = [d['id'] for d in (st.get('available_devices') or [{'id': 'CPU'}])]
            rec = recommend_placement(fake, avail, hybrid_cpu=('NPU' in avail))
            return web.json_response({'ok': True, 'mock': True, 'elapsed_s': 0.05, 'devices_bench': fake, **rec})

        loop = asyncio.get_running_loop()
        try:
            from runtime.auto_tune import run_auto_tune
            core = getattr(self.engine, 'core', None)
            base_dir = getattr(self.engine, 'base_dir', None)
            res = await loop.run_in_executor(
                self._executor, lambda: run_auto_tune(core=core, base_dir=base_dir),
            )
            return web.json_response(res)
        except Exception as exc:                            # noqa: BLE001
            log.exception('POST /api/auto_tune failed')
            return web.json_response({'ok': False, 'error': repr(exc)}, status=500)

    async def handle_ws(self, request):
        from aiohttp import WSMsgType, web

        ws = web.WebSocketResponse(heartbeat=30, max_msg_size=2 * 1024 * 1024)
        await ws.prepare(request)
        loop = asyncio.get_running_loop()
        session = None
        pump = None
        bg_sep: Optional[StreamingSeparator] = None
        bg_keep = False
        stamped_dub = False
        bg_delay_sec = 12.0
        bg_duck_db = -4.0
        bg_device = 'CPU'
        bg_core_type = 'ANY_CORE'
        bg_threads = 0
        bg_vocals_to_engine = False
        last_bg_state: Optional[tuple] = None
        owns_busy = False

        async def send_json(obj: dict):
            if not ws.closed:
                await ws.send_str(json.dumps(obj, ensure_ascii=False))

        def push_bg_status_if_changed(force: bool = False):
            nonlocal last_bg_state
            if bg_sep is None:
                st_bg = {
                    'state': 'off',
                    'device': None,
                    'reason': '',
                    'rtf': None,
                    'lead_sec': None,
                    'model_available': self._bg_model_available(),
                }
            else:
                st_bg = bg_sep.status()
            key = (st_bg.get('state'), st_bg.get('device'), st_bg.get('reason'))
            if force or key != last_bg_state:
                last_bg_state = key
                asyncio.run_coroutine_threadsafe(
                    send_json({'event': 'bg_status', **st_bg}), loop
                )

        def emit_bg_block(t_start: float, pcm_bytes: bytes, _n_frames: int):
            if not bg_keep or not pcm_bytes:
                return
            pkt = pack_bg_out(t_start, BG_RATE, 2, pcm_bytes)

            async def _send_bg():
                if not ws.closed:
                    await ws.send_bytes(pkt)

            asyncio.run_coroutine_threadsafe(_send_bg(), loop)
            push_bg_status_if_changed(force=False)

        def on_bg_vocals(_t_start: float, v16: np.ndarray):
            if bg_keep and bg_vocals_to_engine and pump is not None:
                pump.push(v16)

        def stop_bg_sep_sync():
            nonlocal bg_sep
            sep_obj, bg_sep = bg_sep, None
            if self._active_bg_sep is sep_obj:
                self._active_bg_sep = None
            if sep_obj is not None:
                try:
                    sep_obj.stop()
                    sep_obj.join(timeout=5.0)
                except Exception:                           # noqa: BLE001
                    pass

        def start_bg_sep_sync():
            nonlocal bg_sep, last_bg_state
            stop_bg_sep_sync()
            st_now = self.engine.status_dict()
            last_bg_state = None
            bg_sep = StreamingSeparator(
                emit_bg_block,
                on_vocals=on_bg_vocals,
                device=bg_device,
                core_type=bg_core_type,
                threads=bg_threads,
                core=getattr(self.engine, 'core', None),
                base_dir=getattr(self.engine, 'base_dir', None),
                mock=bool(st_now.get('mock')),
            ).start()
            self._active_bg_sep = bg_sep
            return bg_sep

        def emit_text(delta: str):
            ts = getattr(session, 'last_text_t_start_s', None) if session is not None else None
            payload = {'event': 'text', 'text': delta}
            if ts is not None:
                payload['t_start'] = float(ts)
            asyncio.run_coroutine_threadsafe(
                send_json(payload), loop
            )

        def emit_pcm_stamped(samples: np.ndarray, meta: dict):
            arr = np.asarray(samples, dtype=np.float32).reshape(-1)
            if not arr.size:
                return
            pcm16 = (np.clip(arr, -1.0, 1.0) * 32767.0).astype('<i2').tobytes()
            if stamped_dub:
                pkt = pack_dub_out(
                    float(meta.get('t_start', 0.0)),
                    int(meta.get('write_id', 0)),
                    int(meta.get('sub_idx', 0)),
                    pcm16,
                )
            else:
                pkt = bytes([PROTO_PCM_OUT]) + pcm16

            async def _send():
                if not ws.closed:
                    await ws.send_bytes(pkt)

            asyncio.run_coroutine_threadsafe(_send(), loop)

        def emit_metrics(m: dict):
            payload = dict(m)
            ap = pump
            if ap is not None:
                payload['in_backlog_s'] = ap.backlog_sec
                payload['dropped_in_s'] = round(ap.dropped_samples / IN_RATE, 2)
            sep_obj = bg_sep
            if sep_obj is not None:
                payload['bg'] = sep_obj.status()
                push_bg_status_if_changed(force=False)
            self._last_metrics = payload
            asyncio.run_coroutine_threadsafe(
                send_json({'event': 'metrics', **payload}), loop
            )

        def _log_session_summary(sess, p_obj=None):
            if sess is None or not hasattr(sess, 'session_summary'):
                return
            try:
                s = sess.session_summary()
                slim = {
                    k: s.get(k)
                    for k in (
                        'direction', 'chunks', 'writes', 'waits',
                        'in_sec', 'out_sec', 'silence_resets', 'guard_triggers',
                    )
                    if k in s
                }
                if p_obj is not None:
                    slim['dropped_in_sec'] = round(p_obj.dropped_samples / IN_RATE, 2)
                log.info('WS session summary: %s', json.dumps(slim, ensure_ascii=False))
            except Exception:                               # noqa: BLE001
                pass

        try:
            async for msg in ws:
                if msg.type == WSMsgType.TEXT:
                    try:
                        data = json.loads(msg.data)
                    except json.JSONDecodeError:
                        await send_json({'event': 'error', 'message': '无效的 JSON 控制消息'})
                        continue
                    ev = str(data.get('event') or '')
                    if ev == 'ping':
                        await send_json({'event': 'pong', 'ts': round(time.time(), 3)})
                    elif ev == 'get_devices':
                        await send_json({'event': 'devices', **self._devices_payload()})
                    elif ev == 'start':
                        if self.busy and not owns_busy:
                            await send_json({'event': 'error', 'message': 'bridge busy'})
                            continue
                        if pump is not None:
                            await loop.run_in_executor(self._executor, pump.stop, False)
                            pump = None
                        if bg_sep is not None:
                            await loop.run_in_executor(self._executor, stop_bg_sep_sync)
                        if session is not None:
                            await loop.run_in_executor(self._executor, session.close)
                            session = None
                        self.busy = True
                        owns_busy = True
                        patch = {}
                        if data.get('devices'):
                            patch['devices'] = data['devices']
                        if data.get('chunk_ms'):
                            patch['chunk_ms'] = int(data['chunk_ms'])
                        if data.get('direction'):
                            patch['direction'] = str(data['direction'])
                        realtime = bool(data.get('realtime', True))
                        cfg_now = self.engine.status_dict()['config']
                        bg_keep = bool(data.get('bg_keep', cfg_now.get('bg_keep', False)))
                        stamped_dub = bool(data.get('stamped_dub', False)) or bg_keep
                        bg_delay_sec = max(6.0, min(20.0, float(data.get('bg_delay_sec', cfg_now.get('bg_delay_sec', 12.0)))))
                        bg_duck_db = max(-24.0, min(0.0, float(data.get('bg_duck_db', cfg_now.get('bg_duck_db', -4.0)))))
                        bg_device = str(data.get('bg_device') or cfg_now.get('bg_device', 'CPU'))
                        bg_core_type = str(data.get('bg_core_type') or cfg_now.get('bg_core_type', 'ANY_CORE'))
                        bg_threads = max(0, int(data.get('bg_threads', cfg_now.get('bg_threads', 0))))
                        bg_vocals_to_engine = bool(data.get('bg_vocals_to_engine', cfg_now.get('bg_vocals_to_engine', False)))
                        try:
                            st_pre = self.engine.status_dict()
                            if st_pre.get('loading'):
                                await send_json({
                                    'event': 'status',
                                    'message': st_pre.get('load_message') or '引擎正在加载模型，请稍候…',
                                })
                            if patch:
                                cur = self.engine.status_dict()['config']
                                merged = _merge_config_patch(cur, patch)
                                if merged != cur:
                                    await loop.run_in_executor(self._executor, self.engine.reconfigure, merged)
                            direction = str(data.get('direction') or self.engine.status_dict()['config']['direction'])
                            session = await loop.run_in_executor(
                                self._executor,
                                lambda: self.engine.create_session(
                                    direction=direction,
                                    on_text=emit_text,
                                    on_pcm=None,
                                    on_pcm_stamped=emit_pcm_stamped,
                                    on_metrics=emit_metrics,
                                ),
                            )
                            def _on_pump_err(exc):
                                asyncio.run_coroutine_threadsafe(
                                    send_json({'event': 'error', 'message': f'{type(exc).__name__}: {exc}'}),
                                    loop,
                                )
                            pump = _WSSessionPump(
                                session, realtime=realtime, max_backlog_sec=3.0, on_error=_on_pump_err,
                            )
                            self._active_session = session
                            self._active_pump = pump
                            self._last_metrics = None
                            if bg_keep:
                                start_bg_sep_sync()
                        except Exception as exc:                    # noqa: BLE001
                            log.exception('WS start failed')
                            await loop.run_in_executor(self._executor, stop_bg_sep_sync)
                            if owns_busy:
                                self.busy = False
                                owns_busy = False
                                self._active_session = None
                                self._active_pump = None
                            await send_json({'event': 'error', 'message': f'{type(exc).__name__}: {exc}'})
                            continue
                        st = self.engine.status_dict()
                        bg_st = self._bg_status_payload()
                        last_bg_state = (bg_st.get('state'), bg_st.get('device'), bg_st.get('reason'))
                        await send_json({
                            'event': 'ready',
                            'in_rate': IN_RATE,
                            'out_rate': OUT_RATE,
                            'direction': direction,
                            'chunk_ms': st['config']['chunk_ms'],
                            'active_devices': st.get('active_devices') or st['config']['devices'],
                            'mock': bool(st.get('mock')),
                            'warnings': st.get('warnings') or [],
                            'bg_keep': bg_keep,
                            'stamped_dub': stamped_dub,
                            'bg_delay_sec': bg_delay_sec,
                            'bg_duck_db': bg_duck_db,
                            'bg_status': bg_st,
                        })
                    elif ev == 'bg_keep':
                        want_on = bool(data.get('on', False))
                        if want_on and not bg_keep:
                            bg_keep = True
                            if data.get('bg_device'):
                                bg_device = str(data['bg_device'])
                            if data.get('bg_core_type'):
                                bg_core_type = str(data['bg_core_type'])
                            if session is not None:
                                start_bg_sep_sync()
                            push_bg_status_if_changed(force=True)
                        elif not want_on and bg_keep:
                            bg_keep = False
                            await loop.run_in_executor(self._executor, stop_bg_sep_sync)
                            push_bg_status_if_changed(force=True)
                    elif ev == 'stop':
                        p_obj, pump = pump, None
                        s_obj, session = session, None
                        await loop.run_in_executor(self._executor, stop_bg_sep_sync)
                        if p_obj is not None:
                            await loop.run_in_executor(self._executor, p_obj.stop, True)
                        if s_obj is not None:
                            await loop.run_in_executor(self._executor, s_obj.finish)
                            _log_session_summary(s_obj, p_obj)
                        if owns_busy:
                            self.busy = False
                            owns_busy = False
                            self._active_session = None
                            self._active_pump = None
                            self._last_metrics = None
                        await send_json({'event': 'done'})
                    else:
                        await send_json({'event': 'error', 'message': f'未知事件: {ev}'})
                elif msg.type == WSMsgType.BINARY:
                    if not msg.data:
                        continue
                    raw = msg.data
                    op = raw[0]
                    if op == PROTO_PCM_IN:
                        if pump is None:
                            continue
                        if bg_keep and bg_vocals_to_engine and bg_sep is not None and bg_sep.state in ('starting', 'ok'):
                            continue
                        pcm_bytes = raw[1:]
                        if len(pcm_bytes) >= 2:
                            n = (len(pcm_bytes) // 2) * 2
                            samples = np.frombuffer(pcm_bytes[:n], dtype='<i2').astype(np.float32) / 32768.0
                            pump.push(samples)
                    elif op == PROTO_BG_IN:
                        if bg_keep and bg_sep is not None:
                            try:
                                idx, sr, ch, pcm_bytes = unpack_bg_in(raw)
                                bg_sep.push(idx, pcm_bytes, channels=ch, rate=sr)
                                push_bg_status_if_changed(force=False)
                            except ValueError:
                                pass
                elif msg.type in (WSMsgType.ERROR, WSMsgType.CLOSE):
                    break
        finally:
            if session is not None and hasattr(session, 'request_abort'):
                try:
                    session.request_abort()
                except Exception:                           # noqa: BLE001
                    pass
            if bg_sep is not None:
                try:
                    await loop.run_in_executor(self._executor, stop_bg_sep_sync)
                except Exception:                           # noqa: BLE001
                    pass
            if pump is not None:
                try:
                    await loop.run_in_executor(self._executor, pump.stop, False)
                except Exception:                           # noqa: BLE001
                    pass
            if session is not None:
                try:
                    _log_session_summary(session, pump)
                    await loop.run_in_executor(self._executor, session.close)
                except Exception:                           # noqa: BLE001
                    pass
            if owns_busy:
                self.busy = False
                self._active_session = None
                self._active_pump = None
                self._last_metrics = None
        return ws


class BackgroundBridgeServer:
    """Runs BridgeApp in a daemon thread so the Desktop GUI shares the same loaded engine."""

    def __init__(self, engine, host: str = '127.0.0.1', port: int = 8765, allow_lan: bool = False):
        self.bridge = BridgeApp(engine, host=host, port=port, allow_lan=allow_lan)
        self.host = self.bridge.host
        self.port = int(port)
        self.allow_lan = bool(allow_lan)
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._runner = None
        self._ready = threading.Event()
        self._err: Optional[Exception] = None

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def url(self) -> str:
        disp_host = '127.0.0.1' if self.host == '0.0.0.0' else self.host
        return f'http://{disp_host}:{self.port}'

    def start(self, timeout: float = 10.0):
        if self.is_running:
            return
        self._ready.clear()
        self._err = None
        self._thread = threading.Thread(target=self._run, name='liv-bridge-srv', daemon=True)
        self._thread.start()
        if not self._ready.wait(timeout):
            raise TimeoutError('bridge server failed to start in time')
        if self._err is not None:
            raise self._err

    def _run(self):
        from aiohttp import web

        loop = asyncio.SelectorEventLoop() if sys.platform == 'win32' else asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        try:
            app = self.bridge.make_aiohttp_app()
            runner = web.AppRunner(app)
            loop.run_until_complete(runner.setup())
            site = web.TCPSite(runner, self.host, self.port)
            loop.run_until_complete(site.start())
            self._runner = runner
            self._ready.set()
            loop.run_forever()
        except Exception as exc:                            # noqa: BLE001
            self._err = exc
            self._ready.set()
        finally:
            if self._runner is not None:
                try:
                    loop.run_until_complete(self._runner.cleanup())
                except Exception:                           # noqa: BLE001
                    pass
                self._runner = None
            loop.close()
            self._loop = None

    def stop(self, timeout: float = 5.0):
        if self._loop is not None:
            self._loop.call_soon_threadsafe(self._loop.stop)
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None


def main(argv=None) -> int:
    try:
        import aiohttp  # noqa: F401
        from aiohttp import web
    except ImportError:
        print('错误：未安装 aiohttp。请使用 .venv_rt\\Scripts\\python.exe -m server.bridge 启动。', file=sys.stderr)
        return 2

    ap = argparse.ArgumentParser(description='LIVoice-Simul HTTP/WebSocket 桥接服务')
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--port', type=int, default=8765)
    ap.add_argument('--lan', action='store_true', help='允许局域网访问（监听 0.0.0.0）')
    ap.add_argument('--mock', action='store_true', help='无权重演示模式')
    ap.add_argument('--preload', action='store_true', help='（默认已开启）启动时后台立即编译加载全部 5 个模块')
    ap.add_argument('--no-preload', dest='no_preload', action='store_true', help='禁用启动时自动加载模型（按需延迟加载）')
    a = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    try:
        from logging.handlers import RotatingFileHandler
        log_dir = os.path.join(
            os.environ.get('LOCALAPPDATA') or os.path.expanduser('~'), 'LIVoiceOV'
        )
        os.makedirs(log_dir, exist_ok=True)
        fh = RotatingFileHandler(
            os.path.join(log_dir, 'bridge.log'),
            maxBytes=2 * 1024 * 1024, backupCount=2, encoding='utf-8',
        )
        fh.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
        logging.getLogger().addHandler(fh)
    except Exception:                                       # noqa: BLE001
        pass
    if sys.platform == 'win32':
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    if a.mock:
        from runtime.patch import MockLiveEngine
        engine = MockLiveEngine(on_log=log.info)
    else:
        from runtime.patch import OVLiveEngine
        engine = OVLiveEngine(on_log=log.info)

    bridge = BridgeApp(engine, host=a.host, port=a.port, allow_lan=a.lan)
    app = bridge.make_aiohttp_app()
    preload_on = not a.no_preload
    if preload_on:
        async def _on_startup(_app):
            bridge.start_preload_async()
        app.on_startup.append(_on_startup)
    log.info('LIVoice-Simul 桥接服务启动：http://%s:%d  (mock=%s, lan=%s, preload=%s)',
             bridge.host, bridge.port, a.mock, a.lan, preload_on)
    web.run_app(app, host=bridge.host, port=bridge.port, print=log.info)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
