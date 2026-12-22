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
import json
import logging
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from runtime.device_config import (  # noqa: E402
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

VERSION = '0.1.0'
PROTO_PCM_IN = 0x01
PROTO_PCM_OUT = 0x02
IN_RATE = 16000
OUT_RATE = 24000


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


class BridgeApp:
    """aiohttp application wrapping an OVLiveEngine or MockLiveEngine."""

    def __init__(self, engine, host: str = '127.0.0.1', port: int = 8765, allow_lan: bool = False):
        self.engine = engine
        self.host = '0.0.0.0' if allow_lan else host
        self.port = int(port)
        self.allow_lan = bool(allow_lan)
        self.busy = False
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='liv-bridge')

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

    def _devices_payload(self) -> dict:
        st = self.engine.status_dict()
        ir_paths = st.get('ir_paths') or resolve_ir_paths(st['config'])
        ir_status = {s: {'path': p, 'exists': os.path.isdir(p)} for s, p in ir_paths.items()}
        return {
            'ok': True,
            'version': VERSION,
            'mock': bool(st.get('mock')),
            'ready': bool(st.get('loaded')),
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
        app.router.add_post('/api/config', self.handle_post_config)
        app.router.add_get('/ws', self.handle_ws)
        return app

    async def handle_health(self, request):
        from aiohttp import web

        st = self.engine.status_dict()
        return web.json_response({
            'ok': True,
            'version': VERSION,
            'ready': bool(st.get('loaded')),
            'busy': self.busy,
            'mock': bool(st.get('mock')),
            'active_devices': st.get('active_devices') or st['config']['devices'],
            'chunk_ms': st['config'].get('chunk_ms'),
            'direction': st['config'].get('direction'),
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

    async def handle_ws(self, request):
        from aiohttp import WSMsgType, web

        ws = web.WebSocketResponse(heartbeat=30, max_msg_size=2 * 1024 * 1024)
        await ws.prepare(request)
        loop = asyncio.get_running_loop()
        session = None
        owns_busy = False

        async def send_json(obj: dict):
            if not ws.closed:
                await ws.send_str(json.dumps(obj, ensure_ascii=False))

        def emit_text(delta: str):
            asyncio.run_coroutine_threadsafe(
                send_json({'event': 'text', 'text': delta}), loop
            )

        def emit_pcm(samples: np.ndarray):
            arr = np.asarray(samples, dtype=np.float32).reshape(-1)
            if not arr.size:
                return
            pcm16 = (np.clip(arr, -1.0, 1.0) * 32767.0).astype('<i2')
            pkt = bytes([PROTO_PCM_OUT]) + pcm16.tobytes()

            async def _send():
                if not ws.closed:
                    await ws.send_bytes(pkt)

            asyncio.run_coroutine_threadsafe(_send(), loop)

        def emit_metrics(m: dict):
            asyncio.run_coroutine_threadsafe(
                send_json({'event': 'metrics', **m}), loop
            )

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
                        try:
                            if patch:
                                cur = self.engine.status_dict()['config']
                                merged = _merge_config_patch(cur, patch)
                                await loop.run_in_executor(self._executor, self.engine.reconfigure, merged)
                            direction = str(data.get('direction') or self.engine.status_dict()['config']['direction'])
                            session = await loop.run_in_executor(
                                self._executor,
                                lambda: self.engine.create_session(
                                    direction=direction,
                                    on_text=emit_text,
                                    on_pcm=emit_pcm,
                                    on_metrics=emit_metrics,
                                ),
                            )
                        except Exception as exc:                    # noqa: BLE001
                            log.exception('WS start failed')
                            if owns_busy:
                                self.busy = False
                                owns_busy = False
                            await send_json({'event': 'error', 'message': f'{type(exc).__name__}: {exc}'})
                            continue
                        st = self.engine.status_dict()
                        await send_json({
                            'event': 'ready',
                            'in_rate': IN_RATE,
                            'out_rate': OUT_RATE,
                            'direction': direction,
                            'chunk_ms': st['config']['chunk_ms'],
                            'active_devices': st.get('active_devices') or st['config']['devices'],
                            'mock': bool(st.get('mock')),
                            'warnings': st.get('warnings') or [],
                        })
                    elif ev == 'stop':
                        if session is not None:
                            await loop.run_in_executor(self._executor, session.finish)
                            session = None
                        if owns_busy:
                            self.busy = False
                            owns_busy = False
                        await send_json({'event': 'done'})
                    else:
                        await send_json({'event': 'error', 'message': f'未知事件: {ev}'})
                elif msg.type == WSMsgType.BINARY:
                    if session is None or not msg.data:
                        continue
                    raw = msg.data
                    if raw[0] == PROTO_PCM_IN:
                        pcm_bytes = raw[1:]
                        if len(pcm_bytes) >= 2:
                            n = (len(pcm_bytes) // 2) * 2
                            samples = np.frombuffer(pcm_bytes[:n], dtype='<i2').astype(np.float32) / 32768.0
                            try:
                                await loop.run_in_executor(self._executor, session.push_pcm, samples)
                            except Exception as exc:                # noqa: BLE001
                                log.exception('WS push_pcm failed')
                                await send_json({'event': 'error', 'message': f'{type(exc).__name__}: {exc}'})
                elif msg.type in (WSMsgType.ERROR, WSMsgType.CLOSE):
                    break
        finally:
            if session is not None:
                try:
                    await loop.run_in_executor(self._executor, session.close)
                except Exception:                           # noqa: BLE001
                    pass
            if owns_busy:
                self.busy = False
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
    ap.add_argument('--preload', action='store_true', help='启动时立即加载/编译全部 5 个模块')
    a = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    if sys.platform == 'win32':
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    if a.mock:
        from runtime.patch import MockLiveEngine
        engine = MockLiveEngine(on_log=log.info)
    else:
        from runtime.patch import OVLiveEngine
        engine = OVLiveEngine(on_log=log.info)

    if a.preload or a.mock:
        engine.load()

    bridge = BridgeApp(engine, host=a.host, port=a.port, allow_lan=a.lan)
    app = bridge.make_aiohttp_app()
    log.info('LIVoice-Simul 桥接服务启动：http://%s:%d  (mock=%s, lan=%s)',
             bridge.host, bridge.port, a.mock, a.lan)
    web.run_app(app, host=bridge.host, port=bridge.port, print=log.info)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
