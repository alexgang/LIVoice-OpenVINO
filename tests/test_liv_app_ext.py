"""Tests for LIVoice-Simul per-module device config, runtime patch/mock,
aiohttp HTTP+WS bridge server, audio I/O, GUI module, and MV3 browser extension.
"""
from __future__ import annotations

import asyncio
import json
import os
import pathlib
import wave

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def _isolate_localappdata(monkeypatch, tmp_path):
    """Ensure tests never overwrite the user's real %LOCALAPPDATA%\\LIVoiceOV\\config.json."""
    monkeypatch.setenv('LOCALAPPDATA', str(tmp_path / 'localappdata'))


def test_device_config_presets_validate_and_persist(tmp_path):
    from runtime import device_config as dc

    cfg = dc.default_config(['CPU', 'GPU.0', 'NPU'])
    assert cfg['preset'] == 'panther_lake_optimal'
    assert cfg['devices'] == {
        'encoder': 'CPU',
        'thinker': 'NPU',
        'talker': 'GPU.0',
        'flow': 'GPU.0',
        'hift': 'CPU',
    }
    assert cfg['encoder_core_type'] == 'ECORE_ONLY'
    assert cfg['hift_core_type'] == 'PCORE_ONLY'

    cfg_no_npu = dc.default_config(['CPU', 'GPU.0'])
    assert cfg_no_npu['preset'] == 'igpu_cpu'
    assert cfg_no_npu['devices']['thinker'] == 'GPU.0'

    cfg_cpu = dc.default_config(['CPU'])
    assert cfg_cpu['preset'] == 'cpu_only'
    assert all(v == 'CPU' for v in cfg_cpu['devices'].values())

    # Probe devices filters out dGPU by default and orders NPU / iGPU / CPU cleanly
    class _FakeCore:
        available_devices = ['CPU', 'GPU.0', 'GPU.1', 'NPU']

        def get_property(self, dev, prop):
            return {
                'CPU': 'Intel(R) Core(TM) Ultra 7 356H',
                'GPU.0': 'Intel(R) Graphics (iGPU)',
                'GPU.1': 'NVIDIA GeForce RTX 5050 Laptop GPU (dGPU)',
                'NPU': 'Intel(R) AI Boost',
            }[dev]

    probed = dc.probe_devices(core=_FakeCore())
    assert [d['id'] for d in probed] == ['NPU', 'GPU.0', 'CPU']
    assert [d['short_type'] for d in probed] == ['NPU', 'iGPU', 'CPU']
    assert probed[1]['label'].startswith('iGPU [GPU.0]')
    assert len(dc.probe_devices(core=_FakeCore(), include_dgpu=True)) == 4

    # EVERY module can be freely configured to NPU, GPU.0, or CPU without forced override
    for target in ('NPU', 'GPU.0', 'CPU'):
        custom_devs = {s: target for s in dc.STAGES}
        res_t, _ = dc.validate_config({'devices': custom_devs}, available_ids=['NPU', 'GPU.0', 'CPU'])
        assert res_t['devices'] == custom_devs, f'forced override for {target}: {res_t["devices"]}'

    # Mixed custom config emits advisory tips but preserves every chosen device & sets preset=custom
    mixed = {
        'devices': {'encoder': 'NPU', 'thinker': 'GPU.0', 'talker': 'NPU', 'flow': 'NPU', 'hift': 'GPU.0'},
        'encoder_core_type': 'BAD',
        'chunk_ms': 999,
    }
    res_m, warns_m = dc.validate_config(mixed, available_ids=['CPU', 'GPU.0', 'NPU'])
    assert res_m['devices'] == mixed['devices']
    assert res_m['preset'] == 'custom'
    assert res_m['encoder_core_type'] == 'ANY_CORE'
    assert res_m['chunk_ms'] == 2560
    assert len(warns_m) >= 5

    # Physically absent devices still fall back safely
    absent = {
        'devices': {'encoder': 'GPU.9', 'thinker': 'NPU', 'talker': 'NPU', 'flow': 'GPU.0', 'hift': 'CPU'},
    }
    res, warns = dc.validate_config(absent, available_ids=['CPU', 'GPU.0'])
    assert res['devices']['encoder'] == 'CPU'
    assert res['devices']['thinker'] == 'GPU.0'
    assert res['devices']['talker'] == 'GPU.0'
    assert len(warns) >= 3

    # Save & load round-trip
    p = tmp_path / 'cfg.json'
    dc.save_config(res, str(p))
    loaded, _ = dc.load_config(str(p), available_ids=['CPU', 'GPU.0', 'NPU'])
    assert loaded['devices'] == res['devices']
    assert loaded['chunk_ms'] == 2560

    # Compile configs honor per-stage options
    ccfgs = dc.build_compile_configs(None, cfg)
    assert ccfgs['encoder']['SCHEDULING_CORE_TYPE'] == 'ECORE_ONLY'
    assert ccfgs['hift']['SCHEDULING_CORE_TYPE'] == 'PCORE_ONLY'
    assert ccfgs['hift']['INFERENCE_PRECISION_HINT'] == 'f32'
    assert ccfgs['talker']['GPU_HOST_TASK_PRIORITY'] == 'HIGH'
    assert ccfgs['flow']['GPU_HOST_TASK_PRIORITY'] == 'HIGH'


def test_mock_live_engine_stream_and_reconfigure():
    from runtime.patch import MockLiveEngine

    eng = MockLiveEngine()
    eng.load()
    texts, pcms, metrics = [], [], []
    sess = eng.create_session(
        direction='en2zh',
        on_text=texts.append,
        on_pcm=pcms.append,
        on_metrics=metrics.append,
    )
    # Push 3 seconds of 16 kHz audio (> 1 chunk of 2560 ms)
    wav = (np.sin(2 * np.pi * 440 * np.arange(48000) / 16000) * 0.1).astype(np.float32)
    sess.push_pcm(wav)
    sess.finish()
    assert len(texts) >= 2
    assert len(pcms) >= 2
    assert metrics[-1]['writes'] >= 2
    assert metrics[-1]['active_devices'] == eng.active_devices

    st = eng.reconfigure({'devices': {'encoder': 'CPU', 'thinker': 'CPU', 'talker': 'CPU', 'flow': 'CPU', 'hift': 'CPU'}})
    assert all(v == 'CPU' for v in st['active_devices'].values())


def test_bridge_http_and_websocket_roundtrip():
    aiohttp = pytest.importorskip('aiohttp')
    from aiohttp import test_utils
    from server.bridge import PROTO_PCM_IN, PROTO_PCM_OUT, BridgeApp
    from runtime.patch import MockLiveEngine

    async def _run():
        eng = MockLiveEngine()
        eng.load()
        bridge = BridgeApp(eng, host='127.0.0.1', port=0)
        app = bridge.make_aiohttp_app()
        async with test_utils.TestServer(app) as srv:
            async with test_utils.TestClient(srv) as client:
                r = await client.get('/health')
                assert r.status == 200
                h = await r.json()
                assert h['ok'] is True and h['mock'] is True

                r = await client.get('/api/devices')
                assert r.status == 200
                d = await r.json()
                assert d['stages'] == ['encoder', 'thinker', 'talker', 'flow', 'hift']
                assert len(d['available_devices']) >= 1

                r = await client.post('/api/config', json={
                    'preset': 'custom',
                    'devices': {
                        'encoder': 'NPU',
                        'thinker': 'GPU.0',
                        'talker': 'CPU',
                        'flow': 'GPU.0',
                        'hift': 'CPU',
                    },
                    'encoder_core_type': 'ECORE_ONLY',
                    'hift_core_type': 'PCORE_ONLY',
                    'chunk_ms': 2560,
                })
                assert r.status == 200
                upd = await r.json()
                assert upd['ok'] is True
                assert upd['config']['encoder_core_type'] == 'ECORE_ONLY'
                if all(x in {dev['id'] for dev in d['available_devices']} for x in ('NPU', 'GPU.0', 'CPU')):
                    assert upd['config']['devices'] == {
                        'encoder': 'NPU',
                        'thinker': 'GPU.0',
                        'talker': 'CPU',
                        'flow': 'GPU.0',
                        'hift': 'CPU',
                    }
                    assert upd['config']['preset'] == 'custom'

                async with client.ws_connect('/ws') as ws:
                    await ws.send_str(json.dumps({'event': 'start', 'direction': 'zh2en', 'chunk_ms': 2560}))
                    ready = json.loads((await ws.receive()).data)
                    assert ready['event'] == 'ready'
                    assert ready['in_rate'] == 16000 and ready['out_rate'] == 24000

                    # Send 2.6 s of 16 kHz int16 PCM -> triggers >= 1 mock text + PCM out
                    pcm16 = (np.sin(2 * np.pi * 220 * np.arange(41600) / 16000) * 4000).astype('<i2').tobytes()
                    await ws.send_bytes(bytes([PROTO_PCM_IN]) + pcm16)
                    got_text, got_pcm = False, False
                    for _ in range(10):
                        msg = await asyncio.wait_for(ws.receive(), timeout=5.0)
                        if msg.type == aiohttp.WSMsgType.TEXT:
                            obj = json.loads(msg.data)
                            if obj.get('event') == 'text':
                                got_text = True
                        elif msg.type == aiohttp.WSMsgType.BINARY and msg.data[0] == PROTO_PCM_OUT:
                            got_pcm = True
                        if got_text and got_pcm:
                            break
                    assert got_text and got_pcm
                    await ws.send_str(json.dumps({'event': 'stop'}))
                    # Drain until done
                    for _ in range(10):
                        msg = await asyncio.wait_for(ws.receive(), timeout=5.0)
                        if msg.type == aiohttp.WSMsgType.TEXT and json.loads(msg.data).get('event') == 'done':
                            break

    import sys
    if sys.platform == 'win32':
        loop = asyncio.SelectorEventLoop()
        try:
            loop.run_until_complete(_run())
        finally:
            loop.close()
    else:
        asyncio.run(_run())


def test_wav_file_streamer_and_gui_import(tmp_path):
    from app.audio_io import WavFileStreamer, load_audio_16k
    import app.gui as gui_mod

    wav_p = tmp_path / 'in_24k.wav'
    sr = 24000
    pcm = (np.sin(2 * np.pi * 440 * np.arange(sr // 2) / sr) * 8000).astype('<i2')
    with wave.open(str(wav_p), 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

    arr16 = load_audio_16k(str(wav_p))
    assert arr16.dtype == np.float32
    assert 7900 <= arr16.size <= 8100

    got = []
    done = []
    st = WavFileStreamer(str(wav_p), got.append, on_done=lambda: done.append(True), realtime=False)
    st.start()
    st._thread.join(timeout=5.0)
    assert done == [True]
    assert sum(len(x) for x in got) == arr16.size
    assert hasattr(gui_mod, 'LIVoiceDesktopApp')


def test_extension_manifest_files_and_device_controls():
    ext = ROOT / 'extension'
    manifest = json.loads((ext / 'manifest.json').read_text(encoding='utf-8'))
    assert manifest['manifest_version'] == 3
    for perm in ('tabCapture', 'offscreen', 'storage', 'scripting'):
        assert perm in manifest['permissions']

    for rel in (
        'sw.js', 'offscreen.html', 'offscreen.js',
        'capture-worklet.js', 'playback-worklet.js',
        'subtitle-overlay.js', 'popup.html', 'popup.css', 'popup.js',
        'icons/icon16.png', 'icons/icon32.png', 'icons/icon48.png', 'icons/icon128.png',
    ):
        p = ext / rel
        assert p.is_file() and p.stat().st_size > 0, f'missing/empty {p}'
        if rel.endswith('.png'):
            assert p.read_bytes()[:8] == b'\x89PNG\r\n\x1a\n'

    popup_html = (ext / 'popup.html').read_text(encoding='utf-8')
    popup_js = (ext / 'popup.js').read_text(encoding='utf-8')
    for stage in ('encoder', 'thinker', 'talker', 'flow', 'hift'):
        assert f'id="dev_{stage}"' in popup_html
    assert '/api/devices' in popup_js
    assert '/api/config' in popup_js


def test_ov_host_si_and_talker_contract():
    import types
    import torch
    from runtime.patch import _OVHostSI, _OVHostTalker

    cfg = types.SimpleNamespace(
        audio_ids=[248076],
        talker_bridge_layer=-1,
        talker_sos_token=6561,
        talker_eos_token=6562,
        talker_task_token=6563,
        talker_fill_token=6564,
        speech_token_size=6561,
        talker_vocab_size=6565,
    )
    tk_emb = torch.randn(6565, 16, dtype=torch.bfloat16)
    tk_head = torch.randn(6565, 16, dtype=torch.bfloat16)
    talker = _OVHostTalker(cfg, tk_emb, tk_head)
    assert talker.speech_embedding.weight.dtype == torch.float32
    assert talker.llm_decoder.weight.dtype == torch.float32
    assert talker.speech_head is talker.llm_decoder
    sos = talker.sos_embed()
    assert sos.shape == (1, 1, 16) and sos.dtype == torch.float32
    logits = talker.llm_decoder(sos)
    assert logits.shape == (1, 1, 6565) and logits.dtype == torch.float32

    th_emb = torch.randn(100, 32, dtype=torch.bfloat16)
    tk_txt = torch.randn(100, 32, dtype=torch.bfloat16)
    enc_cfg = types.SimpleNamespace(sliding_window=750)
    host = _OVHostSI(cfg, th_emb, tk_txt, talker, enc_cfg, audio_processor=object())
    assert host.audio_encoder.encoder.config.sliding_window == 750
    assert host.STREAM_TOKEN_HOP_LEN == 25
    assert host.STREAM_SAMPLES_PER_MEL == 480

    # inject_audio_features works without nn.Module errors
    pad_ids = torch.tensor([[248076, 248076]], dtype=torch.long)
    h = torch.zeros(1, 2, 32, dtype=torch.bfloat16)
    af = torch.ones(2, 32, dtype=torch.float32)
    injected = host.inject_audio_features(pad_ids, h, [af])
    assert torch.allclose(injected, torch.ones_like(h))

    # pick_bridge_hidden + gather_answer_hidden + build_stream_talker_condition
    out_stub = types.SimpleNamespace(last_hidden_state=torch.randn(1, 4, 32, dtype=torch.float32))
    picked = host.pick_bridge_hidden(out_stub)
    am = torch.tensor([[0, 0, 1, 1]], dtype=torch.long)
    gathered, lens = host.gather_answer_hidden(picked, am)
    assert gathered.shape == (1, 2, 32) and int(lens[0]) == 2
    seen = {}

    def _fake_fuse(bh, th):
        seen['bh'] = bh.shape
        seen['th'] = th.shape
        return torch.zeros(bh.size(0), bh.size(1), 16, dtype=torch.float32)

    host._fuse_talker_condition = _fake_fuse
    cond = host.build_stream_talker_condition(gathered, torch.tensor([[1, 2]], dtype=torch.long))
    assert cond.shape == (1, 2, 16)
    assert seen == {'bh': (1, 2, 32), 'th': (1, 2, 32)}


def test_async_hift_emits_pcm():
    import torch
    from runtime.async_hift import AsyncHiFT

    class _FakeInnerHiFT:
        scale = 480

        def __init__(self):
            self.total_frames = 0
            self.total_samples = 0

        def feed(self, new_mel, finalize=False, *, flush_tail=False):
            n = int(new_mel.size(-1))
            self.total_frames += n
            out = torch.full((1, n * self.scale), 0.25, dtype=torch.float32)
            self.total_samples += int(out.size(-1))
            return out

    got = []
    done_events = []
    ah = AsyncHiFT(
        _FakeInnerHiFT(),
        emit=lambda chunk: got.append(chunk.detach().float().cpu().numpy().reshape(-1)),
        max_pending=4,
        on_done=lambda *a: done_events.append(a),
    )
    try:
        ret = ah.feed(torch.zeros(1, 80, 4), finalize=False, flush_tail=True)
        assert ret.numel() == 0
        ah.drain()
    finally:
        ah.close()
    assert len(got) == 1
    assert got[0].size == 4 * 480
    assert np.allclose(got[0], 0.25)
    assert len(done_events) == 1


def test_talker_npu_uses_static_lens():
    from runtime.patch import _talker_lens_for_device

    assert _talker_lens_for_device({'dyn_len': 16}, 'NPU') is None
    assert _talker_lens_for_device({'dyn_len': 16}, 'npu.0') is None
    assert _talker_lens_for_device({'dyn_len': 16}, 'GPU.0') == ('dyn',)
    assert _talker_lens_for_device({'dyn_len': 16}, 'CPU') == ('dyn',)
    assert _talker_lens_for_device({'dyn_len': 0}, 'GPU.0') is None
