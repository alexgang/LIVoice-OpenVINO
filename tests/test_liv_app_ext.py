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


def test_talker_collapse_guard_and_stream_generate():
    import types
    import torch
    from runtime.patch import (
        _OVHostTalker,
        _adaptive_talker_cap,
        _detect_talker_collapse,
    )

    assert _adaptive_talker_cap(0, 750) == 750
    assert _adaptive_talker_cap(1, 750) == 56
    assert _adaptive_talker_cap(10, 750) == 160
    assert _adaptive_talker_cap(100, 750) == 750

    # Normal diverse sequence passes
    assert _detect_talker_collapse(list(range(40)), 40, 5, 104) is None
    # Normal short speech with repeated words (e.g. WRITE #1/#3) must NOT false-trigger ras_collapse
    short_ras = [(True, 0.55)] * 10 + [(False, 0.45)] * 8
    assert _detect_talker_collapse(list(range(28)), 28, 11, 174, ras_history=short_ras) is None
    moderate_ras = [(True, 0.55)] * 14 + [(False, 0.45)] * 10
    assert _detect_talker_collapse(list(range(40)), 40, 5, 90, ras_history=moderate_ras) is None
    # Sustained runaway RAS-masked droning collapse triggers ras_collapse
    collapse_ras = [(True, 0.65)] * 19 + [(False, 0.50)] * 5
    assert _detect_talker_collapse(list(range(40)), 40, 3, 62, ras_history=collapse_ras) == 'ras_collapse'
    # Single-token stall: 12 identical tokens at n >= 15
    assert _detect_talker_collapse([1, 2, 3] + [7] * 11, 7, 5, 104) == 'repeat_stall'
    # Periodic stutter loop (period 2 & period 4 repeated 4x)
    assert _detect_talker_collapse([10, 20] * 3 + [10], 20, 5, 104) == 'repeat_loop'
    assert _detect_talker_collapse([1, 2, 3, 4] * 3 + [1, 2, 3], 4, 5, 104) == 'repeat_loop'
    # Low diversity over last 32 tokens (< 0.30 -> <= 9 unique), non-periodic
    low_div = [0, 1, 2, 3, 4, 5, 6, 7, 7, 6, 5, 4, 3, 2, 1, 0,
               0, 2, 4, 6, 1, 3, 5, 7, 7, 5, 3, 1, 6, 4, 2]
    assert _detect_talker_collapse(low_div, 0, 5, 104) == 'low_diversity'
    # Over-stretched low-diversity tail
    stretch = list(range(60)) + ([100, 101, 102, 103, 104, 105, 106, 107, 108, 109] * 2) + [100, 101, 102]
    assert _detect_talker_collapse(stretch, 103, 2, 120) == 'stretch_collapse'
    # Adaptive cap
    assert _detect_talker_collapse(list(range(64)), 64, 1, 64) == 'ratio_cap'

    # End-to-end _OVHostTalker.stream_generate with fake graph forcing token 7 forever
    cfg = types.SimpleNamespace(
        talker_sos_token=6561,
        talker_eos_token=6562,
        talker_task_token=6563,
        talker_fill_token=6564,
        speech_token_size=6561,
        talker_vocab_size=6565,
    )
    tk_emb = torch.zeros(6565, 8, dtype=torch.float32)
    tk_head = torch.zeros(6565, 8, dtype=torch.float32)
    tk_head[7, 0] = 50.0
    talker = _OVHostTalker(cfg, tk_emb, tk_head)

    class _FakeGraph:
        def prefill(self, x):
            out = torch.zeros(1, x.size(1), 8, dtype=torch.float32)
            out[..., 0] = 1.0
            return out

        def step(self, x):
            return self.prefill(x)

    state = types.SimpleNamespace(
        dtype=torch.float32,
        device=torch.device('cpu'),
        pending=talker.sos_embed(),
        graph=_FakeGraph(),
        past_key_values=None,
        decoded=[],
        cond_consumed=0,
        n_seg=0,
        n_fill=0,
        n_segcap=0,
        seg_lens=[],
        finished=False,
        last_stop_reason=None,
        guard_stop_reason=None,
    )
    cond = torch.zeros(1, 3, 8, dtype=torch.float32)
    toks = list(talker.stream_generate(state, cond_chunk=cond, max_speech_tokens=200, top_k=1, tau_r=1.0))
    assert state.last_stop_reason == 'fill'
    assert state.guard_stop_reason == 'repeat_stall'
    assert state.n_fill == 1
    assert state.pending is None
    assert len(toks) == 14
    assert len(state.decoded) == 14
    assert state.seg_lens == [14]

    # Natural fill_token stop leaves guard_stop_reason as None
    tk_head2 = torch.zeros(6565, 8, dtype=torch.float32)
    tk_head2[6564, 0] = 50.0
    talker2 = _OVHostTalker(cfg, tk_emb, tk_head2)
    state2 = types.SimpleNamespace(
        dtype=torch.float32,
        device=torch.device('cpu'),
        pending=talker2.sos_embed(),
        graph=_FakeGraph(),
        past_key_values=None,
        decoded=[],
        cond_consumed=0,
        n_seg=0,
        n_fill=0,
        n_segcap=0,
        seg_lens=[],
        finished=False,
        last_stop_reason=None,
        guard_stop_reason=None,
    )
    toks2 = list(talker2.stream_generate(state2, cond_chunk=cond, max_speech_tokens=200, top_k=1, tau_r=1.0))
    assert toks2 == []
    assert state2.last_stop_reason == 'fill'
    assert state2.guard_stop_reason is None
    assert state2.n_fill == 1

    # Immediate abort event stops stream_generate before running any step
    import threading
    abort_evt = threading.Event()
    abort_evt.set()
    talker._abort_evt = abort_evt
    state3 = types.SimpleNamespace(
        dtype=torch.float32,
        device=torch.device('cpu'),
        pending=talker.sos_embed(),
        graph=_FakeGraph(),
        past_key_values=None,
        decoded=[],
        cond_consumed=0,
        n_seg=0,
        n_fill=0,
        n_segcap=0,
        seg_lens=[],
        finished=False,
        last_stop_reason=None,
        guard_stop_reason=None,
    )
    toks3 = list(talker.stream_generate(state3, cond_chunk=cond, max_speech_tokens=200, top_k=1, tau_r=1.0))
    assert toks3 == []
    assert state3.last_stop_reason == 'fill'


def test_winmm_player_wavehdr_and_drain_stop(tmp_path):
    import ctypes
    from app.audio_io import _WAVEHDR, WinMMPCMPlayer

    assert _WAVEHDR._fields_[0] == ('lpData', ctypes.c_void_p)

    samples = (np.sin(2 * np.pi * 440 * np.arange(2400) / 24000) * 0.2).astype(np.float32)
    for drain in (True, False):
        out_wav = tmp_path / f'out_drain_{int(drain)}.wav'
        pl = WinMMPCMPlayer(sample_rate=24000, muted=True, wav_path=str(out_wav))
        pl.start()
        pl.write(samples)
        pl.stop(drain=drain)
        assert out_wav.is_file()
        with wave.open(str(out_wav), 'rb') as wf:
            assert wf.getframerate() == 24000
            assert wf.getnframes() == samples.size


def test_ov_stream_handle_fade_and_silence_finish_helpers():
    from runtime.patch import _FADE_IN_24K, _dual_thinker_limits

    assert _FADE_IN_24K.size == 240
    assert _FADE_IN_24K.dtype == np.float32
    assert float(_FADE_IN_24K[0]) == pytest.approx(0.0, abs=1e-6)
    assert float(_FADE_IN_24K[-1]) == pytest.approx(1.0, abs=1e-6)
    assert np.all(np.diff(_FADE_IN_24K) >= -1e-7)

    assert _dual_thinker_limits(2048) == {}
    lim = _dual_thinker_limits(1024)
    assert 0 < lim['start_soft'] <= lim['start_hard'] < lim['switch_hard'] <= 1024
    assert lim['start_soft'] < lim['switch_soft'] <= lim['switch_hard']
    assert lim['min_context'] > 0


def test_all_ten_directions_config_bridge_and_extension():
    from runtime import device_config as dc
    from runtime.patch import MockLiveEngine

    expected = (
        'en2zh', 'zh2en', 'zh2ja', 'ja2zh', 'zh2ko',
        'ko2zh', 'en2ja', 'ja2en', 'en2ko', 'ko2en',
    )
    assert len(dc.DIRECTIONS) == 10
    assert tuple(dc.DIRECTIONS) == expected
    for d in expected:
        assert d in dc.DIRECTION_LABELS
        res, warns = dc.validate_config({'direction': d}, available_ids=['CPU'])
        assert res['direction'] == d
        assert not any('direction=' in w for w in warns)

    # Mock engine produces target-language text for new directions (e.g. zh2ko, ja2en)
    eng = MockLiveEngine()
    eng.load()
    for d in ('zh2ko', 'ja2en'):
        texts, pcms = [], []
        sess = eng.create_session(direction=d, on_text=texts.append, on_pcm=pcms.append)
        wav = (np.sin(2 * np.pi * 440 * np.arange(44000) / 16000) * 0.1).astype(np.float32)
        sess.push_pcm(wav)
        sess.finish()
        assert len(texts) >= 1 and len(pcms) >= 1

    # Extension popup lists all 10 directions
    popup_html = (ROOT / 'extension' / 'popup.html').read_text(encoding='utf-8')
    for d in expected:
        assert f'<option value="{d}">' in popup_html

    # Bridge /api/devices exposes all 10 directions and labels
    aiohttp = pytest.importorskip('aiohttp')
    from aiohttp import test_utils
    from server.bridge import BridgeApp

    async def _run():
        bridge = BridgeApp(eng, host='127.0.0.1', port=0)
        async with test_utils.TestServer(bridge.make_aiohttp_app()) as srv:
            async with test_utils.TestClient(srv) as client:
                r = await client.get('/api/devices')
                assert r.status == 200
                data = await r.json()
                assert tuple(data['directions']) == expected
                for d in expected:
                    assert d in data['direction_labels']

    import sys
    if sys.platform == 'win32':
        loop = asyncio.SelectorEventLoop()
        try:
            loop.run_until_complete(_run())
        finally:
            loop.close()
    else:
        asyncio.run(_run())


def test_wasapi_decode_and_loopback_probe():
    import sys
    import time
    from app.audio_io import WasapiLoopbackCapture, _decode_wasapi_buffer, has_wasapi_loopback

    # Float32 stereo -> mono average
    f32 = np.array([[0.5, -0.5], [0.2, 0.6]], dtype='<f4')
    dec_f32 = _decode_wasapi_buffer(f32.tobytes(), channels=2, bits=32, is_float=True)
    assert np.allclose(dec_f32, np.array([0.0, 0.4], dtype=np.float32), atol=1e-6)

    # Int16 stereo -> mono
    i16 = np.array([[16384, 16384], [-16384, 0]], dtype='<i2')
    dec_i16 = _decode_wasapi_buffer(i16.tobytes(), channels=2, bits=16, is_float=False)
    assert np.allclose(dec_i16, np.array([0.5, -0.25], dtype=np.float32), atol=1e-4)

    # Int24 stereo (signed LE): +0x400000 (+0.5) and -0x400000 (-0.5)
    raw24 = bytes([
        0x00, 0x00, 0x40, 0x00, 0x00, 0x40,
        0x00, 0x00, 0xC0, 0x00, 0x00, 0xC0,
    ])
    dec_i24 = _decode_wasapi_buffer(raw24, channels=2, bits=24, is_float=False)
    assert np.allclose(dec_i24, np.array([0.5, -0.5], dtype=np.float32), atol=1e-5)

    # Int32 mono
    i32 = np.array([1073741824, -1073741824], dtype='<i4')
    dec_i32 = _decode_wasapi_buffer(i32.tobytes(), channels=1, bits=32, is_float=False)
    assert np.allclose(dec_i32, np.array([0.5, -0.5], dtype=np.float32), atol=1e-6)

    avail = has_wasapi_loopback()
    assert isinstance(avail, bool)
    if sys.platform == 'win32' and avail:
        chunks = []
        cap = WasapiLoopbackCapture(chunks.append, sample_rate=16000, chunk_ms=100)
        cap.start()
        try:
            t_end = time.perf_counter() + 0.5
            while not chunks and time.perf_counter() < t_end:
                time.sleep(0.02)
        finally:
            cap.stop()
        assert len(chunks) >= 1
        assert chunks[0].dtype == np.float32
        assert chunks[0].size > 0


def test_dual_thinker_repeat_guard_and_stage2_pipeline():
    import queue
    import threading
    import torch
    from inference.infer_streaming import repeat_constraint
    from runtime.patch import LiveMetrics, OVStreamHandle, _dual_thinker_limits

    lim = _dual_thinker_limits(1024)
    assert 0 < lim['start_soft'] <= lim['start_hard'] < lim['switch_hard'] <= 1024
    assert 1024 - lim['switch_hard'] >= 192
    assert lim['start_soft'] < lim['switch_soft'] <= lim['switch_hard']

    constrain = repeat_constraint(no_repeat_ngram_size=0, max_consecutive_repeats=3)
    assert constrain is not None
    # Ban 4th consecutive identical token ('8' runaway)
    logits = torch.zeros(32, dtype=torch.float32)
    logits[8] = 10.0
    out_ban = constrain(logits, [1, 8, 8, 8])
    assert torch.isneginf(out_ban[8])
    # Allow 3rd consecutive and non-consecutive repeat
    out_ok3 = constrain(logits, [1, 8, 8])
    assert not torch.isneginf(out_ok3[8])
    out_ok_nonadj = constrain(logits, [8, 1, 8, 2, 8])
    assert not torch.isneginf(out_ok_nonadj[8])

    # Exercise Stage 2 worker loop + barrier drain + abort/close cleanly
    order = []
    h = object.__new__(OVStreamHandle)
    h._abort = threading.Event()
    h._push_lock = threading.Lock()
    h._closed = False
    h._speech_q = queue.Queue(maxsize=4)
    h._speech_err = None
    h._ka_bg = None
    h._async_hift = None
    h.session = None
    h.on_metrics = None
    h.metrics = LiveMetrics()
    h.engine = type('_E', (), {'_model': None, '_log': lambda *a: None})()

    def _fake_synth(cond, piece, ref_snap, wid, src_sec, src_done, th_pos, emit):
        order.append(wid)
        emit(wid)

    h._run_speech_synth = _fake_synth
    h._speech_thread = threading.Thread(target=h._speech_worker_loop, daemon=True)
    h._speech_thread.start()
    emitted = []
    for wid in (1, 2, 3):
        assert h._put_speech(('synth', None, f'p{wid}', None, wid, float(wid), False, 100, emitted.append))
    h._drain_speech(timeout=5.0)
    assert order == [1, 2, 3]
    assert emitted == [1, 2, 3]
    h.request_abort()
    assert not h._put_speech(('synth', None, 'drop', None, 4, 4.0, False, 100, emitted.append))
    h.close()
    assert h._closed is True
    assert order == [1, 2, 3]


def test_gui_push_audio_and_infer_loop():
    import queue
    import threading
    from app.gui import LIVoiceDesktopApp

    app = object.__new__(LIVoiceDesktopApp)
    app._running = True
    app._audio_in_q = queue.Queue(maxsize=16)
    seen = []

    class _FakeSess:
        def push_pcm(self, wav16):
            seen.append(wav16.copy())

    t = threading.Thread(target=app._infer_loop, args=(_FakeSess(), app._audio_in_q), daemon=True)
    t.start()
    chunk1 = np.array([0.1, 0.2, 0.3], dtype=np.float32)
    chunk2 = np.array([-0.1, 0.0], dtype=np.float32)
    app._push_audio(chunk1)
    app._push_audio(chunk2)
    app._audio_in_q.put(None)
    t.join(timeout=3.0)
    assert not t.is_alive()
    merged = np.concatenate(seen)
    assert merged.dtype == np.float32
    assert np.allclose(merged, np.concatenate([chunk1, chunk2]))


def test_talker_periodic_and_guard_reset():
    import types
    import torch
    from runtime.patch import OVStreamHandle, _OVHostTalker, _should_reset_talker

    assert _should_reset_talker(147, '早上好，', 'ras_collapse') == 'guard'
    assert _should_reset_talker(800, '这是一句话。', None) is None
    assert _should_reset_talker(1024, '这是一句话。', None) == 'sentence'
    assert _should_reset_talker(1200, 'Done!”', None) == 'sentence'
    assert _should_reset_talker(1200, '还在句中，', None) is None
    assert _should_reset_talker(2048, '还在句中，', None) == 'hard'

    cfg = types.SimpleNamespace(
        talker_sos_token=6561,
        talker_eos_token=6562,
        talker_task_token=6563,
        talker_fill_token=6564,
        speech_token_size=6561,
        talker_vocab_size=6565,
    )
    tk_emb = torch.ones(6565, 8, dtype=torch.float32) * 0.5
    tk_head = torch.zeros(6565, 8, dtype=torch.float32)
    talker = _OVHostTalker(cfg, tk_emb, tk_head)

    class _FakeGraph:
        def __init__(self):
            self.pos = 1500
            self.pin_sos = True
            self.visible_start = torch.tensor(42, dtype=torch.long)
            self.reset_calls = 0

        def reset(self):
            self.pos = 0
            self.visible_start.zero_()
            self.reset_calls += 1

    graph = _FakeGraph()
    decoder_sentinel = object()
    h = object.__new__(OVStreamHandle)
    h.session = types.SimpleNamespace(
        model=types.SimpleNamespace(talker=talker),
        talker=types.SimpleNamespace(graph=graph, decoded=[1, 2, 3]),
        decoder=decoder_sentinel,
        previous_talker_write=(1400, 50),
        talker_history=[(1, 2)],
        _sentence_reset_pending=True,
    )
    h._reset_talker_state()
    assert graph.reset_calls == 1
    assert graph.pos == 0
    assert int(graph.visible_start) == 0
    assert h.session.previous_talker_write == (0, None)
    assert h.session.talker_history == []
    assert h.session._sentence_reset_pending is False
    assert h.session.talker.pending is not None
    assert h.session.talker.pending.shape == (1, 1, 8)
    assert h.session.decoder is decoder_sentinel
