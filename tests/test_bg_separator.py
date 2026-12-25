"""Unit & integration tests for LIVoice-Simul v1.2.0 BGM/vocals separation Phase 1."""
from __future__ import annotations

import asyncio
import json
import math
import os
import shutil
import subprocess
import sys
import time

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def test_block_resampler_lengths_and_tone():
    from runtime.bg_separator import BlockResampler

    sr_in, sr_out = 48000, 44100
    dur_s = 2.0
    n_in = int(sr_in * dur_s)
    t = np.arange(n_in, dtype=np.float32) / sr_in
    tone = np.stack([
        0.5 * np.sin(2.0 * math.pi * 440.0 * t),
        0.3 * np.sin(2.0 * math.pi * 880.0 * t),
    ], axis=0)

    rs_in = BlockResampler(sr_in, sr_out, 2, block_in=4800)
    rs_back = BlockResampler(sr_out, sr_in, 2, block_in=4410)
    rs_voc = BlockResampler(sr_out, 16000, 1, block_in=4410)

    mids = []
    for i in range(0, n_in, 4800):
        mids.append(rs_in.push(tone[:, i:i + 4800]))
    mids.append(rs_in.push(np.zeros((2, 0), np.float32), final=True))
    mid = np.concatenate(mids, axis=1)
    assert abs(mid.shape[1] - int(sr_out * dur_s)) <= 2

    outs = [rs_back.push(mid)]
    outs.append(rs_back.push(np.zeros((2, 0), np.float32), final=True))
    out48 = np.concatenate(outs, axis=1)
    assert abs(out48.shape[1] - n_in) <= 4

    # Interior sine correlation should be very high (no seam artifacts)
    sl = slice(4800, n_in - 4800)
    corr = float(np.corrcoef(tone[0, sl], out48[0, sl])[0, 1])
    assert corr > 0.99

    vocs = [rs_voc.push(mid[:1])]
    vocs.append(rs_voc.push(np.zeros((1, 0), np.float32), final=True))
    voc16 = np.concatenate(vocs, axis=1)
    assert abs(voc16.shape[1] - int(16000 * dur_s)) <= 4


def test_streaming_separator_contiguous_gaps_overlap_and_fallback():
    from runtime.bg_separator import MockDemucsCore, SR_IN, StreamingSeparator

    # 1. Contiguous blocks + gap zero-fill + overlap trim + partial-tail flush
    bg_blocks = []
    voc_blocks = []
    sep = StreamingSeparator(
        lambda t_s, pcm, n: bg_blocks.append((t_s, pcm, n)),
        on_vocals=lambda t_s, v: voc_blocks.append((t_s, v)),
        core_factory=lambda _xml, _dev: MockDemucsCore(device='FAKE'),
    ).start()

    step = 4800  # 100 ms @ 48 kHz
    t = np.arange(step, dtype=np.float32) / SR_IN
    frame_s16 = (np.stack([0.2 * np.sin(2 * math.pi * 220 * t)] * 2, axis=1) * 32767.0).astype('<i2').tobytes()

    # Push 0..8.5s with one 0.2s gap and one 0.1s overlap duplicate
    idx = 0
    for k in range(86):
        if k == 10:
            idx += step * 2  # simulate lost 200 ms uplink
        if k == 20:
            sep.push(idx - step, frame_s16, channels=2, rate=SR_IN)  # duplicate
        sep.push(idx, frame_s16, channels=2, rate=SR_IN)
        idx += step

    sep.flush()
    sep.join(timeout=15.0)
    st = sep.status()
    assert st['state'] == 'stopped'
    assert st['bg_up_gaps'] == 1
    assert len(bg_blocks) >= 8
    assert len(voc_blocks) >= 1

    # Verify t_start continuity across emitted BGM blocks
    cur_t = bg_blocks[0][0]
    for t_s, pcm, n_frames in bg_blocks:
        assert abs(t_s - cur_t) < 1e-3
        assert len(pcm) == n_frames * 4
        cur_t += n_frames / float(SR_IN)

    # 2. Missing model -> unavailable
    sep_miss = StreamingSeparator(
        lambda *_a: None,
        model_path='',
    ).start()
    sep_miss.join(timeout=5.0)
    assert sep_miss.status()['state'] == 'unavailable'

    # 3. Inference exception -> unavailable
    class _BrokenCore:
        device = 'BROKEN'
        compile_s = 0.0

        def separate(self, _mix):
            raise RuntimeError('boom')

    sep_err = StreamingSeparator(
        lambda *_a: None,
        core_factory=lambda _xml, _dev: _BrokenCore(),
    ).start()
    for k in range(82):
        sep_err.push(k * step, frame_s16, channels=2, rate=SR_IN)
    sep_err.flush()
    sep_err.join(timeout=10.0)
    assert sep_err.status()['state'] == 'unavailable'
    assert 'boom' in sep_err.status()['reason']


def test_bg_binary_protocol_and_bridge_ws_roundtrip():
    from aiohttp import WSMsgType
    from aiohttp.test_utils import TestClient, TestServer
    from runtime.patch import MockLiveEngine
    from server.bridge import (
        BridgeApp,
        PROTO_BG_OUT,
        PROTO_DUB_OUT,
        PROTO_PCM_IN,
        PROTO_PCM_OUT,
        pack_bg_in,
        pack_bg_out,
        pack_dub_out,
        unpack_bg_in,
        unpack_bg_out,
        unpack_dub_out,
    )

    pcm_test = (np.arange(16, dtype='<i2')).tobytes()
    assert unpack_bg_in(pack_bg_in(48000 * 5, 48000, 2, pcm_test)) == (240000, 48000, 2, pcm_test)
    assert unpack_bg_out(pack_bg_out(12.345, 48000, 2, pcm_test)) == pytest.approx((12.345, 48000, 2, pcm_test))
    assert unpack_dub_out(pack_dub_out(3.75, 7, 2, pcm_test)) == pytest.approx((3.75, 7, 2, pcm_test))

    async def _run():
        eng = MockLiveEngine()
        eng.load()
        br = BridgeApp(eng)
        async with TestClient(TestServer(br.make_aiohttp_app())) as cli:
            # Verify /api/devices exposes bg metadata
            r = await cli.get('/api/devices')
            info = await r.json()
            assert 'bg_delay_options' in info
            assert 'bg_model_available' in info

            # Case A: bg_keep=True -> emits 0x04 BGM + 0x05 dub (never 0x02!)
            ws = await cli.ws_connect('/ws')
            await ws.send_json({
                'event': 'start',
                'direction': 'en2zh',
                'chunk_ms': 2560,
                'bg_keep': True,
                'bg_delay_sec': 12.0,
            })
            ready = await ws.receive_json()
            assert ready['event'] == 'ready'
            assert ready['bg_keep'] is True
            assert 'bg_status' in ready

            # Feed 3.0 s of 16 kHz mono (triggers 1 Mock WRITE -> 0x05)
            s16_mono = (np.zeros(1600, dtype='<i2')).tobytes()
            for _ in range(30):
                await ws.send_bytes(bytes([PROTO_PCM_IN]) + s16_mono)

            # Feed 8.5 s of 48 kHz stereo (triggers MockDemucsCore -> 0x04)
            s16_st = (np.zeros(4800 * 2, dtype='<i2')).tobytes()
            for i in range(85):
                await ws.send_bytes(pack_bg_in(i * 4800, 48000, 2, s16_st))

            got_02 = 0
            got_04 = 0
            got_05 = 0
            got_bg_status = 0
            deadline = time.monotonic() + 8.0
            while time.monotonic() < deadline and not (got_04 >= 1 and got_05 >= 1):
                try:
                    msg = await ws.receive(timeout=0.5)
                except asyncio.TimeoutError:
                    continue
                if msg.type == WSMsgType.TEXT:
                    data = json.loads(msg.data)
                    if data.get('event') == 'bg_status':
                        got_bg_status += 1
                elif msg.type == WSMsgType.BINARY and msg.data:
                    op = msg.data[0]
                    if op == PROTO_PCM_OUT:
                        got_02 += 1
                    elif op == PROTO_BG_OUT:
                        t_s, sr, ch, _p = unpack_bg_out(msg.data)
                        assert sr == 48000 and ch == 2 and t_s >= 0.0
                        got_04 += 1
                    elif op == PROTO_DUB_OUT:
                        t_s, wid, sub_idx, _p = unpack_dub_out(msg.data)
                        assert wid >= 1 and sub_idx == 0 and t_s >= 0.0
                        got_05 += 1
                else:
                    break

            assert got_02 == 0, 'bg_keep=True must NOT emit legacy 0x02'
            assert got_05 >= 1, 'bg_keep=True must emit stamped 0x05 dub'
            assert got_04 >= 1, 'bg_keep=True must emit 0x04 BGM block'
            assert ready['bg_status']['state'] in ('starting', 'ok') or got_bg_status >= 1

            # Mid-session toggle off
            await ws.send_json({'event': 'bg_keep', 'on': False})
            saw_off = False
            for _ in range(10):
                try:
                    msg = await ws.receive(timeout=0.5)
                except asyncio.TimeoutError:
                    break
                if msg.type == WSMsgType.TEXT:
                    d = json.loads(msg.data)
                    if d.get('event') == 'bg_status' and d.get('state') == 'off':
                        saw_off = True
                        break
            assert saw_off
            await ws.send_json({'event': 'stop'})
            await ws.close()

            # Case B: bg_keep=False -> emits legacy 0x02 (never 0x05!)
            ws2 = await cli.ws_connect('/ws')
            await ws2.send_json({'event': 'start', 'direction': 'en2zh', 'chunk_ms': 2560, 'bg_keep': False})
            ready2 = await ws2.receive_json()
            assert ready2['event'] == 'ready' and ready2['bg_keep'] is False
            for _ in range(30):
                await ws2.send_bytes(bytes([PROTO_PCM_IN]) + s16_mono)
            got2_02 = 0
            got2_05 = 0
            deadline2 = time.monotonic() + 3.0
            while time.monotonic() < deadline2 and got2_02 == 0:
                try:
                    msg = await ws2.receive(timeout=0.3)
                except asyncio.TimeoutError:
                    continue
                if msg.type == WSMsgType.BINARY and msg.data:
                    if msg.data[0] == PROTO_PCM_OUT:
                        got2_02 += 1
                    elif msg.data[0] == PROTO_DUB_OUT:
                        got2_05 += 1
            assert got2_02 >= 1 and got2_05 == 0
            await ws2.send_json({'event': 'stop'})
            await ws2.close()

    asyncio.run(_run())


def test_stream_handle_monotonic_t_start_after_silence():
    import queue
    import threading
    import torch
    from runtime.patch import LiveMetrics, OVStreamHandle

    # Build minimal OVStreamHandle shell without loading real OV weights
    h = OVStreamHandle.__new__(OVStreamHandle)
    h.cfg = {'chunk_ms': 2560}
    h._abort = threading.Event()
    h._closed = False
    h._push_lock = threading.Lock()
    h._thinker_q = queue.Queue(maxsize=4)
    h._in_samples = 0
    h._enc_chunk_start_s = None
    h._pending_write_t_start_s = None
    h._enc_pending_src = np.empty(0, dtype=np.float32)
    h._enc_mel_pending = torch.zeros(128, 0)
    h._enc_chunk_mel = 256
    h._enc_vad_max = 0.0
    h._enc_has_audio = False
    h._enc_vcache = None
    h.metrics = LiveMetrics(chunk_ms=2560, active_devices={})
    h.on_metrics = None

    class _FakeWave:
        hop_length = 160

        def feed(self, wav, finalize=False):
            n_mel = len(wav) // self.hop_length
            return torch.zeros(128, n_mel)

        def reset(self):
            pass

    class _FakeModel:
        audio_encoder = type('E', (), {'encoder': type('EC', (), {'config': None})()})()

        def encode_audio_chunk(self, mel, cache=None):
            return torch.zeros(1, mel.size(-1) // 8, 16), cache

    class _FakeEngine:
        _model = _FakeModel()

    class _FakeGate:
        def __init__(self):
            self.calls = 0
            self.last_chunk_max_score = 0.0

        def push(self, x, final=False):
            self.calls += 1
            if self.calls == 1:
                # 5.0 s leading silence dropped (emits silence reset None)
                return [None]
            self.last_chunk_max_score = 0.8
            return [x]

    h._enc_wave = _FakeWave()
    h.engine = _FakeEngine()
    h.gate = _FakeGate()

    h.push_pcm(np.zeros(16000 * 5, dtype=np.float32))
    assert h._thinker_q.get_nowait()[0] == 'silence_reset'

    h.push_pcm(np.ones(16000 * 3, dtype=np.float32) * 0.1)
    item = h._thinker_q.get_nowait()
    assert item[0] == 'chunk'
    chunk_t_start_s = item[7]
    # True start MUST be ~5.0 s (NOT 0.0 s!)
    assert abs(chunk_t_start_s - 5.0) < 0.05


def test_bgm_mixer_player_alignment_crossfade_and_ducking():
    from app.audio_io import BGMMixerPlayer

    sr = 48000
    mixer = BGMMixerPlayer(delay_sec=2.0, bg_duck_db=-4.0, orig_duck_db=-15.0, use_orig_fallback=True)
    # Before delay buffer fills, render_frame returns not-ready
    out0, ok0 = mixer.render_frame(1920)
    assert not ok0 and float(np.max(np.abs(out0))) == 0.0

    # Push 3 s of original (level 0.4) and separated BGM starting at t=1.0s (level 0.5)
    orig = np.full((sr * 3, 2), 0.4, dtype=np.float32)
    mixer.push_orig_48k(0, orig)
    bgm = np.full((sr * 2, 2), 0.5, dtype=np.float32)
    mixer.push_bgm_48k(1.0, bgm)
    # Push dubbing at t=1.5s for 0.5s (24 kHz mono level 0.2)
    dub = np.full(12000, 0.2, dtype=np.float32)
    mixer.push_dub_24k(dub, t_start=1.5, write_id=1, sub_idx=0)

    # Render 2.5 s in 40 ms blocks
    frames = []
    for _ in range(int(2.5 * sr / 1920)):
        f, ok = mixer.render_frame(1920)
        assert ok
        frames.append(f)
    full = np.concatenate(frames, axis=0)

    # t=0.2..0.8s: fallback orig ducked at -15 dB (~0.4 * 0.1778 = 0.071)
    orig_lvl = float(np.mean(full[int(0.2 * sr):int(0.8 * sr), 0]))
    assert abs(orig_lvl - 0.4 * (10 ** (-15 / 20))) < 0.01

    # t=1.1..1.4s: pure BGM (0.5)
    bgm_lvl = float(np.mean(full[int(1.1 * sr):int(1.4 * sr), 0]))
    assert abs(bgm_lvl - 0.5) < 0.02

    # t=1.6..1.9s: BGM ducked -4 dB (~0.5 * 0.631 = 0.315) + dub (0.2) = ~0.515
    mix_lvl = float(np.mean(full[int(1.6 * sr):int(1.9 * sr), 0]))
    expected_mix = 0.5 * (10 ** (-4 / 20)) + 0.2
    assert abs(mix_lvl - expected_mix) < 0.02

    # t=2.2..2.4s: BGM recovered back toward 0.5
    rec_lvl = float(np.mean(full[int(2.2 * sr):int(2.4 * sr), 0]))
    assert abs(rec_lvl - 0.5) < 0.02


def test_bg_config_validation_and_npu_fallback(tmp_path):
    from runtime import device_config as dc
    from tools import diagnose

    assert dc.default_config(['NPU', 'GPU.0', 'CPU'])['bg_threads'] == 4

    cfg, warns = dc.validate_config(
        {'bg_keep': True, 'bg_device': 'NPU', 'bg_delay_sec': 99.0, 'bg_duck_db': -99.0, 'bg_core_type': 'BOGUS'},
        available_ids=['NPU', 'GPU.0', 'CPU'],
    )
    assert cfg['bg_keep'] is True
    assert cfg['bg_device'] == 'CPU'
    assert cfg['bg_core_type'] == 'ANY_CORE'
    assert cfg['bg_delay_sec'] == 20.0
    assert cfg['bg_duck_db'] == -24.0
    assert any('BGM' in w and 'NPU' in w for w in warns)

    _cfg_g, warns_g = dc.validate_config(
        {'bg_keep': True, 'bg_device': 'GPU.0', 'devices': {'talker': 'GPU.0', 'flow': 'GPU.0'}},
        available_ids=['NPU', 'GPU.0', 'CPU'],
    )
    assert any('iGPU' in w and '2.7 GB' in w for w in warns_g)

    # diagnose._check_bgsep warns when missing, passes when present
    r0 = diagnose._check_bgsep(str(tmp_path))
    assert r0['status'] == 'WARN'
    d = tmp_path / 'models' / 'bgsep'
    d.mkdir(parents=True)
    (d / 'htdemucs_core.xml').write_bytes(b'<net/>')
    (d / 'htdemucs_core.bin').write_bytes(b'\x00' * 16)
    r1 = diagnose._check_bgsep(str(tmp_path))
    assert r1['status'] == 'OK'


def test_streaming_separator_low_mem_guardrail(monkeypatch, tmp_path):
    from runtime import bg_separator as bs

    fake_xml = tmp_path / 'htdemucs_core.xml'
    fake_xml.write_bytes(b'<net/>')
    monkeypatch.setattr(bs, '_sys_avail_mb', lambda: 1200.0)

    sep = bs.StreamingSeparator(
        lambda *_a: None,
        model_path=str(fake_xml),
        device='GPU.0',
    ).start()
    sep.join(timeout=5.0)
    st = sep.status()
    assert st['state'] == 'unavailable'
    assert '1600 MB' in st['reason']


def test_extension_bg_worklet_and_scheduler_node():
    node = shutil.which('node')
    if not node:
        pytest.skip('node not installed')

    ext_dir = os.path.join(ROOT, 'extension')
    # 1. Syntax check ALL JS files in extension/
    for fn in sorted(os.listdir(ext_dir)):
        if fn.endswith('.js'):
            p = os.path.join(ext_dir, fn)
            chk = subprocess.run([node, '--check', p], capture_output=True, text=True, timeout=15)
            assert chk.returncode == 0, f'node --check failed for {fn}:\n{chk.stderr}'

    # 2. Functional test capture-bg-worklet.js + bg-scheduler.js
    script = r"""
const fs = require('fs');
const path = require('path');
const vm = require('vm');
const extDir = process.argv[1];

// Test LivCaptureBgProcessor
const workletCode = fs.readFileSync(path.join(extDir, 'capture-bg-worklet.js'), 'utf8');
let BgProcCls = null;
vm.runInNewContext(workletCode, {
  sampleRate: 48000,
  AudioWorkletProcessor: class { constructor() { this.port = { onmessage: null, postMessage: () => {} }; } },
  registerProcessor: (_name, cls) => { BgProcCls = cls; },
  Int16Array, Math, Number, Boolean,
});
const proc = new BgProcCls({ processorOptions: { frameMs: 100, enabled: true } });
const posted = [];
proc.port.postMessage = (m) => posted.push(m);
const l = new Float32Array(128).fill(0.5);
const r = new Float32Array(128).fill(-0.5);
// 40 quanta * 128 = 5120 frames (> 4800 -> 1 frame posted)
for (let q = 0; q < 40; q++) proc.process([[l, r]]);
if (posted.length !== 1) throw new Error('expected 1 bg frame, got ' + posted.length);
if (posted[0].sampleIndexBg !== 0 || posted[0].rate !== 48000 || posted[0].ch !== 2) {
  throw new Error('bad bg frame meta: ' + JSON.stringify(posted[0]));
}
// Disable and feed 40 more quanta: sampleIndexBg must advance even while suppressed
proc.port.onmessage({ data: { cmd: 'enable', enabled: false } });
for (let q = 0; q < 40; q++) proc.process([[l, r]]);
if (posted.length !== 1) throw new Error('expected no frame while disabled');
proc.port.onmessage({ data: { cmd: 'enable', enabled: true } });
for (let q = 0; q < 40; q++) proc.process([[l, r]]);
if (posted.length !== 2 || posted[1].sampleIndexBg < 9600) {
  throw new Error('sampleIndexBg drifted while disabled: ' + JSON.stringify(posted[1]));
}

// Test bg-scheduler.js
const bg = require(path.join(extDir, 'bg-scheduler.js'));
const rawPcm = new Int16Array([1000, -1000, 2000, -2000]);
const pktIn = bg.packBgInPacket(48000 * 10, 48000, 2, rawPcm.buffer);
const dvIn = new DataView(pktIn);
if (dvIn.getUint8(0) !== 0x03 || dvIn.getUint32(4, true) !== 480000 || dvIn.getUint16(12, true) !== 48000) {
  throw new Error('packBgInPacket mismatch');
}

// Build mock 0x04 packet
const bgOutBuf = new ArrayBuffer(16 + 48000 * 4);
const dvBg = new DataView(bgOutBuf);
dvBg.setUint8(0, 0x04);
dvBg.setFloat64(4, 1.0, true);
dvBg.setUint16(12, 48000, true);
dvBg.setUint16(14, 2, true);
const parsedBg = bg.unpackBgOutPacket(bgOutBuf);
if (Math.abs(parsedBg.tStart - 1.0) > 1e-6 || parsedBg.sampleRate !== 48000 || parsedBg.channels !== 2) {
  throw new Error('unpackBgOutPacket mismatch');
}

// Build mock 0x05 packet
const dubBuf = new ArrayBuffer(24 + 24000 * 2);
const dvDub = new DataView(dubBuf);
dvDub.setUint8(0, 0x05);
dvDub.setFloat64(4, 2.5, true);
dvDub.setUint32(12, 3, true);
dvDub.setUint32(16, 0, true);
const parsedDub = bg.unpackDubOutPacket(dubBuf);
if (Math.abs(parsedDub.tStart - 2.5) > 1e-6 || parsedDub.writeId !== 3 || parsedDub.subIdx !== 0) {
  throw new Error('unpackDubOutPacket mismatch');
}

// Mock AudioContext for scheduler checks
function mkParam(v) {
  const ops = [];
  return {
    value: v,
    ops,
    cancelScheduledValues: (t) => ops.push(['cancel', t]),
    setValueAtTime: (val, t) => ops.push(['set', val, t]),
    linearRampToValueAtTime: (val, t) => ops.push(['ramp', val, t]),
    setTargetAtTime: (val, t, tc) => ops.push(['target', val, t, tc]),
  };
}
const started = [];
const mockCtx = {
  currentTime: 0.0,
  createBuffer: (ch, len, sr) => ({
    duration: len / sr,
    getChannelData: () => new Float32Array(len),
  }),
  createBufferSource: () => {
    const s = {
      buffer: null,
      playbackRate: { value: 1.0 },
      connect: () => {},
      start: (when, offset) => started.push({ when, offset, dur: s.buffer.duration }),
      stop: () => {},
    };
    return s;
  },
};
const origMix = { gain: mkParam(1) };
const bgDuck = { gain: mkParam(1) };
const bgGate = { gain: mkParam(0) };
const sched = new bg.BgAudioScheduler(mockCtx, {
  t0: 0.0, delaySec: 12.0, bgDuckDb: -4.0,
  origMixGain: origMix, bgDuckGain: bgDuck, bgGateGain: bgGate, dubDestNode: {},
});
if (!sched.scheduleBg(parsedBg)) throw new Error('scheduleBg failed');
if (Math.abs(started[0].when - 13.0) > 1e-6) throw new Error('expected bg at 13.0s, got ' + started[0].when);
if (!sched.scheduleDub(parsedDub)) throw new Error('scheduleDub failed');
if (Math.abs(started[1].when - 14.5) > 1e-6) throw new Error('expected dub at 14.5s, got ' + started[1].when);
if (!bgDuck.gain.ops.some((o) => o[0] === 'target' && Math.abs(o[1] - bg.dbToGain(-4.0)) < 1e-4)) {
  throw new Error('expected -4 dB duck op on bgDuck');
}
sched.stopAllBg('test');
if (sched.getStats().reason !== 'test') throw new Error('stopAllBg reason missing');

console.log(JSON.stringify({ ok: true }));
"""
    p = subprocess.run([node, '-e', script, ext_dir], capture_output=True, text=True, timeout=30)
    assert p.returncode == 0, f'node bg test failed:\n{p.stdout}\n{p.stderr}'
    assert json.loads(p.stdout.strip())['ok'] is True
