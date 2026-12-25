"""Unit & integration tests for LIVoice-Simul v1.3.0 Phase 2 video delay alignment."""
from __future__ import annotations

import asyncio
import json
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


def test_bridge_stamped_dub_without_bg_keep_and_text_t_start():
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
        unpack_dub_out,
    )

    async def _run():
        eng = MockLiveEngine()
        eng.load()
        br = BridgeApp(eng)
        async with TestClient(TestServer(br.make_aiohttp_app())) as cli:
            s16_mono = np.zeros(1600, dtype='<i2').tobytes()

            # Case 1: stamped_dub=True, bg_keep=False -> NO Demucs, emits 0x05 + text.t_start
            ws = await cli.ws_connect('/ws')
            await ws.send_json({
                'event': 'start',
                'direction': 'en2zh',
                'chunk_ms': 2560,
                'stamped_dub': True,
                'bg_keep': False,
                'bg_delay_sec': 12.0,
            })
            ready = await ws.receive_json()
            assert ready['event'] == 'ready'
            assert ready['stamped_dub'] is True
            assert ready['bg_keep'] is False
            assert ready['bg_status']['state'] == 'off'

            for _ in range(30):
                await ws.send_bytes(bytes([PROTO_PCM_IN]) + s16_mono)

            got_02 = 0
            got_04 = 0
            got_05 = 0
            text_t_starts = []
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline and not (got_05 >= 1 and text_t_starts):
                try:
                    msg = await ws.receive(timeout=0.4)
                except asyncio.TimeoutError:
                    continue
                if msg.type == WSMsgType.TEXT:
                    data = json.loads(msg.data)
                    if data.get('event') == 'text':
                        assert 't_start' in data and isinstance(data['t_start'], (int, float))
                        assert data['t_start'] >= 0.0
                        text_t_starts.append(data['t_start'])
                elif msg.type == WSMsgType.BINARY and msg.data:
                    op = msg.data[0]
                    if op == PROTO_PCM_OUT:
                        got_02 += 1
                    elif op == PROTO_BG_OUT:
                        got_04 += 1
                    elif op == PROTO_DUB_OUT:
                        t_s, wid, sub_idx, _p = unpack_dub_out(msg.data)
                        assert wid >= 1 and sub_idx == 0 and t_s >= 0.0
                        got_05 += 1
                else:
                    break

            assert got_02 == 0, 'stamped_dub=True must NOT emit legacy 0x02'
            assert got_04 == 0, 'bg_keep=False must NOT emit BGM 0x04'
            assert got_05 >= 1, 'stamped_dub=True must emit stamped 0x05'
            assert len(text_t_starts) >= 1
            await ws.send_json({'event': 'stop'})
            await ws.close()

            # Case 2: bg_keep=True then toggled off mid-session -> MUST keep emitting 0x05!
            ws2 = await cli.ws_connect('/ws')
            await ws2.send_json({
                'event': 'start',
                'direction': 'en2zh',
                'chunk_ms': 2560,
                'bg_keep': True,
                'bg_delay_sec': 12.0,
            })
            ready2 = await ws2.receive_json()
            assert ready2['event'] == 'ready'
            assert ready2['bg_keep'] is True
            assert ready2['stamped_dub'] is True

            # Push a little BGM audio just to verify Demucs started
            s16_st = np.zeros(4800 * 2, dtype='<i2').tobytes()
            await ws2.send_bytes(pack_bg_in(0, 48000, 2, s16_st))

            # Toggle bg_keep OFF mid-session
            await ws2.send_json({'event': 'bg_keep', 'on': False})
            saw_off = False
            deadline_off = time.monotonic() + 5.0
            while time.monotonic() < deadline_off and not saw_off:
                try:
                    msg = await ws2.receive(timeout=0.4)
                except asyncio.TimeoutError:
                    continue
                if msg.type == WSMsgType.TEXT:
                    d = json.loads(msg.data)
                    if d.get('event') == 'bg_status' and d.get('state') == 'off':
                        saw_off = True
            assert saw_off

            # Subsequent speech MUST STILL emit 0x05 (never switch to 0x02)
            for _ in range(30):
                await ws2.send_bytes(bytes([PROTO_PCM_IN]) + s16_mono)

            got2_02 = 0
            got2_05 = 0
            deadline2 = time.monotonic() + 5.0
            while time.monotonic() < deadline2 and got2_05 == 0:
                try:
                    msg = await ws2.receive(timeout=0.4)
                except asyncio.TimeoutError:
                    continue
                if msg.type == WSMsgType.BINARY and msg.data:
                    if msg.data[0] == PROTO_PCM_OUT:
                        got2_02 += 1
                    elif msg.data[0] == PROTO_DUB_OUT:
                        got2_05 += 1
            assert got2_02 == 0 and got2_05 >= 1
            await ws2.send_json({'event': 'stop'})
            await ws2.close()

    asyncio.run(_run())


def test_video_delay_pipeline_node():
    node = shutil.which('node')
    if not node:
        pytest.skip('node not installed')

    ext_dir = os.path.join(ROOT, 'extension')
    for fn in sorted(os.listdir(ext_dir)):
        if fn.endswith('.js'):
            p = os.path.join(ext_dir, fn)
            chk = subprocess.run([node, '--check', p], capture_output=True, text=True, timeout=15)
            assert chk.returncode == 0, f'node --check failed for {fn}:\n{chk.stderr}'

    script = r"""
const assert = require('assert');
const path = require('path');
const extDir = process.argv[1];
const vd = require(path.join(extDir, 'video-delay.js'));
const bg = require(path.join(extDir, 'bg-scheduler.js'));

(async () => {
  // 1. computeTargetDimensions
  assert.deepStrictEqual(vd.computeTargetDimensions(1920, 1080), { width: 1280, height: 720 });
  const odd = vd.computeTargetDimensions(1909, 1073);
  assert.ok(odd.width <= 1280 && odd.height <= 720 && odd.width % 2 === 0 && odd.height % 2 === 0);
  assert.deepStrictEqual(vd.computeTargetDimensions(640, 360), { width: 640, height: 360 });
  assert.deepStrictEqual(vd.computeTargetDimensions(720, 1280), { width: 404, height: 720 });

  // 2. computeEncCap
  assert.ok(vd.computeEncCap(12, 15) >= 495);
  assert.ok(vd.computeEncCap(15, 15) >= 563);

  // Shared leak tracker
  let openFrames = 0;
  function mkFrame(w, h, tsUs) {
    openFrames++;
    let closed = false;
    return {
      displayWidth: w,
      displayHeight: h,
      codedWidth: w,
      codedHeight: h,
      timestamp: tsUs,
      close() {
        if (!closed) {
          closed = true;
          openFrames--;
        }
      },
    };
  }

  let drawCanvasCalls = 0;
  function mkEncCanvas(w, h) {
    return {
      width: w,
      height: h,
      getContext() {
        return { drawImage() { drawCanvasCalls++; } };
      },
    };
  }

  // 3. Codec fallback: VP8 no-preference first; if it errors on first frame (encoded===0), falls back to next!
  const probed = [];
  const chosen = [];
  let failFirstEncoder = true;
  class FallbackEncoder {
    static async isConfigSupported(cfg) {
      probed.push(`${cfg.codec}|${cfg.hardwareAcceleration}`);
      if (cfg.codec === 'vp8' && cfg.hardwareAcceleration === 'no-preference') {
        return { supported: true };
      }
      if (cfg.codec === 'vp8' && cfg.hardwareAcceleration === 'prefer-software') {
        return { supported: true };
      }
      return { supported: false };
    }
    constructor(cb) {
      this._cb = cb;
      this.state = 'unconfigured';
      this.encodeQueueSize = 0;
      this._cfg = null;
    }
    configure(cfg) {
      this._cfg = cfg;
      this.state = 'configured';
    }
    encode(frame, opts) {
      if (failFirstEncoder) {
        failFirstEncoder = false;
        this._cb.error(new Error('first encoder failed'));
        return;
      }
      this._cb.output(
        { timestamp: frame.timestamp, type: opts && opts.keyFrame ? 'key' : 'delta' },
        opts && opts.keyFrame ? { decoderConfig: { codec: this._cfg.codec } } : {}
      );
    }
    close() { this.state = 'closed'; }
  }
  const decodedOrder = [];
  let decOutCb = null;
  class MockDecoder {
    constructor(cb) {
      this._cb = cb;
      decOutCb = cb.output;
      this.state = 'unconfigured';
    }
    configure() { this.state = 'configured'; }
    decode(chunk) {
      decodedOrder.push(chunk);
      this._cb.output(mkFrame(1280, 720, chunk.timestamp));
    }
    close() { this.state = 'closed'; }
  }
  const drawnFrames = [];
  const pFallback = new vd.VideoDelayPipeline({
    t0: 10,
    delaySec: 12,
    encodeFps: 15,
    VideoEncoderCtor: FallbackEncoder,
    VideoDecoderCtor: MockDecoder,
    VideoFrameCtor: function (_c, init) { return mkFrame(1280, 720, init.timestamp); },
    createEncCanvas: mkEncCanvas,
    onCodecSelected: (info) => chosen.push(`${info.codec}|${info.hw}`),
    onDraw: (frame, info) => drawnFrames.push({ ts: frame.timestamp, info }),
  });
  await pFallback.onInputFrame(mkFrame(1920, 1080, 0), 10.0);
  assert.strictEqual(chosen[0], 'vp8|no-preference');
  assert.strictEqual(pFallback.encoder, null, 'broken encoder must reset for fallback');
  await pFallback.onInputFrame(mkFrame(1920, 1080, 0), 10.1);
  assert.strictEqual(chosen[1], 'vp8|prefer-software');
  assert.strictEqual(pFallback.getStats(10.1).encoded, 1);
  assert.strictEqual(openFrames, 0, 'no leaked frames after fallback');
  pFallback.stop();

  // 4. Pre-scale rate limit (15 fps) & backpressure (encodeQueueSize > 4)
  drawCanvasCalls = 0;
  let mockEncRef = null;
  class RateEncoder {
    static async isConfigSupported(cfg) {
      return { supported: cfg.codec === 'vp8' && cfg.hardwareAcceleration === 'no-preference' };
    }
    constructor(cb) {
      this._cb = cb;
      this.state = 'unconfigured';
      this.encodeQueueSize = 0;
      mockEncRef = this;
    }
    configure() { this.state = 'configured'; }
    encode(frame, opts) {
      this._cb.output(
        { timestamp: frame.timestamp, type: opts && opts.keyFrame ? 'key' : 'delta' },
        opts && opts.keyFrame ? { decoderConfig: { codec: 'vp8' } } : {}
      );
    }
    close() { this.state = 'closed'; }
  }
  const drawnMain = [];
  const p = new vd.VideoDelayPipeline({
    t0: 10,
    delaySec: 12,
    encodeFps: 15,
    VideoEncoderCtor: RateEncoder,
    VideoDecoderCtor: MockDecoder,
    VideoFrameCtor: function (_c, init) { return mkFrame(1280, 720, init.timestamp); },
    createEncCanvas: mkEncCanvas,
    onDraw: (frame, info) => drawnMain.push({ ts: frame.timestamp, info }),
  });

  await p.onInputFrame(mkFrame(1920, 1080, 0), 10.00);
  assert.strictEqual(drawCanvasCalls, 1);
  // Too soon (< 66.7ms): must skip BEFORE drawImage
  await p.onInputFrame(mkFrame(1920, 1080, 0), 10.02);
  assert.strictEqual(drawCanvasCalls, 1);
  // Backlogged queue (> 4): must skip BEFORE drawImage
  mockEncRef.encodeQueueSize = 5;
  await p.onInputFrame(mkFrame(1920, 1080, 0), 10.10);
  assert.strictEqual(drawCanvasCalls, 1);
  assert.strictEqual(p.getStats(10.10).backlogSkipped, 1);
  assert.strictEqual(openFrames, 0, 'all skipped input frames must close');
  mockEncRef.encodeQueueSize = 0;

  // 5. Delay alignment + DECODE_LEAD_SEC
  decodedOrder.length = 0;
  p.pumpDecoder(21.50); // target = 10 + 0 + 12 = 22.00; 21.50 + 0.08 < 22.00
  assert.strictEqual(decodedOrder.length, 0);
  p.pumpDecoder(21.95); // 21.95 + 0.08 = 22.03 >= 22.00 -> decode!
  assert.strictEqual(decodedOrder.length, 1);
  assert.strictEqual(p.pumpDraws(21.99), 0); // not yet due for draw
  assert.strictEqual(p.pumpDraws(22.01), 1); // due -> draw!
  assert.strictEqual(drawnMain.length, 1);
  assert.strictEqual(openFrames, 0);

  // 6. Keyframe-safe ring buffer overflow trim
  p.encCap = 5;
  p.encQueue.length = 0;
  p.decoderNeedsKeyFrame = true;
  p._onEncodedChunk({ timestamp: 1_000_000, type: 'key' }, {});
  p._onEncodedChunk({ timestamp: 1_066_000, type: 'delta' }, {});
  p._onEncodedChunk({ timestamp: 1_133_000, type: 'delta' }, {});
  p._onEncodedChunk({ timestamp: 1_200_000, type: 'key' }, {});
  p._onEncodedChunk({ timestamp: 1_266_000, type: 'delta' }, {});
  p._onEncodedChunk({ timestamp: 1_333_000, type: 'delta' }, {}); // len=6 > encCap=5 -> drops up to key@1.2s
  assert.strictEqual(p.encQueue[0].isKey, true);
  assert.strictEqual(p.encQueue[0].tsUs, 1_200_000);
  decodedOrder.length = 0;
  p.pumpDecoder(25.0);
  assert.strictEqual(decodedOrder[0].type, 'key', 'decoder must never receive orphaned delta');

  // 7. Anti-avalanche draw pump: 5 due frames -> draw only 1 newest, close all 4 skipped!
  while (p.pendingDraws.length) p.pendingDraws.shift().frame.close();
  drawnMain.length = 0;
  const beforeDrawDrop = p.getStats(30.0).drawDropped;
  for (let i = 0; i < 5; i++) {
    p._onDecodedFrame(mkFrame(1280, 720, (5 + i * 0.05) * 1e6)); // target 27.0 .. 27.2
  }
  assert.strictEqual(p.pumpDraws(27.25), 1);
  assert.strictEqual(drawnMain.length, 1);
  assert.strictEqual(drawnMain[0].ts, 5_200_000);
  assert.strictEqual(p.getStats(27.25).drawDropped - beforeDrawDrop, 4);
  assert.strictEqual(openFrames, 0);

  // 8. stop() closes remaining queued decoded frames
  p._onDecodedFrame(mkFrame(1280, 720, 9_000_000));
  p._onDecodedFrame(mkFrame(1280, 720, 9_066_000));
  assert.strictEqual(openFrames, 2);
  p.stop();
  assert.strictEqual(openFrames, 0);

  // 9. SubtitleDelayQueue
  const sq = new vd.SubtitleDelayQueue(10.0, 12.0, 200);
  sq.push('你好', 1.0, 11.0); // target = 23.0
  sq.push('世界', 2.0, 12.0); // target = 24.0
  assert.strictEqual(sq.drainDue(22.99).changed, false);
  const r1 = sq.drainDue(23.01);
  assert.strictEqual(r1.changed, true);
  assert.strictEqual(r1.text, '你好');
  const r2 = sq.drainDue(24.01);
  assert.strictEqual(r2.changed, true);
  assert.strictEqual(r2.text, '你好世界');

  // 10. BgAudioScheduler with bgActive: false still schedules 0x05 dub & reports dubSyncMs
  const started = [];
  const mockCtx = {
    currentTime: 10.0,
    createBuffer: (_ch, len, sr) => ({ duration: len / sr, getChannelData: () => new Float32Array(len) }),
    createBufferSource: () => {
      const s = {
        buffer: null,
        playbackRate: { value: 1.0 },
        connect() {},
        start(when, offset) { started.push({ when, offset }); },
        stop() {},
      };
      return s;
    },
  };
  const sched = new bg.BgAudioScheduler(mockCtx, {
    t0: 10.0, delaySec: 12.0, bgActive: false,
    origMixGain: { gain: { value: 1, cancelScheduledValues() {}, setValueAtTime() {}, linearRampToValueAtTime() {} } },
    bgDuckGain: { gain: { value: 1, cancelScheduledValues() {}, setTargetAtTime() {} } },
    bgGateGain: { gain: { value: 0, cancelScheduledValues() {}, setValueAtTime() {}, linearRampToValueAtTime() {} } },
    dubDestNode: {},
  });
  const bgAccepted = sched.scheduleBg({ tStart: 1.0, sampleRate: 48000, channels: 2, pcmI16: new Int16Array(48000) });
  assert.strictEqual(bgAccepted, false);
  const dubAccepted = sched.scheduleDub({ tStart: 2.0, writeId: 1, subIdx: 0, pcmI16: new Int16Array(12000) });
  assert.strictEqual(dubAccepted, true);
  assert.ok(Math.abs(started[0].when - 24.0) < 1e-6);
  assert.strictEqual(sched.getStats().dubSyncMs, 0);

  console.log(JSON.stringify({ ok: true }));
})().catch((e) => {
  console.error(e);
  process.exit(1);
});
"""
    p = subprocess.run([node, '-e', script, ext_dir], capture_output=True, text=True, timeout=30)
    assert p.returncode == 0, f'node video-delay test failed:\n{p.stdout}\n{p.stderr}'
    assert json.loads(p.stdout.strip())['ok'] is True


def test_extension_v130_player_files_and_version_sync():
    from runtime import device_config as dc
    from tools import build_mvp_package as bmp

    assert dc.APP_VERSION == '1.3.0'
    assert bmp.PKG_VERSION == '1.3.0'

    ext = os.path.join(ROOT, 'extension')
    manifest = json.loads(open(os.path.join(ext, 'manifest.json'), encoding='utf-8').read())
    assert manifest['version'] == '1.3.0'

    popup_html = open(os.path.join(ext, 'popup.html'), encoding='utf-8').read()
    assert 'v1.3.0' in popup_html
    assert 'id="videoDelay"' in popup_html

    cap_html = open(os.path.join(ext, 'capture-tab.html'), encoding='utf-8').read()
    assert 'v1.3.0' in cap_html

    player_html = open(os.path.join(ext, 'player.html'), encoding='utf-8').read()
    assert 'v1.3.0' in player_html
    for token in (
        'src="bg-scheduler.js"',
        'src="video-delay.js"',
        'src="player.js"',
        'id="cv"',
        'id="subsBar"',
        'id="bufOverlay"',
        'id="selSink"',
    ):
        assert token in player_html, f'missing {token} in player.html'

    player_js = open(os.path.join(ext, 'player.js'), encoding='utf-8').read()
    assert 'willReadFrequently' not in player_js
    assert 'tabCapture.getMediaStreamId' in player_js
    assert 'getDisplayMedia' in player_js
