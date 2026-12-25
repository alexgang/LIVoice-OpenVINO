/**
 * offscreen.js — Holds the single AudioContext, tab capture AudioWorklet,
 * original audio ducking gain, 24 kHz playback AudioWorklet, and WebSocket.
 */
const PROTO_PCM_IN = 0x01;
const PROTO_PCM_OUT = 0x02;
const PROTO_BG_IN = 0x03;
const PROTO_BG_OUT = 0x04;
const PROTO_DUB_OUT = 0x05;

let audioCtx = null;
let mediaStream = null;
let tabSource = null;
let duckGain = null;
let origDelay = null;
let origMix = null;
let bgDuck = null;
let bgGate = null;
let dubGain = null;
let bgSched = null;
let captureBgNode = null;
let origSplitter = null;
let origMono = null;
let origToL = null;
let origToR = null;
let origMixL = null;
let origMixR = null;
let dubToL = null;
let dubToR = null;
let channelMerger = null;
let captureNode = null;
let playNode = null;
let ws = null;
let wsReady = false;
let curChannelMode = 'orig_left';
let bgKeepActive = false;

function dbToGain(db) {
  const v = Number(db);
  if (!Number.isFinite(v)) return 1.0;
  if (v <= -55) return 0.0;
  return Math.pow(10, v / 20);
}

function applyChannelMode(mode) {
  const m = (mode === 'dub_left' || mode === 'mix') ? mode : 'orig_left';
  curChannelMode = m;
  if (!origToL || !origToR || !origMixL || !origMixR || !dubToL || !dubToR) return;
  if (m === 'orig_left') {
    origToL.gain.value = 1; origToR.gain.value = 0;
    origMixL.gain.value = 0; origMixR.gain.value = 0;
    dubToL.gain.value = 0; dubToR.gain.value = 1;
  } else if (m === 'dub_left') {
    origToL.gain.value = 0; origToR.gain.value = 1;
    origMixL.gain.value = 0; origMixR.gain.value = 0;
    dubToL.gain.value = 1; dubToR.gain.value = 0;
  } else {
    origToL.gain.value = 0; origToR.gain.value = 0;
    origMixL.gain.value = 1; origMixR.gain.value = 1;
    dubToL.gain.value = 1; dubToR.gain.value = 1;
  }
}

function sendStatus(payload) {
  chrome.runtime.sendMessage({ target: 'sw', ...payload }).catch(() => {});
}

async function startCapture(msg) {
  await stopCapture();
  const {
    streamId, bridgeUrl, direction, chunkMs, duckDb, dubVolume, channelMode, devices,
    bgKeep, bgDelaySec, bgDevice, bgCoreType, bgDuckDb,
  } = msg;
  bgKeepActive = Boolean(bgKeep);
  const delaySec = Math.max(6, Math.min(20, Number(bgDelaySec ?? 12)));

  mediaStream = await navigator.mediaDevices.getUserMedia({
    audio: {
      mandatory: {
        chromeMediaSource: 'tab',
        chromeMediaSourceId: streamId,
      },
    },
    video: false,
  });

  audioCtx = bgKeepActive ? new AudioContext({ sampleRate: 48000 }) : new AudioContext();
  await audioCtx.audioWorklet.addModule(chrome.runtime.getURL('capture-worklet.js'));
  if (bgKeepActive) {
    await audioCtx.audioWorklet.addModule(chrome.runtime.getURL('capture-bg-worklet.js'));
  } else {
    await audioCtx.audioWorklet.addModule(chrome.runtime.getURL('playback-worklet.js'));
  }

  tabSource = audioCtx.createMediaStreamSource(mediaStream);
  duckGain = audioCtx.createGain();
  duckGain.gain.value = dbToGain(duckDb ?? -15);

  captureNode = new AudioWorkletNode(audioCtx, 'liv-capture-processor', {
    processorOptions: { targetRate: 16000, inputRate: audioCtx.sampleRate, frameMs: 40 },
  });
  const silentSink = audioCtx.createGain();
  silentSink.gain.value = 0;

  if (bgKeepActive) {
    origDelay = audioCtx.createDelay(Math.max(2, delaySec + 2));
    origDelay.delayTime.value = delaySec;
    origMix = audioCtx.createGain();
    origMix.gain.value = 1;
    tabSource.connect(origDelay);
    origDelay.connect(duckGain);
    duckGain.connect(origMix);
    origMix.connect(audioCtx.destination);

    bgDuck = audioCtx.createGain();
    bgDuck.gain.value = 1;
    bgGate = audioCtx.createGain();
    bgGate.gain.value = 0;
    bgDuck.connect(bgGate);
    bgGate.connect(audioCtx.destination);

    dubGain = audioCtx.createGain();
    dubGain.gain.value = Number(dubVolume ?? 1.0);
    dubGain.connect(audioCtx.destination);

    captureBgNode = new AudioWorkletNode(audioCtx, 'liv-capture-bg-processor', {
      processorOptions: { frameMs: 100, enabled: true },
    });
    // Connect both capture worklets in the same synchronous turn so t0 matches
    tabSource.connect(captureNode);
    tabSource.connect(captureBgNode);
    captureNode.connect(silentSink);
    captureBgNode.connect(silentSink);
    silentSink.connect(audioCtx.destination);

    bgSched = new self.LivBgAudio.BgAudioScheduler(audioCtx, {
      t0: audioCtx.currentTime,
      delaySec,
      bgDuckDb: Number(bgDuckDb ?? -4),
      origMixGain: origMix,
      bgDuckGain: bgDuck,
      bgGateGain: bgGate,
      dubDestNode: dubGain,
    });
  } else {
    tabSource.connect(duckGain);
    channelMerger = audioCtx.createChannelMerger(2);
    origSplitter = audioCtx.createChannelSplitter(2);
    origMono = audioCtx.createGain();
    origMono.gain.value = 0.5;
    origToL = audioCtx.createGain();
    origToR = audioCtx.createGain();
    origMixL = audioCtx.createGain();
    origMixR = audioCtx.createGain();
    dubToL = audioCtx.createGain();
    dubToR = audioCtx.createGain();

    duckGain.connect(origSplitter);
    origSplitter.connect(origMono, 0);
    origSplitter.connect(origMono, 1);
    origMono.connect(origToL);
    origMono.connect(origToR);
    origToL.connect(channelMerger, 0, 0);
    origToR.connect(channelMerger, 0, 1);
    origSplitter.connect(origMixL, 0);
    origSplitter.connect(origMixR, 1);
    origMixL.connect(channelMerger, 0, 0);
    origMixR.connect(channelMerger, 0, 1);

    tabSource.connect(captureNode);
    captureNode.connect(silentSink);
    silentSink.connect(audioCtx.destination);

    playNode = new AudioWorkletNode(audioCtx, 'liv-playback-processor', {
      processorOptions: {
        srcRate: 24000,
        realtime: true,
        catchup: true,
        prebufferMs: 450,
        recoverMs: 250,
        maxBufferMs: 8000,
      },
    });
    playNode.port.onmessage = (ev) => {
      if (ev.data && ev.data.event === 'stats') {
        sendStatus({ event: 'play_stats', ...ev.data });
      }
    };
    playNode.port.postMessage({ cmd: 'volume', volume: Number(dubVolume ?? 1.0) });
    playNode.connect(dubToL);
    playNode.connect(dubToR);
    dubToL.connect(channelMerger, 0, 0);
    dubToR.connect(channelMerger, 0, 1);
    channelMerger.connect(audioCtx.destination);
    applyChannelMode(channelMode || curChannelMode);
  }

  const wsUrl = bridgeUrl.replace(/^http/i, 'ws').replace(/\/+$/, '') + '/ws';
  ws = new WebSocket(wsUrl);
  ws.binaryType = 'arraybuffer';

  ws.onopen = () => {
    const startPayload = {
      event: 'start',
      direction: direction || 'en2zh',
      chunk_ms: Number(chunkMs || 2560),
      ...(devices ? { devices } : {}),
    };
    if (bgKeepActive) {
      startPayload.bg_keep = true;
      startPayload.bg_delay_sec = delaySec;
      startPayload.bg_duck_db = Number(bgDuckDb ?? -4);
      if (bgDevice) startPayload.bg_device = bgDevice;
      if (bgCoreType) startPayload.bg_core_type = bgCoreType;
    }
    ws.send(JSON.stringify(startPayload));
    sendStatus({ event: 'ws_open' });
  };

  ws.onmessage = (ev) => {
    if (typeof ev.data === 'string') {
      try {
        const data = JSON.parse(ev.data);
        if (data.event === 'ready') {
          wsReady = true;
          if (bgSched && audioCtx) {
            bgSched.setOrigin(audioCtx.currentTime);
          }
        }
        if (data.event === 'bg_status') {
          if (data.state === 'unavailable' && bgSched) {
            bgSched.stopAllBg(data.reason || 'unavailable');
          }
        }
        sendStatus(data);
      } catch (_e) {
        // ignore malformed message
      }
    } else if (ev.data instanceof ArrayBuffer && ev.data.byteLength > 1) {
      const view = new Uint8Array(ev.data);
      const op = view[0];
      if (op === PROTO_PCM_OUT && playNode) {
        const pcmBuf = ev.data.slice(1);
        playNode.port.postMessage({ pcm: pcmBuf }, [pcmBuf]);
      } else if (op === PROTO_BG_OUT && bgSched) {
        try {
          bgSched.scheduleBg(self.LivBgAudio.unpackBgOutPacket(ev.data));
        } catch (_e) {}
      } else if (op === PROTO_DUB_OUT && bgSched) {
        try {
          bgSched.scheduleDub(self.LivBgAudio.unpackDubOutPacket(ev.data));
        } catch (_e) {}
      }
    }
  };

  ws.onerror = () => {
    sendStatus({ event: 'error', message: 'WebSocket 连接失败，请确认桥接服务已启动。' });
  };

  ws.onclose = () => {
    wsReady = false;
    sendStatus({ event: 'ws_closed' });
  };

  captureNode.port.onmessage = (ev) => {
    if (!wsReady || !ws || ws.readyState !== WebSocket.OPEN || !ev.data || !ev.data.pcm) return;
    const pcmBytes = new Uint8Array(ev.data.pcm);
    const pkt = new Uint8Array(1 + pcmBytes.length);
    pkt[0] = PROTO_PCM_IN;
    pkt.set(pcmBytes, 1);
    ws.send(pkt.buffer);
  };

  if (captureBgNode) {
    captureBgNode.port.onmessage = (ev) => {
      if (!wsReady || !bgKeepActive || !ws || ws.readyState !== WebSocket.OPEN || !ev.data || !ev.data.pcm) return;
      const pkt = self.LivBgAudio.packBgInPacket(
        ev.data.sampleIndexBg,
        ev.data.rate,
        ev.data.ch,
        ev.data.pcm
      );
      ws.send(pkt);
    };
  }
}

async function stopCapture() {
  wsReady = false;
  bgKeepActive = false;
  if (bgSched) {
    try { bgSched.stopAll(); } catch (_e) {}
    bgSched = null;
  }
  if (captureBgNode) {
    try { captureBgNode.port.postMessage({ cmd: 'stop' }); } catch (_e) {}
    try { captureBgNode.disconnect(); } catch (_e) {}
    captureBgNode = null;
  }
  if (captureNode) {
    try { captureNode.port.postMessage({ cmd: 'stop' }); } catch (_e) {}
    try { captureNode.disconnect(); } catch (_e) {}
    captureNode = null;
  }
  if (ws) {
    try {
      if (ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({ event: 'stop' }));
      }
      ws.close();
    } catch (_e) {}
    ws = null;
  }
  if (playNode) {
    try { playNode.port.postMessage({ cmd: 'clear' }); playNode.disconnect(); } catch (_e) {}
    playNode = null;
  }
  for (const n of [dubGain, bgGate, bgDuck, origMix, origDelay, dubToL, dubToR, origToL, origToR, origMixL, origMixR, origMono, origSplitter, channelMerger]) {
    if (n) {
      try { n.disconnect(); } catch (_e) {}
    }
  }
  dubGain = null; bgGate = null; bgDuck = null; origMix = null; origDelay = null;
  dubToL = null; dubToR = null;
  origToL = null; origToR = null;
  origMixL = null; origMixR = null;
  origMono = null; origSplitter = null;
  channelMerger = null;
  if (duckGain) {
    try { duckGain.disconnect(); } catch (_e) {}
    duckGain = null;
  }
  if (tabSource) {
    try { tabSource.disconnect(); } catch (_e) {}
    tabSource = null;
  }
  if (mediaStream) {
    mediaStream.getTracks().forEach((t) => t.stop());
    mediaStream = null;
  }
  if (audioCtx) {
    try { await audioCtx.close(); } catch (_e) {}
    audioCtx = null;
  }
}

chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  if (!msg || msg.target !== 'offscreen') return false;
  if (msg.action === 'start') {
    startCapture(msg)
      .then(() => sendResponse({ ok: true }))
      .catch((err) => sendResponse({ ok: false, error: String(err) }));
    return true;
  }
  if (msg.action === 'stop') {
    stopCapture().then(() => sendResponse({ ok: true }));
    return true;
  }
  if (msg.action === 'set_duck') {
    if (duckGain) duckGain.gain.value = dbToGain(msg.duckDb);
    sendResponse({ ok: true });
    return false;
  }
  if (msg.action === 'set_volume') {
    const vol = Number(msg.dubVolume ?? 1.0);
    if (playNode) playNode.port.postMessage({ cmd: 'volume', volume: vol });
    if (dubGain) dubGain.gain.value = vol;
    sendResponse({ ok: true });
    return false;
  }
  if (msg.action === 'set_bg_keep') {
    const on = Boolean(msg.bgKeep);
    bgKeepActive = on;
    if (captureBgNode) {
      try { captureBgNode.port.postMessage({ cmd: 'enable', enabled: on }); } catch (_e) {}
    }
    if (!on && bgSched) bgSched.stopAllBg('off');
    if (on && bgSched) bgSched.bgActive = true;
    if (ws && ws.readyState === WebSocket.OPEN) {
      try { ws.send(JSON.stringify({ event: 'bg_keep', on })); } catch (_e) {}
    }
    sendResponse({ ok: true });
    return false;
  }
  if (msg.action === 'set_channel_mode') {
    applyChannelMode(msg.channelMode);
    sendResponse({ ok: true });
    return false;
  }
  return false;
});
