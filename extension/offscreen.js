/**
 * offscreen.js — Holds the single AudioContext, tab capture AudioWorklet,
 * original audio ducking gain, 24 kHz playback AudioWorklet, and WebSocket.
 */
const PROTO_PCM_IN = 0x01;
const PROTO_PCM_OUT = 0x02;

let audioCtx = null;
let mediaStream = null;
let tabSource = null;
let duckGain = null;
let captureNode = null;
let playNode = null;
let ws = null;

function dbToGain(db) {
  const v = Number(db);
  if (!Number.isFinite(v)) return 1.0;
  if (v <= -55) return 0.0;
  return Math.pow(10, v / 20);
}

function sendStatus(payload) {
  chrome.runtime.sendMessage({ target: 'sw', ...payload }).catch(() => {});
}

async function startCapture(msg) {
  await stopCapture();
  const { streamId, bridgeUrl, direction, chunkMs, duckDb, dubVolume, devices } = msg;

  mediaStream = await navigator.mediaDevices.getUserMedia({
    audio: {
      mandatory: {
        chromeMediaSource: 'tab',
        chromeMediaSourceId: streamId,
      },
    },
    video: false,
  });

  audioCtx = new AudioContext();
  await audioCtx.audioWorklet.addModule(chrome.runtime.getURL('capture-worklet.js'));
  await audioCtx.audioWorklet.addModule(chrome.runtime.getURL('playback-worklet.js'));

  tabSource = audioCtx.createMediaStreamSource(mediaStream);
  duckGain = audioCtx.createGain();
  duckGain.gain.value = dbToGain(duckDb ?? -15);
  tabSource.connect(duckGain);
  duckGain.connect(audioCtx.destination);

  captureNode = new AudioWorkletNode(audioCtx, 'liv-capture-processor', {
    processorOptions: { targetRate: 16000, inputRate: audioCtx.sampleRate, frameMs: 40 },
  });
  const silentSink = audioCtx.createGain();
  silentSink.gain.value = 0;
  tabSource.connect(captureNode);
  captureNode.connect(silentSink);
  silentSink.connect(audioCtx.destination);

  playNode = new AudioWorkletNode(audioCtx, 'liv-playback-processor', {
    processorOptions: { srcRate: 24000 },
  });
  playNode.port.postMessage({ cmd: 'volume', volume: Number(dubVolume ?? 1.0) });
  playNode.connect(audioCtx.destination);

  const wsUrl = bridgeUrl.replace(/^http/i, 'ws').replace(/\/+$/, '') + '/ws';
  ws = new WebSocket(wsUrl);
  ws.binaryType = 'arraybuffer';

  ws.onopen = () => {
    ws.send(JSON.stringify({
      event: 'start',
      direction: direction || 'en2zh',
      chunk_ms: Number(chunkMs || 2560),
      ...(devices ? { devices } : {}),
    }));
    sendStatus({ event: 'ws_open' });
  };

  ws.onmessage = (ev) => {
    if (typeof ev.data === 'string') {
      try {
        const data = JSON.parse(ev.data);
        sendStatus(data);
      } catch (_e) {
        // ignore malformed message
      }
    } else if (ev.data instanceof ArrayBuffer && ev.data.byteLength > 1) {
      const view = new Uint8Array(ev.data);
      if (view[0] === PROTO_PCM_OUT && playNode) {
        const pcmBuf = ev.data.slice(1);
        playNode.port.postMessage({ pcm: pcmBuf }, [pcmBuf]);
      }
    }
  };

  ws.onerror = () => {
    sendStatus({ event: 'error', message: 'WebSocket 连接失败，请确认桥接服务已启动。' });
  };

  ws.onclose = () => {
    sendStatus({ event: 'ws_closed' });
  };

  captureNode.port.onmessage = (ev) => {
    if (!ws || ws.readyState !== WebSocket.OPEN || !ev.data || !ev.data.pcm) return;
    const pcmBytes = new Uint8Array(ev.data.pcm);
    const pkt = new Uint8Array(1 + pcmBytes.length);
    pkt[0] = PROTO_PCM_IN;
    pkt.set(pcmBytes, 1);
    ws.send(pkt.buffer);
  };
}

async function stopCapture() {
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
    if (playNode) playNode.port.postMessage({ cmd: 'volume', volume: Number(msg.dubVolume ?? 1.0) });
    sendResponse({ ok: true });
    return false;
  }
  return false;
});
