/**
 * capture-tab.js — Dedicated MV3 window for Mic, System Audio (getDisplayMedia),
 * and Local Audio File streaming to local or remote LAN LIVoice-Simul bridge.
 */
const PROTO_PCM_IN = 0x01;
const PROTO_PCM_OUT = 0x02;
const PROTO_BG_IN = 0x03;
const PROTO_BG_OUT = 0x04;
const PROTO_DUB_OUT = 0x05;
const TARGET_SR = 16000;

const el = (id) => document.getElementById(id);
const params = new URLSearchParams(location.search);
const bridgeUrl = (params.get('bridgeUrl') || 'http://127.0.0.1:8765').replace(/\/+$/, '');
const chunkMs = Number(params.get('chunkMs') || 2560);
const initMode = params.get('mode') || 'mic';
const initDir = params.get('direction') || 'en2zh';
const initVol = Number(params.get('dubVolume') ?? 1.0);
const initCh = params.get('channelMode') || 'orig_left';
const initBgKeep = params.get('bgKeep') === '1';
const initBgDelay = Number(params.get('bgDelaySec') || 12);
const initBgDevice = params.get('bgDevice') || 'CPU';
const initBgCoreType = params.get('bgCoreType') || 'ANY_CORE';

let ws = null;
let wsReady = false;
let audioCtx = null;
let mediaStream = null;
let srcNode = null;
let capNode = null;
let capBgNode = null;
let playNode = null;
let bgSched = null;
let bgDuck = null;
let bgGate = null;
let origMix = null;
let dubGain = null;
let bgKeepActive = false;
let dubToL = null;
let dubToR = null;
let dubMerger = null;
let running = false;
let fileAbort = false;
let caption = '';
let lastMetrics = null;
let lastPlayStats = null;

function renderMetrics() {
  const m = lastMetrics || {};
  let txt = `Enc ${Math.round(m.encoder_ms || 0)}ms | Thinker ${Math.round(m.thinker_ms || 0)}ms | ` +
    `Speech ${Math.round(m.write_ms || 0)}ms | HiFT ${Math.round(m.hift_ms || 0)}ms`;
  if (lastPlayStats) {
    txt += ` | Buf ${(Number(lastPlayStats.bufMs || 0) / 1000).toFixed(1)}s (${Number(lastPlayStats.rate || 1).toFixed(2)}x)`;
  }
  const dropIn = Number(m.dropped_in_s || 0);
  const dropOutMs = lastPlayStats ? Number(lastPlayStats.droppedMs || 0) : 0;
  if (dropIn > 0 || dropOutMs > 0) {
    const dropParts = [];
    if (dropIn > 0) dropParts.push(`in ${dropIn.toFixed(1)}s`);
    if (dropOutMs > 0) dropParts.push(`out ${(dropOutMs / 1000).toFixed(1)}s`);
    txt += ` | Drop ${dropParts.join('/')}`;
  }
  el('metrics').textContent = txt;
}

const HINTS = {
  mic: '点击「开始推流同传」后会请求麦克风权限。为避免回声，建议佩戴耳机或勾选「静音配音」。',
  system: '点击「开始推流同传」后请选择屏幕或标签页，并务必勾选「共享系统音频 / 共享标签页音频」。选「右耳配音 (左原音)」或「左耳配音 (右原音)」可隔离采集与播报声道防止数字自回环；若选「双耳配音」请同时勾选「静音配音（防回声）」。',
  file: '选择本地 WAV/MP3/FLAC/OGG 文件后点击「开始推流同传」，可在浏览器内直接推送到远端或本机桥接。',
};

function notifySw(payload) {
  chrome.runtime.sendMessage({ target: 'sw', ...payload }).catch(() => {});
}

function updateModeUi() {
  const m = el('modeSel').value;
  el('fileBox').style.display = m === 'file' ? 'block' : 'none';
  el('modeHint').textContent = HINTS[m] || '';
  if (el('bgKeepChk')) {
    const canBg = m === 'system' || m === 'file';
    el('bgKeepChk').disabled = !canBg;
    if (!canBg) el('bgKeepChk').checked = false;
    if (el('bgDelayWrap')) {
      el('bgDelayWrap').style.display = (canBg && el('bgKeepChk').checked) ? 'inline' : 'none';
    }
  }
}

function renderBgStatus(st) {
  const lbl = el('bgStatusLbl');
  if (!lbl) return;
  if (!st || st.state === 'off') {
    lbl.textContent = '';
    return;
  }
  const rtf = st.rtf != null ? ` rtf=${Number(st.rtf).toFixed(2)}` : '';
  const dev = st.device ? ` ${st.device}` : '';
  lbl.textContent = st.state === 'ok'
    ? `BGM: 分离中(${dev}${rtf})`
    : (st.state === 'starting' ? 'BGM: 启动中…' : `BGM: ${st.state}${st.reason ? ' ' + st.reason : ''}`);
}

function appendCaption(delta) {
  if (!delta) return;
  caption += delta;
  if (caption.length > 2000) caption = caption.slice(-2000);
  el('captionBox').textContent = caption;
  el('captionBox').scrollTop = el('captionBox').scrollHeight;
  notifySw({ event: 'text', text: delta });
}

function setError(msg) {
  el('err').textContent = msg || '';
  if (msg) notifySw({ event: 'error', message: msg });
}

function captureChannelFor(mode, chMode) {
  if (mode !== 'system') return 'mix';
  if (chMode === 'orig_left') return 'left';
  if (chMode === 'dub_left') return 'right';
  return 'mix';
}

function applyDubChannel(mode) {
  if (!dubToL || !dubToR) return;
  if (mode === 'orig_left') {
    dubToL.gain.value = 0; dubToR.gain.value = 1;
  } else if (mode === 'dub_left') {
    dubToL.gain.value = 1; dubToR.gain.value = 0;
  } else {
    dubToL.gain.value = 1; dubToR.gain.value = 1;
  }
}

async function setupPlayback(ctx, mode, realtime = true) {
  await ctx.audioWorklet.addModule(chrome.runtime.getURL('playback-worklet.js'));
  let procOpts;
  if (mode === 'mic') {
    procOpts = { srcRate: 24000, realtime: true, catchup: true, prebufferMs: 250, recoverMs: 180, maxBufferMs: 8000 };
  } else if (realtime) {
    procOpts = { srcRate: 24000, realtime: true, catchup: true, prebufferMs: 450, recoverMs: 250, maxBufferMs: 8000 };
  } else {
    procOpts = { srcRate: 24000, realtime: false, catchup: false, prebufferMs: 450, recoverMs: 250, maxBufferMs: 30000 };
  }
  const node = new AudioWorkletNode(ctx, 'liv-playback-processor', {
    processorOptions: procOpts,
  });
  node.port.onmessage = (ev) => {
    if (ev.data && ev.data.event === 'stats') {
      lastPlayStats = ev.data;
      renderMetrics();
      notifySw({ event: 'play_stats', ...ev.data });
    }
  };
  const vol = el('muteChk').checked ? 0 : Number(el('volRange').value);
  node.port.postMessage({ cmd: 'volume', volume: vol });
  dubToL = ctx.createGain();
  dubToR = ctx.createGain();
  dubMerger = ctx.createChannelMerger(2);
  node.connect(dubToL);
  node.connect(dubToR);
  dubToL.connect(dubMerger, 0, 0);
  dubToR.connect(dubMerger, 0, 1);
  dubMerger.connect(ctx.destination);
  applyDubChannel(el('chSel') ? el('chSel').value : initCh);
  return node;
}

function openWebSocket(direction, realtime = true, bgOpts = null) {
  const wsUrl = bridgeUrl.replace(/^http/i, 'ws') + '/ws';
  const sock = new WebSocket(wsUrl);
  sock.binaryType = 'arraybuffer';
  return new Promise((resolve, reject) => {
    let settled = false;
    sock.onopen = () => {
      const payload = {
        event: 'start',
        direction,
        chunk_ms: chunkMs,
        realtime: Boolean(realtime),
      };
      if (bgOpts && bgOpts.bgKeep) {
        payload.bg_keep = true;
        payload.bg_delay_sec = Number(bgOpts.bgDelaySec || 12);
        payload.bg_device = bgOpts.bgDevice || initBgDevice;
        payload.bg_core_type = bgOpts.bgCoreType || initBgCoreType;
        payload.bg_duck_db = -4;
      }
      sock.send(JSON.stringify(payload));
      settled = true;
      resolve(sock);
    };
    sock.onerror = () => {
      const msg = 'WebSocket 连接失败，请确认远端/本机桥接已启动且允许局域网访问(--lan)。';
      setError(msg);
      if (!settled) {
        settled = true;
        reject(new Error(msg));
      }
    };
    sock.onmessage = (ev) => {
      if (typeof ev.data === 'string') {
        try {
          const data = JSON.parse(ev.data);
          if (data.event === 'text') {
            appendCaption(data.text);
          } else if (data.event === 'ready') {
            wsReady = true;
            if (bgSched && audioCtx) bgSched.setOrigin(audioCtx.currentTime);
            if (data.bg_status) renderBgStatus(data.bg_status);
            el('status').textContent = data.mock ? '同传中 (Mock)' : '同传中 (OV)';
            notifySw({ event: 'ready', ...data });
          } else if (data.event === 'bg_status') {
            renderBgStatus(data);
            if (data.state === 'unavailable' && bgSched) bgSched.stopAllBg(data.reason || 'unavailable');
            notifySw({ event: 'bg_status', ...data });
          } else if (data.event === 'metrics') {
            lastMetrics = data;
            if (data.bg) renderBgStatus(data.bg);
            renderMetrics();
            notifySw({ ...data, event: 'metrics' });
          } else if (data.event === 'error') {
            setError(data.message || '服务端返回错误');
          }
        } catch (_e) {}
      } else if (ev.data instanceof ArrayBuffer && ev.data.byteLength > 1) {
        const view = new Uint8Array(ev.data);
        const op = view[0];
        if (op === PROTO_PCM_OUT && playNode) {
          const pcmBuf = ev.data.slice(1);
          playNode.port.postMessage({ pcm: pcmBuf }, [pcmBuf]);
        } else if (op === PROTO_BG_OUT && bgSched) {
          try { bgSched.scheduleBg(self.LivBgAudio.unpackBgOutPacket(ev.data)); } catch (_e) {}
        } else if (op === PROTO_DUB_OUT && bgSched) {
          try { bgSched.scheduleDub(self.LivBgAudio.unpackDubOutPacket(ev.data)); } catch (_e) {}
        }
      }
    };
    sock.onclose = () => {
      wsReady = false;
      if (running) {
        stopAll(false);
        el('status').textContent = '连接已断开';
      }
    };
  });
}

function sendPcm16Bytes(pcmBytes) {
  if (!ws || ws.readyState !== WebSocket.OPEN) return;
  const pkt = new Uint8Array(1 + pcmBytes.length);
  pkt[0] = PROTO_PCM_IN;
  pkt.set(pcmBytes, 1);
  ws.send(pkt.buffer);
}

function resampleLinear(src, srcRate, dstRate) {
  if (srcRate === dstRate) return src;
  const ratio = srcRate / dstRate;
  const outLen = Math.max(1, Math.floor(src.length / ratio));
  const out = new Float32Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const pos = i * ratio;
    const i0 = Math.floor(pos);
    const i1 = Math.min(src.length - 1, i0 + 1);
    const frac = pos - i0;
    out[i] = src[i0] + (src[i1] - src[i0]) * frac;
  }
  return out;
}

async function streamFile(file) {
  el('status').textContent = '正在解码音频文件…';
  const buf = await file.arrayBuffer();
  const decoded = await audioCtx.decodeAudioData(buf);
  const nCh = decoded.numberOfChannels;
  const len = decoded.length;
  const mono = new Float32Array(len);
  for (let c = 0; c < nCh; c++) {
    const ch = decoded.getChannelData(c);
    for (let i = 0; i < len; i++) mono[i] += ch[i] / nCh;
  }
  const pcm16k = resampleLinear(mono, decoded.sampleRate, TARGET_SR);
  const bgL = bgKeepActive ? resampleLinear(decoded.getChannelData(0), decoded.sampleRate, 48000) : null;
  const bgR = bgKeepActive ? resampleLinear(decoded.getChannelData(nCh > 1 ? 1 : 0), decoded.sampleRate, 48000) : null;
  const realtime = el('realtimeChk').checked;
  const step = Math.round(TARGET_SR * 0.1); // 100 ms frames
  const step48 = 4800;
  const waitDeadline = performance.now() + 15000;
  while (!wsReady && running && !fileAbort && performance.now() < waitDeadline) {
    await new Promise((r) => setTimeout(r, 50));
  }
  if (bgSched && audioCtx) bgSched.setOrigin(audioCtx.currentTime);
  el('progressWrap').style.display = 'block';
  el('progressBar').style.width = '0%';
  el('status').textContent = '正在推流音频文件…';

  const t0 = performance.now();
  let pos = 0;
  let pos48 = 0;
  fileAbort = false;
  while (pos < pcm16k.length && !fileAbort && running) {
    const end = Math.min(pcm16k.length, pos + step);
    const i16 = new Int16Array(end - pos);
    for (let i = pos; i < end; i++) {
      const s = Math.max(-1, Math.min(1, pcm16k[i]));
      i16[i - pos] = Math.round(s * 32767);
    }
    sendPcm16Bytes(new Uint8Array(i16.buffer));
    if (bgKeepActive && bgL && bgR && pos48 < bgL.length && ws && ws.readyState === WebSocket.OPEN) {
      const end48 = Math.min(bgL.length, pos48 + step48);
      const bi16 = new Int16Array((end48 - pos48) * 2);
      for (let i = pos48; i < end48; i++) {
        const off = (i - pos48) * 2;
        bi16[off] = Math.round(Math.max(-1, Math.min(1, bgL[i])) * 32767);
        bi16[off + 1] = Math.round(Math.max(-1, Math.min(1, bgR[i])) * 32767);
      }
      ws.send(self.LivBgAudio.packBgInPacket(pos48, 48000, 2, bi16.buffer));
      pos48 = end48;
    }
    pos = end;
    el('progressBar').style.width = `${Math.round((pos / pcm16k.length) * 100)}%`;
    if (realtime) {
      const targetMs = (pos / TARGET_SR) * 1000;
      const wait = targetMs - (performance.now() - t0);
      if (wait > 0) await new Promise((r) => setTimeout(r, wait));
    } else {
      await new Promise((r) => setTimeout(r, 15));
    }
  }
  if (!fileAbort && running && ws && ws.readyState === WebSocket.OPEN) {
    if (playNode) playNode.port.postMessage({ cmd: 'flush' });
    ws.send(JSON.stringify({ event: 'stop' }));
    el('status').textContent = '文件推流完成，等待尾音播完…';
  }
}

async function startAll() {
  setError('');
  caption = '';
  el('captionBox').textContent = '已连接，等待同传译文…';
  const mode = el('modeSel').value;
  const dir = el('dirSel').value;

  if (mode === 'file') {
    const f = el('fileInput').files && el('fileInput').files[0];
    if (!f) {
      setError('请先选择一个本地音频文件。');
      return;
    }
  }

  el('startBtn').disabled = true;
  el('status').textContent = '正在启动…';
  try {
    bgKeepActive = Boolean((mode === 'system' || mode === 'file') && el('bgKeepChk') && el('bgKeepChk').checked);
    const delaySec = el('bgDelaySel') ? Number(el('bgDelaySel').value || 12) : 12;
    audioCtx = bgKeepActive ? new AudioContext({ sampleRate: 48000 }) : new AudioContext();
    await audioCtx.resume();
    wsReady = false;
    lastMetrics = null;
    lastPlayStats = null;
    const realtime = (mode !== 'file') || (el('realtimeChk') ? el('realtimeChk').checked : true);
    if (bgKeepActive) {
      origMix = audioCtx.createGain();
      origMix.gain.value = 0; // avoid echoing system loopback back into speakers
      bgDuck = audioCtx.createGain();
      bgDuck.gain.value = 1;
      bgGate = audioCtx.createGain();
      bgGate.gain.value = 0;
      bgDuck.connect(bgGate);
      bgGate.connect(audioCtx.destination);
      dubGain = audioCtx.createGain();
      dubGain.gain.value = el('muteChk').checked ? 0 : Number(el('volRange').value);
      dubGain.connect(audioCtx.destination);
      bgSched = new self.LivBgAudio.BgAudioScheduler(audioCtx, {
        t0: audioCtx.currentTime,
        delaySec,
        bgDuckDb: -4,
        origMixGain: origMix,
        bgDuckGain: bgDuck,
        bgGateGain: bgGate,
        dubDestNode: dubGain,
      });
    } else {
      playNode = await setupPlayback(audioCtx, mode, realtime);
    }
    ws = await openWebSocket(dir, realtime, {
      bgKeep: bgKeepActive,
      bgDelaySec: delaySec,
      bgDevice: initBgDevice,
      bgCoreType: initBgCoreType,
    });
    running = true;
    el('stopBtn').disabled = false;
    notifySw({ event: 'source_running', mode });

    if (mode === 'file') {
      await streamFile(el('fileInput').files[0]);
      return;
    }

    if (mode === 'mic') {
      mediaStream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
        video: false,
      });
    } else {
      mediaStream = await navigator.mediaDevices.getDisplayMedia({
        video: true,
        audio: true,
      });
      if (!mediaStream.getAudioTracks().length) {
        throw new Error('未捕获到系统音频，请在共享弹窗中勾选「共享音频」。');
      }
      // Stop unnecessary video track cleanly after capture permission is granted
      mediaStream.getVideoTracks().forEach((t) => t.stop());
    }

    await audioCtx.audioWorklet.addModule(chrome.runtime.getURL('capture-worklet.js'));
    if (bgKeepActive) {
      await audioCtx.audioWorklet.addModule(chrome.runtime.getURL('capture-bg-worklet.js'));
    }
    srcNode = audioCtx.createMediaStreamSource(mediaStream);
    const curCh = el('chSel') ? el('chSel').value : initCh;
    capNode = new AudioWorkletNode(audioCtx, 'liv-capture-processor', {
      processorOptions: {
        targetRate: TARGET_SR,
        inputRate: audioCtx.sampleRate,
        frameMs: 40,
        captureChannel: bgKeepActive ? 'mix' : captureChannelFor(mode, curCh),
      },
    });
    const silent = audioCtx.createGain();
    silent.gain.value = 0;
    if (bgKeepActive) {
      capBgNode = new AudioWorkletNode(audioCtx, 'liv-capture-bg-processor', {
        processorOptions: { frameMs: 100, enabled: true },
      });
      srcNode.connect(capNode);
      srcNode.connect(capBgNode);
      capNode.connect(silent);
      capBgNode.connect(silent);
      silent.connect(audioCtx.destination);
      if (bgSched) bgSched.setOrigin(audioCtx.currentTime);
      capBgNode.port.onmessage = (ev) => {
        if (!wsReady || !bgKeepActive || !ws || ws.readyState !== WebSocket.OPEN || !ev.data || !ev.data.pcm) return;
        ws.send(self.LivBgAudio.packBgInPacket(
          ev.data.sampleIndexBg,
          ev.data.rate,
          ev.data.ch,
          ev.data.pcm
        ));
      };
    } else {
      srcNode.connect(capNode);
      capNode.connect(silent);
      silent.connect(audioCtx.destination);
    }
    capNode.port.onmessage = (ev) => {
      if (wsReady && ev.data && ev.data.pcm) sendPcm16Bytes(new Uint8Array(ev.data.pcm));
    };
  } catch (err) {
    setError(String(err.message || err));
    await stopAll(false);
  }
}

async function stopAll(sendStop = true) {
  fileAbort = true;
  running = false;
  wsReady = false;
  bgKeepActive = false;
  el('startBtn').disabled = false;
  el('stopBtn').disabled = true;
  if (bgSched) {
    try { bgSched.stopAll(); } catch (_e) {}
    bgSched = null;
  }
  if (capBgNode) {
    try { capBgNode.port.postMessage({ cmd: 'stop' }); capBgNode.disconnect(); } catch (_e) {}
    capBgNode = null;
  }
  if (capNode) {
    try { capNode.port.postMessage({ cmd: 'stop' }); capNode.disconnect(); } catch (_e) {}
    capNode = null;
  }
  if (srcNode) {
    try { srcNode.disconnect(); } catch (_e) {}
    srcNode = null;
  }
  if (mediaStream) {
    mediaStream.getTracks().forEach((t) => t.stop());
    mediaStream = null;
  }
  if (ws) {
    try {
      if (sendStop && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ event: 'stop' }));
      ws.close();
    } catch (_e) {}
    ws = null;
  }
  if (playNode) {
    try { playNode.port.postMessage({ cmd: 'clear' }); playNode.disconnect(); } catch (_e) {}
    playNode = null;
  }
  for (const n of [dubGain, bgGate, bgDuck, origMix, dubToL, dubToR, dubMerger]) {
    if (n) {
      try { n.disconnect(); } catch (_e) {}
    }
  }
  dubGain = null; bgGate = null; bgDuck = null; origMix = null;
  dubToL = null; dubToR = null; dubMerger = null;
  if (audioCtx) {
    try { await audioCtx.close(); } catch (_e) {}
    audioCtx = null;
  }
  renderBgStatus(null);
  el('status').textContent = '已停止';
  notifySw({ event: 'source_stopped' });
}

el('modeSel').value = ['system', 'mic', 'file'].includes(initMode) ? initMode : 'mic';
el('dirSel').value = initDir;
el('volRange').value = String(initVol);
el('volLbl').textContent = `${Math.round(initVol * 100)}%`;
if (el('bgKeepChk')) {
  el('bgKeepChk').checked = initBgKeep && (el('modeSel').value === 'system' || el('modeSel').value === 'file');
  el('bgKeepChk').addEventListener('change', updateModeUi);
}
if (el('bgDelaySel') && [8, 10, 12, 15].includes(initBgDelay)) {
  el('bgDelaySel').value = String(initBgDelay);
}
if (el('chSel')) {
  el('chSel').value = ['orig_left', 'dub_left', 'mix'].includes(initCh) ? initCh : 'orig_left';
  el('chSel').addEventListener('change', () => {
    const val = el('chSel').value;
    applyDubChannel(val);
    if (capNode) {
      capNode.port.postMessage({ cmd: 'channel', channel: captureChannelFor(el('modeSel').value, val) });
    }
  });
}
el('metaInfo').textContent = `目标桥接：${bridgeUrl} | Chunk: ${chunkMs} ms`;
updateModeUi();

el('modeSel').addEventListener('change', updateModeUi);
el('volRange').addEventListener('input', () => {
  const v = Number(el('volRange').value);
  el('volLbl').textContent = `${Math.round(v * 100)}%`;
  const eff = el('muteChk').checked ? 0 : v;
  if (playNode) playNode.port.postMessage({ cmd: 'volume', volume: eff });
  if (dubGain) dubGain.gain.value = eff;
});
el('muteChk').addEventListener('change', () => {
  const eff = el('muteChk').checked ? 0 : Number(el('volRange').value);
  if (playNode) playNode.port.postMessage({ cmd: 'volume', volume: eff });
  if (dubGain) dubGain.gain.value = eff;
});
el('startBtn').addEventListener('click', startAll);
el('stopBtn').addEventListener('click', () => stopAll(true));
window.addEventListener('beforeunload', () => stopAll(true));
