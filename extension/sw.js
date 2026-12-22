/**
 * sw.js — MV3 service worker coordinating tabCapture, offscreen audio bridge,
 * in-page subtitle overlay, and popup state sync.
 */
const OFFSCREEN_URL = 'offscreen.html';

const state = {
  running: false,
  tabId: null,
  statusText: '未连接',
  caption: '',
  subtitleEnabled: true,
  metrics: null,
  activeDevices: null,
  lastError: '',
};

async function ensureOffscreen() {
  const existing = await chrome.runtime.getContexts({
    contextTypes: ['OFFSCREEN_DOCUMENT'],
    documentUrls: [chrome.runtime.getURL(OFFSCREEN_URL)],
  });
  if (existing.length > 0) return;
  await chrome.offscreen.createDocument({
    url: OFFSCREEN_URL,
    reasons: ['USER_MEDIA', 'AUDIO_PLAYBACK'],
    justification: '捕获标签页音频并实时播放 LIVoice-Simul 同声传译配音',
  });
}

async function closeOffscreen() {
  const existing = await chrome.runtime.getContexts({
    contextTypes: ['OFFSCREEN_DOCUMENT'],
    documentUrls: [chrome.runtime.getURL(OFFSCREEN_URL)],
  });
  if (existing.length > 0) {
    await chrome.offscreen.closeDocument();
  }
}

async function injectOverlay(tabId) {
  if (!tabId) return;
  try {
    await chrome.scripting.executeScript({
      target: { tabId },
      files: ['subtitle-overlay.js'],
    });
  } catch (_e) {
    // Restricted pages (chrome://, edge://) cannot be injected
  }
}

function pushOverlay(text, visible) {
  if (!state.tabId) return;
  chrome.tabs.sendMessage(state.tabId, {
    target: 'overlay',
    text,
    visible: Boolean(visible),
  }).catch(() => {});
}

function broadcastState() {
  chrome.runtime.sendMessage({ target: 'popup', event: 'state', state }).catch(() => {});
}

async function handleStart(opts) {
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  if (!tab || !tab.id) {
    throw new Error('未找到当前活动标签页');
  }
  state.tabId = tab.id;
  state.caption = '';
  state.lastError = '';
  state.subtitleEnabled = opts.subtitleEnabled !== false;
  state.statusText = '正在建立音频流…';
  broadcastState();

  const streamId = await chrome.tabCapture.getMediaStreamId({ targetTabId: tab.id });
  await ensureOffscreen();
  if (state.subtitleEnabled) {
    await injectOverlay(tab.id);
    pushOverlay('已连接，等待同传译文…', true);
  }

  const res = await chrome.runtime.sendMessage({
    target: 'offscreen',
    action: 'start',
    streamId,
    bridgeUrl: opts.bridgeUrl || 'http://127.0.0.1:8765',
    direction: opts.direction || 'en2zh',
    chunkMs: opts.chunkMs || 2560,
    duckDb: opts.duckDb ?? -15,
    dubVolume: opts.dubVolume ?? 1.0,
    devices: opts.devices || null,
  });
  if (!res || !res.ok) {
    throw new Error((res && res.error) || 'offscreen 启动失败');
  }
  state.running = true;
  state.statusText = '正在同传…';
  broadcastState();
}

async function handleStop() {
  state.running = false;
  state.statusText = '已停止';
  pushOverlay('', false);
  try {
    await chrome.runtime.sendMessage({ target: 'offscreen', action: 'stop' });
  } catch (_e) {}
  try {
    await closeOffscreen();
  } catch (_e) {}
  broadcastState();
}

chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  if (!msg) return false;

  if (msg.target === 'sw') {
    if (msg.event === 'text' && msg.text) {
      state.caption += msg.text;
      if (state.caption.length > 600) {
        state.caption = state.caption.slice(-600);
      }
      if (state.subtitleEnabled) {
        pushOverlay(state.caption.slice(-140), true);
      }
      broadcastState();
    } else if (msg.event === 'ready') {
      state.activeDevices = msg.active_devices || null;
      state.statusText = msg.mock ? '同传中 (Mock)' : '同传中 (OV)';
      broadcastState();
    } else if (msg.event === 'metrics') {
      state.metrics = msg;
      broadcastState();
    } else if (msg.event === 'error') {
      state.lastError = msg.message || '未知错误';
      state.statusText = '错误';
      broadcastState();
    } else if (msg.event === 'ws_closed' && state.running) {
      state.running = false;
      state.statusText = '连接已断开';
      pushOverlay('', false);
      broadcastState();
    }
    return false;
  }

  if (msg.action === 'get_state') {
    sendResponse({ ok: true, state });
    return false;
  }
  if (msg.action === 'start') {
    handleStart(msg)
      .then(() => sendResponse({ ok: true, state }))
      .catch((err) => {
        state.running = false;
        state.lastError = String(err.message || err);
        state.statusText = '启动失败';
        broadcastState();
        sendResponse({ ok: false, error: state.lastError });
      });
    return true;
  }
  if (msg.action === 'stop') {
    handleStop().then(() => sendResponse({ ok: true, state }));
    return true;
  }
  if (msg.action === 'set_duck') {
    chrome.runtime.sendMessage({ target: 'offscreen', action: 'set_duck', duckDb: msg.duckDb }).catch(() => {});
    sendResponse({ ok: true });
    return false;
  }
  if (msg.action === 'set_volume') {
    chrome.runtime.sendMessage({ target: 'offscreen', action: 'set_volume', dubVolume: msg.dubVolume }).catch(() => {});
    sendResponse({ ok: true });
    return false;
  }
  if (msg.action === 'set_subtitle') {
    state.subtitleEnabled = Boolean(msg.enabled);
    if (state.tabId && state.subtitleEnabled) {
      injectOverlay(state.tabId).then(() => pushOverlay(state.caption.slice(-140), state.running));
    } else {
      pushOverlay('', false);
    }
    sendResponse({ ok: true });
    return false;
  }
  return false;
});
