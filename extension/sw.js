/**
 * sw.js — MV3 service worker coordinating tabCapture, offscreen audio bridge,
 * in-page subtitle overlay, and popup state sync.
 */
const OFFSCREEN_URL = 'offscreen.html';

const state = {
  running: false,
  tabId: null,
  playerTabId: null,
  statusText: '未连接',
  caption: '',
  subtitleEnabled: true,
  metrics: null,
  playStats: null,
  bgStatus: null,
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
  state.playStats = null;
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
    channelMode: opts.channelMode || 'orig_left',
    bgKeep: Boolean(opts.bgKeep),
    bgDelaySec: Number(opts.bgDelaySec || 12),
    bgDevice: opts.bgDevice || 'CPU',
    bgCoreType: opts.bgCoreType || 'ANY_CORE',
    bgDuckDb: Number(opts.bgDuckDb ?? -4),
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
  state.playStats = null;
  state.playerTabId = null;
  state.statusText = '已停止';
  pushOverlay('', false);
  try {
    await chrome.runtime.sendMessage({ target: 'player', action: 'stop' });
  } catch (_e) {}
  try {
    await chrome.runtime.sendMessage({ target: 'offscreen', action: 'stop' });
  } catch (_e) {}
  try {
    await closeOffscreen();
  } catch (_e) {}
  broadcastState();
}

chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => {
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
      if (msg.bg_status) state.bgStatus = msg.bg_status;
      state.statusText = msg.mock ? '同传中 (Mock)' : '同传中 (OV)';
      broadcastState();
    } else if (msg.event === 'bg_status') {
      state.bgStatus = msg;
      broadcastState();
    } else if (msg.event === 'metrics') {
      state.metrics = msg;
      if (msg.bg) state.bgStatus = msg.bg;
      broadcastState();
    } else if (msg.event === 'play_stats') {
      state.playStats = msg;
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
    } else if (msg.event === 'source_running') {
      state.running = true;
      state.playerTabId = (sender && sender.tab && msg.mode === 'video_player') ? sender.tab.id : null;
      state.caption = '';
      state.lastError = '';
      state.playStats = null;
      state.statusText = `同传中 (${msg.mode || 'ext'})`;
      broadcastState();
    } else if (msg.event === 'source_stopped') {
      state.running = false;
      state.playerTabId = null;
      state.playStats = null;
      state.statusText = '已停止';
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
    chrome.runtime.sendMessage({ target: 'player', action: 'set_duck', duckDb: msg.duckDb }).catch(() => {});
    sendResponse({ ok: true });
    return false;
  }
  if (msg.action === 'set_volume') {
    chrome.runtime.sendMessage({ target: 'offscreen', action: 'set_volume', dubVolume: msg.dubVolume }).catch(() => {});
    chrome.runtime.sendMessage({ target: 'player', action: 'set_volume', dubVolume: msg.dubVolume }).catch(() => {});
    sendResponse({ ok: true });
    return false;
  }
  if (msg.action === 'set_channel_mode') {
    chrome.runtime.sendMessage({ target: 'offscreen', action: 'set_channel_mode', channelMode: msg.channelMode }).catch(() => {});
    sendResponse({ ok: true });
    return false;
  }
  if (msg.action === 'set_bg_keep') {
    chrome.runtime.sendMessage({ target: 'offscreen', action: 'set_bg_keep', bgKeep: Boolean(msg.bgKeep) }).catch(() => {});
    chrome.runtime.sendMessage({ target: 'player', action: 'set_bg_keep', bgKeep: Boolean(msg.bgKeep) }).catch(() => {});
    sendResponse({ ok: true });
    return false;
  }
  if (msg.action === 'set_subtitle') {
    state.subtitleEnabled = Boolean(msg.enabled);
    chrome.runtime.sendMessage({ target: 'player', action: 'set_subtitle', enabled: state.subtitleEnabled }).catch(() => {});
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
