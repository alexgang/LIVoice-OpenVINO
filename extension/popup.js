const STAGES = ['encoder', 'thinker', 'talker', 'flow', 'hift'];
const STAGE_SHORT = { encoder: 'Enc', thinker: 'Thk', talker: 'Tlk', flow: 'Flow', hift: 'HiFT' };
const STORAGE_KEY = 'livoice_ext_prefs_v1';

const el = (id) => document.getElementById(id);
let lastPresets = {};
let lastSwState = null;
let lastBridgeHealth = null;
let pollTimer = null;

function getBridgeUrl() {
  return (el('bridgeUrl').value || 'http://127.0.0.1:8765').trim().replace(/\/+$/, '');
}

async function loadPrefs() {
  const res = await chrome.storage.local.get(STORAGE_KEY);
  const p = res[STORAGE_KEY] || {};
  if (p.bridgeUrl) el('bridgeUrl').value = p.bridgeUrl;
  if (p.inputSource) el('inputSource').value = p.inputSource;
  if (p.direction) el('direction').value = p.direction;
  if (p.chunkMs) el('chunkMs').value = String(p.chunkMs);
  if (p.duckDb !== undefined) {
    el('duckDb').value = String(p.duckDb);
    el('duckVal').textContent = `${p.duckDb} dB`;
  }
  if (p.dubVolume !== undefined) {
    el('dubVolume').value = String(p.dubVolume);
    el('volVal').textContent = `${Math.round(Number(p.dubVolume) * 100)}%`;
  }
  if (p.subtitleEnabled !== undefined) {
    el('subtitleEnabled').checked = Boolean(p.subtitleEnabled);
  }
  if (p.channelMode && el('channelMode')) {
    el('channelMode').value = p.channelMode;
  }
  if (p.bgKeep !== undefined && el('bgKeep')) {
    el('bgKeep').checked = Boolean(p.bgKeep);
  }
  if (p.videoDelay !== undefined && el('videoDelay')) {
    el('videoDelay').checked = Boolean(p.videoDelay);
  }
  if (p.bgDelaySec !== undefined && el('bgDelaySec')) {
    el('bgDelaySec').value = String(p.bgDelaySec);
  }
  if (p.bgDeviceSel && el('bgDeviceSel')) {
    el('bgDeviceSel').value = p.bgDeviceSel;
  }
  syncDelayOptsVisibility();
}

function parseBgDevice() {
  const raw = el('bgDeviceSel') ? el('bgDeviceSel').value : 'CPU|ANY_CORE';
  const [dev, ct] = String(raw || 'CPU|ANY_CORE').split('|');
  return { bgDevice: dev || 'CPU', bgCoreType: ct || 'ANY_CORE' };
}

function syncDelayOptsVisibility() {
  const mode = el('inputSource') ? el('inputSource').value : 'tab';
  const canVideoDelay = mode === 'tab' || mode === 'system';
  const vdEl = el('videoDelay');
  if (vdEl) {
    vdEl.disabled = !canVideoDelay;
    if (!canVideoDelay) vdEl.checked = false;
  }
  const bgOn = Boolean(el('bgKeep') && el('bgKeep').checked);
  const vdOn = Boolean(vdEl && vdEl.checked && !vdEl.disabled);
  if (el('bgOptsRow')) el('bgOptsRow').style.display = (bgOn || vdOn) ? 'grid' : 'none';
  if (el('bgDeviceField')) el('bgDeviceField').style.display = bgOn ? 'flex' : 'none';
  if (el('bgStatusBadge')) el('bgStatusBadge').style.display = bgOn ? 'block' : 'none';
}

async function closePlayerWindows() {
  try {
    const url = chrome.runtime.getURL('player.html');
    const tabs = await chrome.tabs.query({});
    const ids = tabs.filter((t) => t.url && t.url.startsWith(url)).map((t) => t.id);
    if (ids.length) await chrome.tabs.remove(ids);
  } catch (_e) {}
}

function renderBgStatus(st) {
  const b = el('bgStatusBadge');
  if (!b) return;
  if (!el('bgKeep') || !el('bgKeep').checked) {
    b.style.display = 'none';
    return;
  }
  b.style.display = 'block';
  if (!st || st.state === 'off') {
    b.textContent = 'BGM: 待命';
    return;
  }
  if (st.state === 'ok') {
    const rtf = st.rtf != null ? ` rtf=${Number(st.rtf).toFixed(2)}` : '';
    const lead = st.lead_sec != null ? ` lead=${Number(st.lead_sec).toFixed(1)}s` : '';
    b.textContent = `BGM: 就绪 (${st.device || 'CPU'}${rtf}${lead})`;
  } else if (st.state === 'starting') {
    b.textContent = 'BGM: 启动中…';
  } else {
    b.textContent = `BGM: ${st.state}${st.reason ? ' — ' + st.reason : ''}`;
  }
}

function savePrefs() {
  chrome.storage.local.set({
    [STORAGE_KEY]: {
      bridgeUrl: getBridgeUrl(),
      inputSource: el('inputSource').value,
      direction: el('direction').value,
      chunkMs: Number(el('chunkMs').value),
      duckDb: Number(el('duckDb').value),
      dubVolume: Number(el('dubVolume').value),
      subtitleEnabled: el('subtitleEnabled').checked,
      channelMode: el('channelMode') ? el('channelMode').value : 'orig_left',
      bgKeep: el('bgKeep') ? el('bgKeep').checked : false,
      videoDelay: el('videoDelay') ? el('videoDelay').checked : false,
      bgDelaySec: el('bgDelaySec') ? Number(el('bgDelaySec').value) : 12,
      bgDeviceSel: el('bgDeviceSel') ? el('bgDeviceSel').value : 'CPU|ANY_CORE',
    },
  });
}

function renderModuleStatus(info) {
  const box = el('moduleStatus');
  if (!box) return;
  if (!info) {
    box.innerHTML = '';
    return;
  }
  const states = info.stage_states || {};
  const devs = info.active_devices || (info.config && info.config.devices) || {};
  const secs = info.compile_sec || {};
  box.innerHTML = '';
  for (const s of STAGES) {
    const st = states[s] || (info.ready ? 'ready' : 'pending');
    const dev = devs[s] || '';
    const sec = secs[s];
    const icon = st === 'ready' ? '✓' : (st === 'loading' ? '⏳' : (st === 'error' ? '✕' : '○'));
    const secStr = (st === 'ready' && typeof sec === 'number') ? ` ${sec.toFixed(sec < 10 ? 1 : 0)}s` : '';
    const pill = document.createElement('span');
    pill.className = `mod-pill ${st}`;
    pill.textContent = `${icon} ${STAGE_SHORT[s] || s}${dev ? '@' + dev : ''}${secStr}`;
    box.appendChild(pill);
  }
}

function renderStatusSummary() {
  const h = lastBridgeHealth;
  const sw = lastSwState;
  const msgEl = el('engineStatusMsg');
  const preloadBtn = el('preloadBtn');
  const applyBtn = el('applyDevBtn');
  const tuneBtn = el('autoTuneBtn');

  if (sw && sw.running) {
    el('statusText').textContent = sw.statusText || '正在同传…';
    el('dot').className = 'dot on';
    el('startBtn').disabled = true;
    el('stopBtn').disabled = false;
    if (msgEl) msgEl.textContent = '● 正在同传中';
    if (preloadBtn) preloadBtn.style.display = 'none';
    if (applyBtn) applyBtn.disabled = true;
    if (tuneBtn) tuneBtn.disabled = true;
    renderModuleStatus(h);
    return;
  }

  el('stopBtn').disabled = true;
  if (!h) {
    el('statusText').textContent = '未连接';
    el('dot').className = 'dot';
    el('startBtn').disabled = true;
    if (msgEl) msgEl.textContent = '未连接桥接服务（请启动 Start_Bridge.bat）';
    if (preloadBtn) preloadBtn.style.display = 'none';
    if (applyBtn) applyBtn.disabled = false;
    if (tuneBtn) tuneBtn.disabled = false;
    renderModuleStatus(null);
    return;
  }

  renderModuleStatus(h);
  if (h.loading) {
    el('statusText').textContent = '模型加载中';
    el('dot').className = 'dot warn';
    el('startBtn').disabled = true;
    if (msgEl) msgEl.textContent = `⏳ ${h.load_message || '正在编译加载模型…'}`;
    if (preloadBtn) preloadBtn.style.display = 'none';
    if (applyBtn) applyBtn.disabled = true;
    if (tuneBtn) tuneBtn.disabled = true;
  } else if (h.load_error) {
    el('statusText').textContent = '加载失败';
    el('dot').className = 'dot err';
    el('startBtn').disabled = true;
    if (msgEl) msgEl.textContent = `✕ ${h.load_error}`;
    if (preloadBtn) {
      preloadBtn.textContent = '重试加载';
      preloadBtn.style.display = 'inline-block';
    }
    if (applyBtn) applyBtn.disabled = false;
    if (tuneBtn) tuneBtn.disabled = false;
  } else if (h.ready) {
    el('statusText').textContent = h.mock ? 'Mock 就绪' : '引擎就绪';
    el('dot').className = 'dot on';
    el('startBtn').disabled = false;
    if (msgEl) msgEl.textContent = h.mock ? '✓ Mock 引擎已就绪' : '✓ 全部 5 模块已就绪，可立即开始同传';
    if (preloadBtn) preloadBtn.style.display = 'none';
    if (applyBtn) applyBtn.disabled = false;
    if (tuneBtn) tuneBtn.disabled = false;
  } else {
    el('statusText').textContent = '未加载模型';
    el('dot').className = 'dot warn';
    el('startBtn').disabled = false;
    if (msgEl) msgEl.textContent = '已连接桥接，模型尚未加载';
    if (preloadBtn) {
      preloadBtn.textContent = '加载模型';
      preloadBtn.style.display = 'inline-block';
    }
    if (applyBtn) applyBtn.disabled = false;
    if (tuneBtn) tuneBtn.disabled = false;
  }
}

function renderState(st) {
  if (!st) return;
  lastSwState = st;
  el('captionPreview').textContent = st.caption || '等待同传译文…';
  el('errorBar').textContent = st.lastError || '';
  if (st.metrics || st.playStats) {
    const m = st.metrics || {};
    let txt =
      `Enc ${Math.round(m.encoder_ms || 0)}ms | Thinker ${Math.round(m.thinker_ms || 0)}ms | ` +
      `Speech ${Math.round(m.write_ms || 0)}ms | HiFT ${Math.round(m.hift_ms || 0)}ms`;
    if (st.playStats) {
      const ps = st.playStats;
      txt += ` | Buf ${(Number(ps.bufMs || 0) / 1000).toFixed(1)}s (${Number(ps.rate || 1).toFixed(2)}x)`;
    }
    if (Number(m.dropped_in_s || 0) > 0) {
      txt += ` | Drop ${Number(m.dropped_in_s).toFixed(1)}s`;
    }
    el('metricsBar').textContent = txt;
  }
  if (st.bgStatus) renderBgStatus(st.bgStatus);
  renderStatusSummary();
}

function fillSelectOptions(sel, items, selectedVal) {
  sel.innerHTML = '';
  for (const it of items) {
    const opt = document.createElement('option');
    opt.value = it.id;
    opt.textContent = it.label || (it.name && it.name !== it.id ? `${it.id} (${it.name})` : it.id);
    sel.appendChild(opt);
  }
  if (selectedVal) sel.value = selectedVal;
}

async function ensureBridgePermission(urlStr) {
  try {
    const u = new URL(urlStr);
    const isLocal = u.hostname === '127.0.0.1' || u.hostname === 'localhost';
    if (isLocal) return true;
    const originPattern = `${u.protocol}//${u.hostname}/*`;
    if (await chrome.permissions.contains({ origins: [originPattern] })) return true;
    return await chrome.permissions.request({ origins: [originPattern] });
  } catch (_e) {
    return true;
  }
}

async function fetchDevices() {
  el('devWarn').textContent = '正在探测桥接设备…';
  try {
    await ensureBridgePermission(getBridgeUrl());
    const resp = await fetch(`${getBridgeUrl()}/api/devices`);
    const data = await resp.json();
    if (!data.ok) throw new Error(data.error || '查询失败');

    lastPresets = data.presets || {};
    const ps = el('presetSelect');
    ps.innerHTML = '';
    for (const [k, v] of Object.entries(lastPresets)) {
      const opt = document.createElement('option');
      opt.value = k;
      opt.textContent = v.label || k;
      ps.appendChild(opt);
    }
    if (data.config && data.config.preset) ps.value = data.config.preset;

    const avail = data.available_devices || [{ id: 'CPU', name: 'CPU' }];
    const cfgDevs = (data.config && data.config.devices) || {};
    for (const s of STAGES) {
      fillSelectOptions(el(`dev_${s}`), avail, cfgDevs[s] || 'CPU');
    }
    if (Array.isArray(data.directions) && data.directions.length) {
      const dirSel = el('direction');
      const keepDir = dirSel.value || (data.config && data.config.direction) || 'en2zh';
      const labels = data.direction_labels || {};
      dirSel.innerHTML = '';
      for (const d of data.directions) {
        const opt = document.createElement('option');
        opt.value = d;
        opt.textContent = labels[d] || d;
        dirSel.appendChild(opt);
      }
      dirSel.value = data.directions.includes(keepDir) ? keepDir : data.directions[0];
    }
    if (data.config) {
      el('encoderCoreType').value = data.config.encoder_core_type || 'ECORE_ONLY';
      el('hiftCoreType').value = data.config.hift_core_type || 'PCORE_ONLY';
      el('hiftAsync').checked = Boolean(data.config.hift_async);
      if (data.config.chunk_ms) el('chunkMs').value = String(data.config.chunk_ms);
    }
    const warns = data.warnings || [];
    el('devWarn').textContent = warns.length ? `⚠ ${warns.join('；')}` : (data.mock ? 'Mock 演示模式' : '✓ 已连接真实 OV 桥接');
    el('errorBar').textContent = '';
    lastBridgeHealth = {
      ok: true,
      ready: Boolean(data.ready),
      loaded: Boolean(data.loaded),
      loading: Boolean(data.loading),
      load_stage: data.load_stage || '',
      load_message: data.load_message || '',
      load_error: data.load_error || null,
      stage_states: data.stage_states || {},
      compile_sec: data.compile_sec || {},
      active_devices: data.active_devices || cfgDevs,
      mock: Boolean(data.mock),
    };
    renderStatusSummary();
    schedulePoll();
  } catch (err) {
    lastBridgeHealth = null;
    el('devWarn').textContent = `无法连接桥接服务 (${err.message || err})`;
    renderStatusSummary();
    schedulePoll();
  }
}

function schedulePoll() {
  if (pollTimer) {
    clearTimeout(pollTimer);
    pollTimer = null;
  }
  if (!lastBridgeHealth || lastBridgeHealth.loading) {
    pollTimer = setTimeout(pollHealth, 1200);
  }
}

async function pollHealth() {
  pollTimer = null;
  const wasDisconnected = !lastBridgeHealth;
  const wasLoading = Boolean(lastBridgeHealth && lastBridgeHealth.loading);
  try {
    const resp = await fetch(`${getBridgeUrl()}/health`);
    const data = await resp.json();
    if (!data.ok) throw new Error('health not ok');
    lastBridgeHealth = data;
    renderStatusSummary();
    if (wasDisconnected || (wasLoading && !data.loading)) {
      await fetchDevices();
      return;
    }
  } catch (_e) {
    lastBridgeHealth = null;
    renderStatusSummary();
  }
  schedulePoll();
}

async function triggerPreload() {
  const btn = el('preloadBtn');
  if (btn) btn.disabled = true;
  try {
    await ensureBridgePermission(getBridgeUrl());
    const resp = await fetch(`${getBridgeUrl()}/api/load`, { method: 'POST' });
    const data = await resp.json();
    if (resp.ok && data.ok) {
      lastBridgeHealth = { ...(lastBridgeHealth || {}), ...data };
      renderStatusSummary();
      schedulePoll();
    } else {
      el('errorBar').textContent = data.error || `加载请求失败 (HTTP ${resp.status})`;
    }
  } catch (err) {
    el('errorBar').textContent = `加载请求失败：${err.message || err}`;
  } finally {
    if (btn) btn.disabled = false;
  }
}

async function applyDeviceConfig() {
  const devices = {};
  for (const s of STAGES) {
    devices[s] = el(`dev_${s}`).value;
  }
  const payload = {
    preset: el('presetSelect').value,
    devices,
    encoder_core_type: el('encoderCoreType').value,
    hift_core_type: el('hiftCoreType').value,
    hift_async: el('hiftAsync').checked,
    chunk_ms: Number(el('chunkMs').value),
  };
  el('devWarn').textContent = '正在应用设备配置…';
  try {
    const resp = await fetch(`${getBridgeUrl()}/api/config`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const data = await resp.json();
    if (!resp.ok || !data.ok) throw new Error(data.error || `HTTP ${resp.status}`);
    const warns = data.warnings || [];
    el('devWarn').textContent = warns.length ? `⚠ ${warns.join('；')}` : '✓ 设备配置已生效并保存';
    savePrefs();
  } catch (err) {
    el('devWarn').textContent = `应用失败：${err.message || err}`;
  }
}

el('presetSelect').addEventListener('change', () => {
  const key = el('presetSelect').value;
  if (key === 'custom') return;
  const p = lastPresets[key];
  if (!p) return;
  for (const s of STAGES) {
    if (p.devices && p.devices[s]) el(`dev_${s}`).value = p.devices[s];
  }
  if (p.encoder_core_type) el('encoderCoreType').value = p.encoder_core_type;
  if (p.hift_core_type) el('hiftCoreType').value = p.hift_core_type;
  if (p.hift_async !== undefined) el('hiftAsync').checked = Boolean(p.hift_async);
  if (p.chunk_ms) el('chunkMs').value = String(p.chunk_ms);
});

for (const s of STAGES) {
  el(`dev_${s}`).addEventListener('change', () => {
    el('presetSelect').value = 'custom';
  });
}

async function runAutoTune() {
  el('devWarn').textContent = '正在桥接端快速测速各推理设备 (约 5-10 秒)…';
  el('autoTuneBtn').disabled = true;
  try {
    await ensureBridgePermission(getBridgeUrl());
    const resp = await fetch(`${getBridgeUrl()}/api/auto_tune`, { method: 'POST' });
    const data = await resp.json();
    if (!resp.ok || !data.ok) throw new Error(data.error || `HTTP ${resp.status}`);
    const rec = data.recommended_config || {};
    const devs = rec.devices || {};
    for (const s of STAGES) {
      if (devs[s]) el(`dev_${s}`).value = devs[s];
    }
    if (rec.preset) el('presetSelect').value = rec.preset;
    if (rec.encoder_core_type) el('encoderCoreType').value = rec.encoder_core_type;
    if (rec.hift_core_type) el('hiftCoreType').value = rec.hift_core_type;
    if (rec.hift_async !== undefined) el('hiftAsync').checked = Boolean(rec.hift_async);
    el('devWarn').textContent = `✓ 测速完成 (${data.elapsed_s}s)：已填入推荐配置，请点击「应用设备配置」生效`;
  } catch (err) {
    el('devWarn').textContent = `自动测速失败：${err.message || err}`;
  } finally {
    el('autoTuneBtn').disabled = false;
  }
}

el('refreshDevBtn').addEventListener('click', fetchDevices);
el('autoTuneBtn').addEventListener('click', runAutoTune);
el('applyDevBtn').addEventListener('click', applyDeviceConfig);
if (el('preloadBtn')) el('preloadBtn').addEventListener('click', triggerPreload);
window.addEventListener('unload', () => {
  if (pollTimer) {
    clearTimeout(pollTimer);
    pollTimer = null;
  }
});

el('duckDb').addEventListener('input', () => {
  const db = Number(el('duckDb').value);
  el('duckVal').textContent = `${db} dB`;
  savePrefs();
  chrome.runtime.sendMessage({ action: 'set_duck', duckDb: db });
});

el('dubVolume').addEventListener('input', () => {
  const v = Number(el('dubVolume').value);
  el('volVal').textContent = `${Math.round(v * 100)}%`;
  savePrefs();
  chrome.runtime.sendMessage({ action: 'set_volume', dubVolume: v });
});

el('subtitleEnabled').addEventListener('change', () => {
  savePrefs();
  chrome.runtime.sendMessage({ action: 'set_subtitle', enabled: el('subtitleEnabled').checked });
});

el('bridgeUrl').addEventListener('change', savePrefs);
el('inputSource').addEventListener('change', () => {
  syncDelayOptsVisibility();
  savePrefs();
});
el('direction').addEventListener('change', savePrefs);
el('chunkMs').addEventListener('change', savePrefs);
if (el('channelMode')) {
  el('channelMode').addEventListener('change', () => {
    savePrefs();
    chrome.runtime.sendMessage({ action: 'set_channel_mode', channelMode: el('channelMode').value });
  });
}
if (el('bgKeep')) {
  el('bgKeep').addEventListener('change', () => {
    syncDelayOptsVisibility();
    savePrefs();
    chrome.runtime.sendMessage({ action: 'set_bg_keep', bgKeep: el('bgKeep').checked });
  });
}
if (el('videoDelay')) {
  el('videoDelay').addEventListener('change', () => {
    syncDelayOptsVisibility();
    savePrefs();
  });
}
if (el('bgDelaySec')) el('bgDelaySec').addEventListener('change', savePrefs);
if (el('bgDeviceSel')) el('bgDeviceSel').addEventListener('change', savePrefs);

el('startBtn').addEventListener('click', async () => {
  savePrefs();
  const mode = el('inputSource').value || 'tab';
  const channelMode = el('channelMode') ? el('channelMode').value : 'orig_left';
  const bgKeep = Boolean(el('bgKeep') && el('bgKeep').checked);
  const videoDelay = Boolean(el('videoDelay') && el('videoDelay').checked && !el('videoDelay').disabled);
  const bgDelaySec = el('bgDelaySec') ? Number(el('bgDelaySec').value) : 12;
  const { bgDevice, bgCoreType } = parseBgDevice();
  const bridgeUrl = getBridgeUrl();
  await ensureBridgePermission(bridgeUrl);
  if (videoDelay && (mode === 'tab' || mode === 'system')) {
    try { await chrome.runtime.sendMessage({ action: 'stop' }); } catch (_e) {}
    await closePlayerWindows();
    let targetTabId = null;
    if (mode === 'tab') {
      const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
      targetTabId = tab && tab.id ? tab.id : null;
    }
    const launchCfg = {
      mode,
      targetTabId,
      auto: mode === 'tab' && targetTabId != null,
      bridgeUrl,
      direction: el('direction').value,
      chunkMs: Number(el('chunkMs').value),
      duckDb: Number(el('duckDb').value),
      dubVolume: Number(el('dubVolume').value),
      bgKeep,
      bgDelaySec,
      bgDevice,
      bgCoreType,
      subtitleEnabled: el('subtitleEnabled').checked,
    };
    try {
      await chrome.storage.local.set({ livoice_player_launch_v1: launchCfg });
    } catch (_e) {}
    const params = new URLSearchParams({
      mode: launchCfg.mode,
      auto: launchCfg.auto ? '1' : '0',
      bridgeUrl: launchCfg.bridgeUrl,
      direction: launchCfg.direction,
      chunkMs: String(launchCfg.chunkMs),
      duckDb: String(launchCfg.duckDb),
      dubVolume: String(launchCfg.dubVolume),
      bgKeep: launchCfg.bgKeep ? '1' : '0',
      bgDelaySec: String(launchCfg.bgDelaySec),
      bgDevice: launchCfg.bgDevice,
      bgCoreType: launchCfg.bgCoreType,
      subtitleEnabled: launchCfg.subtitleEnabled ? '1' : '0',
    });
    if (targetTabId != null) params.set('targetTabId', String(targetTabId));
    // Open player window LAST: focus change closes this popup immediately.
    await chrome.windows.create({
      url: chrome.runtime.getURL(`player.html?${params.toString()}`),
      type: 'popup',
      state: 'maximized',
      focused: true,
    });
    return;
  }
  if (mode !== 'tab') {
    const params = new URLSearchParams({
      mode,
      bridgeUrl,
      direction: el('direction').value,
      chunkMs: String(el('chunkMs').value),
      dubVolume: String(el('dubVolume').value),
      channelMode,
      bgKeep: bgKeep ? '1' : '0',
      bgDelaySec: String(bgDelaySec),
      bgDevice,
      bgCoreType,
    });
    await chrome.windows.create({
      url: chrome.runtime.getURL(`capture-tab.html?${params.toString()}`),
      type: 'popup',
      width: 520,
      height: 620,
    });
    return;
  }
  const res = await chrome.runtime.sendMessage({
    action: 'start',
    bridgeUrl,
    direction: el('direction').value,
    chunkMs: Number(el('chunkMs').value),
    duckDb: Number(el('duckDb').value),
    dubVolume: Number(el('dubVolume').value),
    channelMode,
    bgKeep,
    bgDelaySec,
    bgDevice,
    bgCoreType,
    bgDuckDb: -4,
    subtitleEnabled: el('subtitleEnabled').checked,
  });
  if (res && res.state) renderState(res.state);
});

el('stopBtn').addEventListener('click', async () => {
  const res = await chrome.runtime.sendMessage({ action: 'stop' });
  if (res && res.state) renderState(res.state);
});

chrome.runtime.onMessage.addListener((msg) => {
  if (msg && msg.target === 'popup' && msg.event === 'state') {
    renderState(msg.state);
  }
});

(async () => {
  const vEl = el('extVersion');
  if (vEl && chrome.runtime && chrome.runtime.getManifest) {
    vEl.textContent = 'v' + chrome.runtime.getManifest().version;
  }
  await loadPrefs();
  const res = await chrome.runtime.sendMessage({ action: 'get_state' });
  if (res && res.state) renderState(res.state);
  await fetchDevices();
})();
