const STAGES = ['encoder', 'thinker', 'talker', 'flow', 'hift'];
const STORAGE_KEY = 'livoice_ext_prefs_v1';

const el = (id) => document.getElementById(id);
let lastPresets = {};

function getBridgeUrl() {
  return (el('bridgeUrl').value || 'http://127.0.0.1:8765').trim().replace(/\/+$/, '');
}

async function loadPrefs() {
  const res = await chrome.storage.local.get(STORAGE_KEY);
  const p = res[STORAGE_KEY] || {};
  if (p.bridgeUrl) el('bridgeUrl').value = p.bridgeUrl;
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
}

function savePrefs() {
  chrome.storage.local.set({
    [STORAGE_KEY]: {
      bridgeUrl: getBridgeUrl(),
      direction: el('direction').value,
      chunkMs: Number(el('chunkMs').value),
      duckDb: Number(el('duckDb').value),
      dubVolume: Number(el('dubVolume').value),
      subtitleEnabled: el('subtitleEnabled').checked,
    },
  });
}

function renderState(st) {
  if (!st) return;
  el('statusText').textContent = st.statusText || '未连接';
  el('dot').className = 'dot' + (st.running ? ' on' : (st.lastError ? ' err' : ''));
  el('startBtn').disabled = Boolean(st.running);
  el('stopBtn').disabled = !st.running;
  el('captionPreview').textContent = st.caption || '等待同传译文…';
  el('errorBar').textContent = st.lastError || '';
  if (st.metrics) {
    const m = st.metrics;
    el('metricsBar').textContent =
      `Enc ${Math.round(m.encoder_ms || 0)}ms | Thinker ${Math.round(m.thinker_ms || 0)}ms | ` +
      `Speech ${Math.round(m.write_ms || 0)}ms | HiFT ${Math.round(m.hift_ms || 0)}ms`;
  }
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

async function fetchDevices() {
  el('devWarn').textContent = '正在探测桥接设备…';
  try {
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
    el('devWarn').textContent = warns.length ? `⚠ ${warns.join('；')}` : (data.mock ? 'Mock 演示模式就绪' : '✓ 已连接真实 OV 桥接');
    el('errorBar').textContent = '';
  } catch (err) {
    el('devWarn').textContent = `无法连接桥接服务 (${err.message || err})`;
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

el('refreshDevBtn').addEventListener('click', fetchDevices);
el('applyDevBtn').addEventListener('click', applyDeviceConfig);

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
el('direction').addEventListener('change', savePrefs);
el('chunkMs').addEventListener('change', savePrefs);

el('startBtn').addEventListener('click', async () => {
  savePrefs();
  const res = await chrome.runtime.sendMessage({
    action: 'start',
    bridgeUrl: getBridgeUrl(),
    direction: el('direction').value,
    chunkMs: Number(el('chunkMs').value),
    duckDb: Number(el('duckDb').value),
    dubVolume: Number(el('dubVolume').value),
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
  await loadPrefs();
  const res = await chrome.runtime.sendMessage({ action: 'get_state' });
  if (res && res.state) renderState(res.state);
  await fetchDevices();
})();
