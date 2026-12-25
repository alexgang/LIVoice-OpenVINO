/**
 * player.js — Single-clock delayed video + BGM + dubbing + subtitle player
 * for LIVoice-Simul v1.3.0.
 *
 * Aligns 5 streams onto ONE AudioContext (48 kHz) origin `t0`:
 *   1. Delayed Video (WebCodecs VP8/VP9/AV1 ring buffer -> canvas)
 *   2. Delayed Original Audio (DelayNode(D) + ducking)
 *   3. Separated BGM (0x04 via BgAudioScheduler, optional)
 *   4. Stamped Translated Dubbing (0x05 via BgAudioScheduler, always active)
 *   5. Delayed Translated Subtitles (event:text with t_start via SubtitleDelayQueue)
 */
(() => {
  const PROTO_PCM_IN = 0x01;
  const PROTO_BG_OUT = 0x04;
  const PROTO_DUB_OUT = 0x05;
  const LAUNCH_KEY = 'livoice_player_launch_v1';
  const HEADPHONE_RE = /耳机|耳麦|headphone|headset|earphone|earbud|buds|airpods|hands-?free|蓝牙|bluetooth/i;

  const el = (id) => document.getElementById(id);
  const cv = el('cv');
  // Keep main display canvas GPU-accelerated (no CPU pixel readback flag).
  const ctx2d = cv.getContext('2d', { alpha: false });

  let cfg = {
    mode: 'tab',
    targetTabId: null,
    auto: false,
    bridgeUrl: 'http://127.0.0.1:8765',
    direction: 'en2zh',
    chunkMs: 2560,
    duckDb: -15,
    dubVolume: 1.0,
    bgKeep: false,
    bgDelaySec: 12.0,
    bgDevice: 'CPU',
    bgCoreType: 'ANY_CORE',
    subtitleEnabled: true,
    dubSink: 'default',
  };

  let running = false;
  let stopping = false;
  let audioCtx = null;
  let mediaStream = null;
  let srcNode = null;
  let origDelay = null;
  let duckGain = null;
  let origMix = null;
  let bgDuck = null;
  let bgGate = null;
  let dubGain = null;
  let dubSinkDest = null;
  let dubSinkEl = null;
  let silentSink = null;
  let captureNode = null;
  let captureBgNode = null;
  let bgSched = null;
  let subQueue = null;
  let videoPipe = null;
  let videoReader = null;
  let ws = null;
  let wsReady = false;
  let tickTimer = null;
  let t0 = 0;
  let lastBgStatus = null;
  let lastMetrics = null;
  let bgKeepActive = false;
  let subsEnabled = true;
  let dubSinkPref = 'default';

  function dbToGain(db) {
    if (self.LivBgAudio && self.LivBgAudio.dbToGain) {
      return self.LivBgAudio.dbToGain(db);
    }
    const v = Number(db);
    if (!Number.isFinite(v)) return 1.0;
    if (v <= -55) return 0.0;
    return Math.pow(10, v / 20);
  }

  function setStatus(text, cls) {
    el('statusBadge').textContent = text;
    el('dot').className = 'dot' + (cls ? ' ' + cls : '');
  }

  function setError(msg) {
    const bar = el('errBar');
    if (!msg) {
      bar.textContent = '';
      bar.classList.remove('show');
      return;
    }
    bar.textContent = String(msg);
    bar.classList.add('show');
    notifySw({ event: 'error', message: String(msg) });
  }

  function setOverlay(visible, title, detail, progressRatio, showStartBtn) {
    const ov = el('bufOverlay');
    if (!visible) {
      ov.classList.add('hidden');
      return;
    }
    ov.classList.remove('hidden');
    if (title !== undefined) el('bufTitle').textContent = title;
    if (detail !== undefined) el('bufDetail').textContent = detail;
    if (progressRatio !== undefined) {
      const pct = Math.max(0, Math.min(100, Math.round(progressRatio * 100)));
      el('bufBar').style.width = `${pct}%`;
    }
    if (showStartBtn !== undefined) {
      el('btnOverlayStart').style.display = showStartBtn ? 'inline-block' : 'none';
    }
  }

  function notifySw(payload) {
    try {
      chrome.runtime.sendMessage({ target: 'sw', ...payload }).catch(() => {});
    } catch (_e) {}
  }

  function parseLaunchParams(stored) {
    const qs = new URLSearchParams(location.search);
    const s = stored || {};
    const pickStr = (qKey, sKey, def) => (qs.has(qKey) ? qs.get(qKey) : (s[sKey] !== undefined ? String(s[sKey]) : def));
    const pickNum = (qKey, sKey, def) => {
      const raw = qs.has(qKey) ? qs.get(qKey) : s[sKey];
      const n = Number(raw);
      return Number.isFinite(n) ? n : def;
    };
    const pickBool = (qKey, sKey, def) => {
      if (qs.has(qKey)) {
        const v = qs.get(qKey);
        return v === '1' || v === 'true';
      }
      if (s[sKey] !== undefined) return Boolean(s[sKey]);
      return def;
    };
    const tabRaw = qs.has('targetTabId') ? qs.get('targetTabId') : s.targetTabId;
    const targetTabId = (tabRaw !== null && tabRaw !== undefined && tabRaw !== '') ? Number(tabRaw) : null;
    return {
      mode: pickStr('mode', 'mode', 'tab') === 'system' ? 'system' : 'tab',
      targetTabId: Number.isFinite(targetTabId) && targetTabId > 0 ? targetTabId : null,
      auto: pickBool('auto', 'auto', false),
      bridgeUrl: pickStr('bridgeUrl', 'bridgeUrl', 'http://127.0.0.1:8765').replace(/\/+$/, ''),
      direction: pickStr('direction', 'direction', 'en2zh'),
      chunkMs: pickNum('chunkMs', 'chunkMs', 2560),
      duckDb: pickNum('duckDb', 'duckDb', -15),
      dubVolume: pickNum('dubVolume', 'dubVolume', 1.0),
      bgKeep: pickBool('bgKeep', 'bgKeep', false),
      bgDelaySec: Math.max(6, Math.min(20, pickNum('bgDelaySec', 'bgDelaySec', 12))),
      bgDevice: pickStr('bgDevice', 'bgDevice', 'CPU'),
      bgCoreType: pickStr('bgCoreType', 'bgCoreType', 'ANY_CORE'),
      subtitleEnabled: pickBool('subtitleEnabled', 'subtitleEnabled', true),
      dubSink: pickStr('dubSink', 'dubSink', 'default'),
    };
  }

  function syncControlsFromCfg() {
    bgKeepActive = Boolean(cfg.bgKeep);
    subsEnabled = Boolean(cfg.subtitleEnabled);
    dubSinkPref = cfg.dubSink || 'default';
    el('chkBgKeep').checked = bgKeepActive;
    el('rngDuck').value = String(cfg.duckDb);
    el('lblDuck').textContent = `${cfg.duckDb} dB`;
    el('rngVol').value = String(cfg.dubVolume);
    el('lblVol').textContent = `${Math.round(cfg.dubVolume * 100)}%`;
    el('chkSubs').checked = subsEnabled;
    el('mDelay').textContent = `${Number(cfg.bgDelaySec).toFixed(1)}s`;
    el('mBg').textContent = bgKeepActive ? '启动中' : '关';
    if (!subsEnabled) {
      el('subsBar').classList.add('hidden');
    }
  }

  async function listAudioOutputs() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) return [];
    let outs = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === 'audiooutput');
    if (outs.length && outs.every((d) => !d.label)) {
      try {
        const tmp = await navigator.mediaDevices.getUserMedia({ audio: true });
        tmp.getTracks().forEach((t) => t.stop());
        outs = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === 'audiooutput');
      } catch (_e) {}
    }
    return outs;
  }

  async function refreshSinkOptions() {
    try {
      const outs = await listAudioOutputs();
      const sel = el('selSink');
      const keep = Array.from(sel.options).slice(0, 2);
      sel.innerHTML = '';
      for (const o of keep) sel.appendChild(o);
      for (const d of outs) {
        if (d.deviceId === 'default' || d.deviceId === 'communications') continue;
        const opt = document.createElement('option');
        opt.value = d.deviceId;
        opt.textContent = d.label || '(未命名输出设备)';
        sel.appendChild(opt);
      }
      if (Array.from(sel.options).some((o) => o.value === dubSinkPref)) {
        sel.value = dubSinkPref;
      } else {
        sel.value = 'default';
      }
    } catch (_e) {}
  }

  function unplugDubAudible() {
    if (!dubGain) return;
    if (audioCtx) {
      try { dubGain.disconnect(audioCtx.destination); } catch (_e) {}
    }
    if (dubSinkDest) {
      try { dubGain.disconnect(dubSinkDest); } catch (_e) {}
    }
  }

  async function applyDubSink(pref) {
    dubSinkPref = pref || 'default';
    if (!audioCtx || !dubGain) return;
    try {
      if (dubSinkPref === 'default') {
        unplugDubAudible();
        dubGain.connect(audioCtx.destination);
        if (dubSinkEl) {
          try { dubSinkEl.pause(); } catch (_e) {}
        }
        return;
      }
      const outs = await listAudioOutputs();
      const real = outs.filter((d) => d.deviceId !== 'default' && d.deviceId !== 'communications');
      let pick = null;
      if (dubSinkPref !== 'auto') {
        pick = real.find((d) => d.deviceId === dubSinkPref) || null;
      }
      if (!pick) {
        pick = real.find((d) => HEADPHONE_RE.test(d.label || '')) || null;
      }
      if (!pick) {
        unplugDubAudible();
        dubGain.connect(audioCtx.destination);
        if (dubSinkEl) {
          try { dubSinkEl.pause(); } catch (_e) {}
        }
        return;
      }
      if (!dubSinkDest) dubSinkDest = audioCtx.createMediaStreamDestination();
      if (!dubSinkEl) {
        dubSinkEl = new Audio();
        dubSinkEl.srcObject = dubSinkDest.stream;
      }
      if (typeof dubSinkEl.setSinkId === 'function') {
        await dubSinkEl.setSinkId(pick.deviceId);
        await dubSinkEl.play();
        unplugDubAudible();
        dubGain.connect(dubSinkDest);
        return;
      }
    } catch (e) {
      setError(`切换配音输出设备失败：${(e && e.message) || e}`);
    }
    unplugDubAudible();
    dubGain.connect(audioCtx.destination);
  }

  async function captureMediaStream(preferDisplayMedia) {
    if (!preferDisplayMedia && cfg.mode === 'tab' && cfg.targetTabId != null
        && chrome.tabCapture && chrome.tabCapture.getMediaStreamId) {
      try {
        const streamId = await chrome.tabCapture.getMediaStreamId({ targetTabId: Number(cfg.targetTabId) });
        if (!streamId) {
          throw new Error('tabCapture.getMediaStreamId 返回空');
        }
        const stream = await navigator.mediaDevices.getUserMedia({
          audio: {
            mandatory: {
              chromeMediaSource: 'tab',
              chromeMediaSourceId: streamId,
            },
          },
          video: {
            mandatory: {
              chromeMediaSource: 'tab',
              chromeMediaSourceId: streamId,
              maxWidth: 1280,
              maxHeight: 720,
              maxFrameRate: 30,
            },
          },
        });
        return { stream, via: 'tabCapture' };
      } catch (e) {
        const msg = `标签页自动捕获失败（${(e && e.message) || e}），可点击按钮手动选择标签页/窗口。`;
        throw new Error(msg);
      }
    }

    const constraints = cfg.mode === 'system'
      ? {
          video: { width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 30 } },
          audio: true,
        }
      : {
          video: { width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 30 } },
          audio: true,
          systemAudio: 'exclude',
          selfBrowserSurface: 'include',
          preferCurrentTab: true,
        };
    const stream = await navigator.mediaDevices.getDisplayMedia(constraints);
    return { stream, via: 'getDisplayMedia' };
  }

  function renderBgHud() {
    if (!bgKeepActive) {
      el('mBg').textContent = '关';
      return;
    }
    const st = lastBgStatus;
    if (!st || st.state === 'off') {
      el('mBg').textContent = '启动中';
    } else if (st.state === 'ok') {
      const rtf = st.rtf != null ? ` rtf=${Number(st.rtf).toFixed(2)}` : '';
      el('mBg').textContent = `正常(${st.device || 'CPU'}${rtf})`;
    } else if (st.state === 'starting') {
      el('mBg').textContent = '加载模型中';
    } else {
      el('mBg').textContent = `${st.state}${st.reason ? ':' + st.reason : ''}`;
    }
  }

  function updateHudAndOverlay() {
    const now = audioCtx ? audioCtx.currentTime : t0;
    if (videoPipe) {
      const vs = videoPipe.getStats(now);
      el('mCodec').textContent = vs.label || vs.codec || '—';
      el('mRes').textContent = vs.width && vs.height ? `${vs.width}×${vs.height}` : '—';
      el('mQueue').textContent = String(vs.queued);
      el('mEnc').textContent = String(vs.encoded);
      el('mDec').textContent = String(vs.decoded);
      el('mDraw').textContent = String(vs.drawn);
      el('mDrop').textContent = `${vs.encodeSkipped}/${vs.dropped + vs.drawDropped}`;
      el('mDelay').textContent = `${Number(vs.delaySec).toFixed(1)}s`;
      if (running && vs.drawn === 0) {
        setOverlay(
          true,
          `正在缓冲延迟画面以对齐配音与背景音… 剩余 ${vs.remainingBufferSec.toFixed(1)} s`,
          `目标延迟 D = ${Number(vs.delaySec).toFixed(1)} s | 编解码器 ${vs.label || '探测中'} | 缓冲帧 ${vs.queued}`,
          vs.bufferFillRatio,
          false
        );
      } else if (running && vs.drawn > 0) {
        setOverlay(false);
      }
    }
    if (bgSched) {
      const bs = bgSched.getStats();
      el('mSync').textContent = bs.dubSyncMs == null ? '—' : `${bs.dubSyncMs > 0 ? '+' : ''}${bs.dubSyncMs} ms`;
      el('mRate').textContent = `${Number(bs.dubRate || 1.0).toFixed(2)}×`;
    }
    if (lastMetrics) {
      const m = lastMetrics;
      el('mEng').textContent =
        `Enc ${Math.round(m.encoder_ms || 0)} | Thk ${Math.round(m.thinker_ms || 0)} | ` +
        `Spc ${Math.round(m.write_ms || 0)} | HiFT ${Math.round(m.hift_ms || 0)} ms`;
    }
    renderBgHud();
  }

  function startVideoTrackPump(videoTrack) {
    if (!videoTrack || typeof MediaStreamTrackProcessor === 'undefined') {
      throw new Error('当前浏览器不支持 MediaStreamTrackProcessor');
    }
    const proc = new MediaStreamTrackProcessor({ track: videoTrack });
    videoReader = proc.readable.getReader();
    (async () => {
      try {
        for (;;) {
          const { value, done } = await videoReader.read();
          if (done || stopping) {
            if (value) {
              try { value.close(); } catch (_e) {}
            }
            break;
          }
          if (!value) continue;
          const now = audioCtx ? audioCtx.currentTime : t0;
          if (videoPipe) {
            await videoPipe.onInputFrame(value, now);
          } else {
            try { value.close(); } catch (_e) {}
          }
        }
      } catch (e) {
        if (!stopping) {
          setError(`视频读取异常：${(e && e.message) || e}`);
        }
      }
    })();
  }

  async function wireAndStartPipeline(stream) {
    const audioTrack = stream.getAudioTracks()[0];
    const videoTrack = stream.getVideoTracks()[0];
    if (!audioTrack) {
      throw new Error('未捕获到音频轨！请务必勾选「共享标签页音频 / 共享系统音频」。');
    }
    if (!videoTrack) {
      throw new Error('未捕获到视频轨！请确认所选标签页/屏幕正在共享画面。');
    }

    const delaySec = Math.max(6, Math.min(20, Number(cfg.bgDelaySec || 12)));
    audioCtx = new AudioContext({ sampleRate: 48000, latencyHint: 'interactive' });
    await audioCtx.resume();
    await audioCtx.audioWorklet.addModule(chrome.runtime.getURL('capture-worklet.js'));
    await audioCtx.audioWorklet.addModule(chrome.runtime.getURL('capture-bg-worklet.js'));

    const wsUrl = cfg.bridgeUrl.replace(/^http/i, 'ws').replace(/\/+$/, '') + '/ws';
    ws = new WebSocket(wsUrl);
    ws.binaryType = 'arraybuffer';

    setStatus('连接桥接中…', 'warn');
    setOverlay(true, '正在连接桥接服务并等待引擎就绪…', wsUrl, 0.05, false);

    const readyPromise = new Promise((resolve, reject) => {
      let settled = false;
      ws.onopen = () => {
        const startPayload = {
          event: 'start',
          direction: cfg.direction || 'en2zh',
          chunk_ms: Number(cfg.chunkMs || 2560),
          realtime: true,
          stamped_dub: true,
          bg_keep: bgKeepActive,
          bg_delay_sec: delaySec,
          bg_duck_db: -4,
          bg_device: cfg.bgDevice || 'CPU',
          bg_core_type: cfg.bgCoreType || 'ANY_CORE',
        };
        ws.send(JSON.stringify(startPayload));
      };
      ws.onerror = () => {
        const err = new Error('WebSocket 连接失败，请确认 Start_Bridge.bat 已启动。');
        if (!settled) {
          settled = true;
          reject(err);
        } else {
          setError(err.message);
        }
      };
      ws.onclose = () => {
        wsReady = false;
        if (!settled) {
          settled = true;
          reject(new Error('WebSocket 在引擎就绪前已关闭'));
        } else if (running && !stopping) {
          setError('桥接连接已断开');
          stopSession(false);
        }
      };
      ws.onmessage = (ev) => {
        if (typeof ev.data === 'string') {
          let data;
          try {
            data = JSON.parse(ev.data);
          } catch (_e) {
            return;
          }
          if (data.event === 'status') {
            setOverlay(true, '正在等待桥接引擎就绪…', data.message || '模型加载中…', 0.08, false);
          } else if (data.event === 'ready') {
            wsReady = true;
            if (data.bg_status) {
              lastBgStatus = data.bg_status;
              renderBgHud();
            }
            if (!settled) {
              settled = true;
              resolve(data);
            }
            notifySw({ event: 'ready', ...data });
          } else if (data.event === 'text') {
            if (subQueue && data.text) {
              subQueue.push(data.text, data.t_start, audioCtx ? audioCtx.currentTime : t0);
            }
            notifySw({ event: 'text', text: data.text });
          } else if (data.event === 'bg_status') {
            lastBgStatus = data;
            if (data.state === 'unavailable' && bgSched) {
              bgSched.stopAllBg(data.reason || 'unavailable');
            }
            renderBgHud();
            notifySw({ event: 'bg_status', ...data });
          } else if (data.event === 'metrics') {
            lastMetrics = data;
            if (data.bg) {
              lastBgStatus = data.bg;
              renderBgHud();
            }
            notifySw({ ...data, event: 'metrics' });
          } else if (data.event === 'error') {
            const msg = data.message || '服务端错误';
            if (!settled) {
              settled = true;
              reject(new Error(msg));
            } else {
              setError(msg);
            }
          }
        } else if (ev.data instanceof ArrayBuffer && ev.data.byteLength > 1) {
          const view = new Uint8Array(ev.data);
          const op = view[0];
          if (op === PROTO_BG_OUT && bgSched) {
            try { bgSched.scheduleBg(self.LivBgAudio.unpackBgOutPacket(ev.data)); } catch (_e) {}
          } else if (op === PROTO_DUB_OUT && bgSched) {
            try { bgSched.scheduleDub(self.LivBgAudio.unpackDubOutPacket(ev.data)); } catch (_e) {}
          }
        }
      };
    });

    const readyData = await readyPromise;
    if (stopping) return;

    // Establish SINGLE shared clock origin t0 at the exact moment WS reports ready.
    t0 = audioCtx.currentTime;

    srcNode = audioCtx.createMediaStreamSource(new MediaStream([audioTrack]));
    origDelay = audioCtx.createDelay(Math.max(2, delaySec + 2));
    origDelay.delayTime.value = delaySec;
    duckGain = audioCtx.createGain();
    duckGain.gain.value = dbToGain(cfg.duckDb);
    origMix = audioCtx.createGain();
    origMix.gain.value = 1;
    srcNode.connect(origDelay);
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
    dubGain.gain.value = Number(cfg.dubVolume ?? 1.0);
    dubGain.connect(audioCtx.destination);
    await applyDubSink(dubSinkPref);
    refreshSinkOptions();

    captureNode = new AudioWorkletNode(audioCtx, 'liv-capture-processor', {
      processorOptions: { targetRate: 16000, inputRate: audioCtx.sampleRate, frameMs: 40 },
    });
    captureBgNode = new AudioWorkletNode(audioCtx, 'liv-capture-bg-processor', {
      processorOptions: { frameMs: 100, enabled: bgKeepActive },
    });
    silentSink = audioCtx.createGain();
    silentSink.gain.value = 0;

    // Connect both uplink worklets in the SAME synchronous turn so t0 matches exactly.
    srcNode.connect(captureNode);
    srcNode.connect(captureBgNode);
    captureNode.connect(silentSink);
    captureBgNode.connect(silentSink);
    silentSink.connect(audioCtx.destination);

    captureNode.port.onmessage = (ev) => {
      if (!wsReady || !ws || ws.readyState !== WebSocket.OPEN || !ev.data || !ev.data.pcm) return;
      const pcmBytes = new Uint8Array(ev.data.pcm);
      const pkt = new Uint8Array(1 + pcmBytes.length);
      pkt[0] = PROTO_PCM_IN;
      pkt.set(pcmBytes, 1);
      ws.send(pkt.buffer);
    };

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

    bgSched = new self.LivBgAudio.BgAudioScheduler(audioCtx, {
      t0,
      delaySec,
      bgDuckDb: -4,
      bgActive: bgKeepActive,
      origMixGain: origMix,
      bgDuckGain: bgDuck,
      bgGateGain: bgGate,
      dubDestNode: dubGain,
    });

    subQueue = new self.LivVideoDelay.SubtitleDelayQueue(t0, delaySec, 240);

    videoPipe = new self.LivVideoDelay.VideoDelayPipeline({
      t0,
      delaySec,
      encodeFps: 15,
      maxWidth: 1280,
      maxHeight: 720,
      onResize: (w, h) => {
        cv.width = w;
        cv.height = h;
      },
      onDraw: (frame) => {
        ctx2d.drawImage(frame, 0, 0, cv.width, cv.height);
      },
      onCodecSelected: (info) => {
        el('mCodec').textContent = info.label || info.codec;
        el('mRes').textContent = `${info.width}×${info.height}`;
      },
      onError: (err) => {
        setError(`视频管线提示：${(err && err.message) || err}`);
      },
    });

    videoTrack.addEventListener('ended', () => {
      if (running && !stopping) stopSession(true);
    });

    startVideoTrackPump(videoTrack);

    tickTimer = setInterval(() => {
      if (!running || !audioCtx) return;
      const now = audioCtx.currentTime;
      if (videoPipe) {
        videoPipe.pumpDecoder(now);
        videoPipe.pumpDraws(now);
      }
      if (subQueue) {
        const res = subQueue.drainDue(now);
        if (res.changed) {
          const bar = el('subsBar');
          bar.textContent = res.text;
          if (subsEnabled && res.text) bar.classList.remove('hidden');
        }
      }
      updateHudAndOverlay();
    }, 40);

    running = true;
    el('btnStart').style.display = 'none';
    el('btnStop').disabled = false;
    setStatus(readyData.mock ? '同传对齐中 (Mock)' : '同传对齐中 (OV)', 'ok');
    setOverlay(
      true,
      `正在缓冲延迟画面以对齐配音与背景音… 剩余 ${delaySec.toFixed(1)} s`,
      `目标延迟 D = ${delaySec.toFixed(1)} s | 单时钟 t0=${t0.toFixed(2)}s`,
      0.0,
      false
    );
    notifySw({ event: 'source_running', mode: 'video_player' });
  }

  async function startSession(preferDisplayMedia = false) {
    if (running) return;
    stopping = false;
    setError('');
    el('btnStart').disabled = true;
    el('btnOverlayStart').disabled = true;
    setStatus('请求音视频捕获…', 'warn');
    try {
      const cap = await captureMediaStream(preferDisplayMedia);
      mediaStream = cap.stream;
      await wireAndStartPipeline(mediaStream);
    } catch (e) {
      await stopSession(false);
      const msg = String((e && e.message) || e);
      setError(msg);
      setStatus('捕获未开始', 'err');
      el('btnStart').style.display = 'inline-block';
      el('btnStart').disabled = false;
      el('btnStart').textContent = '手动选择标签页/窗口捕获';
      el('btnOverlayStart').disabled = false;
      setOverlay(true, '未能自动开始捕获', msg, 0, true);
    }
  }

  async function stopSession(notify = true) {
    if (stopping) return;
    stopping = true;
    running = false;
    wsReady = false;
    if (tickTimer) {
      clearInterval(tickTimer);
      tickTimer = null;
    }
    if (videoReader) {
      try { await videoReader.cancel(); } catch (_e) {}
      videoReader = null;
    }
    if (videoPipe) {
      try { videoPipe.stop(); } catch (_e) {}
      videoPipe = null;
    }
    if (bgSched) {
      try { bgSched.stopAll(); } catch (_e) {}
      bgSched = null;
    }
    if (subQueue) {
      subQueue.clear();
      subQueue = null;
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
    for (const n of [silentSink, dubGain, bgGate, bgDuck, origMix, duckGain, origDelay, srcNode]) {
      if (n) {
        try { n.disconnect(); } catch (_e) {}
      }
    }
    silentSink = null; dubGain = null; bgGate = null; bgDuck = null;
    origMix = null; duckGain = null; origDelay = null; srcNode = null;
    if (dubSinkEl) {
      try { dubSinkEl.pause(); dubSinkEl.srcObject = null; } catch (_e) {}
      dubSinkEl = null;
    }
    dubSinkDest = null;
    if (mediaStream) {
      mediaStream.getTracks().forEach((t) => t.stop());
      mediaStream = null;
    }
    if (audioCtx) {
      try { await audioCtx.close(); } catch (_e) {}
      audioCtx = null;
    }
    el('btnStop').disabled = true;
    el('subsBar').textContent = '';
    el('subsBar').classList.add('hidden');
    if (notify) {
      setStatus('已停止', '');
      setOverlay(true, '已停止延迟同传', '可关闭此窗口，或点击按钮重新选择捕获源。', 0, true);
      el('btnStart').style.display = 'inline-block';
      el('btnStart').disabled = false;
      notifySw({ event: 'source_stopped' });
    }
    stopping = false;
  }

  function applyLiveBgKeep(on) {
    bgKeepActive = Boolean(on);
    el('chkBgKeep').checked = bgKeepActive;
    if (captureBgNode) {
      try { captureBgNode.port.postMessage({ cmd: 'enable', enabled: bgKeepActive }); } catch (_e) {}
    }
    if (bgSched) {
      bgSched.setBgActive(bgKeepActive);
    }
    if (ws && ws.readyState === WebSocket.OPEN) {
      try { ws.send(JSON.stringify({ event: 'bg_keep', on: bgKeepActive })); } catch (_e) {}
    }
    renderBgHud();
  }

  function applyLiveDuck(db) {
    const v = Number(db);
    if (!Number.isFinite(v)) return;
    cfg.duckDb = v;
    el('rngDuck').value = String(v);
    el('lblDuck').textContent = `${v} dB`;
    if (duckGain) duckGain.gain.value = dbToGain(v);
  }

  function applyLiveVol(vol) {
    const v = Number(vol);
    if (!Number.isFinite(v)) return;
    cfg.dubVolume = v;
    el('rngVol').value = String(v);
    el('lblVol').textContent = `${Math.round(v * 100)}%`;
    if (dubGain) dubGain.gain.value = v;
  }

  function applyLiveSubs(on) {
    subsEnabled = Boolean(on);
    el('chkSubs').checked = subsEnabled;
    const bar = el('subsBar');
    if (!subsEnabled) {
      bar.classList.add('hidden');
    } else if (bar.textContent) {
      bar.classList.remove('hidden');
    }
  }

  // UI listeners
  el('btnStart').addEventListener('click', () => startSession(cfg.mode !== 'tab' || el('btnStart').textContent.includes('手动')));
  el('btnOverlayStart').addEventListener('click', () => startSession(cfg.mode !== 'tab' || el('btnStart').textContent.includes('手动')));
  el('btnStop').addEventListener('click', () => stopSession(true));
  el('btnFullscreen').addEventListener('click', async () => {
    try {
      if (document.fullscreenElement) {
        await document.exitFullscreen();
      } else {
        await el('stageWrap').requestFullscreen();
      }
    } catch (_e) {}
  });
  el('chkBgKeep').addEventListener('change', () => applyLiveBgKeep(el('chkBgKeep').checked));
  el('rngDuck').addEventListener('input', () => applyLiveDuck(el('rngDuck').value));
  el('rngVol').addEventListener('input', () => applyLiveVol(el('rngVol').value));
  el('chkSubs').addEventListener('change', () => applyLiveSubs(el('chkSubs').checked));
  el('selSink').addEventListener('change', () => applyDubSink(el('selSink').value));
  if (navigator.mediaDevices && navigator.mediaDevices.addEventListener) {
    navigator.mediaDevices.addEventListener('devicechange', () => {
      refreshSinkOptions();
      if (running && dubSinkPref === 'auto') applyDubSink('auto');
    });
  }

  chrome.runtime.onMessage.addListener((msg) => {
    if (!msg || msg.target !== 'player') return false;
    if (msg.action === 'stop') {
      stopSession(true);
    } else if (msg.action === 'set_duck') {
      applyLiveDuck(msg.duckDb);
    } else if (msg.action === 'set_volume') {
      applyLiveVol(msg.dubVolume);
    } else if (msg.action === 'set_bg_keep') {
      applyLiveBgKeep(msg.bgKeep);
    } else if (msg.action === 'set_subtitle') {
      applyLiveSubs(msg.enabled);
    }
    return false;
  });

  window.addEventListener('beforeunload', () => {
    if (running) stopSession(false);
  });

  (async () => {
    let stored = {};
    try {
      const res = await chrome.storage.local.get(LAUNCH_KEY);
      stored = res[LAUNCH_KEY] || {};
    } catch (_e) {}
    cfg = parseLaunchParams(stored);
    syncControlsFromCfg();
    refreshSinkOptions();

    if (cfg.mode === 'system') {
      setStatus('等待选择屏幕/窗口', '');
      el('btnStart').style.display = 'inline-block';
      setOverlay(
        true,
        '准备系统/窗口画面延迟对齐',
        `目标延迟 D = ${Number(cfg.bgDelaySec).toFixed(1)} s。点击下方按钮选择要观看的屏幕或窗口，并务必勾选「共享音频」。`,
        0,
        true
      );
      return;
    }

    if (cfg.auto && cfg.targetTabId != null) {
      await startSession(false);
    } else {
      setStatus('待命', '');
      el('btnStart').style.display = 'inline-block';
      setOverlay(
        true,
        '准备标签页画面延迟对齐',
        `目标延迟 D = ${Number(cfg.bgDelaySec).toFixed(1)} s。点击下方按钮开始捕获。`,
        0,
        true
      );
    }
  })();
})();
