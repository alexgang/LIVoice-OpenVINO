/**
 * video-delay.js — WebCodecs delayed video pipeline & subtitle delay queue
 * for LIVoice-Simul v1.3.0.
 *
 * Aligns video frames and subtitle deltas onto the exact same AudioContext clock:
 *   targetSec = t0 + sourceTimestampSec + delaySec
 *
 * Incorporates Machine A (Intel Core Ultra Panther Lake + Edge 156) findings:
 *   - VP8 (no-preference / SW) first: H.264 unsupported; VP9/AV1 fail at flush;
 *     avoiding HW encode keeps Intel iGPU (GPU.0) headroom for Talker/Flow.
 *   - Pre-scale rate limit (15 fps) & backpressure (encodeQueueSize > 4) BEFORE
 *     drawImage to prevent encoder backlog and wasted full-frame scaling.
 *   - Single reusable OffscreenCanvas; strict VideoFrame.close() in try/finally.
 *   - Keyframe-safe ring buffer overflow trimming and decoder error recovery.
 *   - Anti-avalanche draw pump: draws at most 1 (latest due) frame per tick.
 *
 * UMD: exposes `self.LivVideoDelay` in browser and `module.exports` in Node.js.
 */
(function (root, factory) {
  const api = factory();
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
  if (root) {
    root.LivVideoDelay = api;
  }
})(typeof self !== 'undefined' ? self : this, function () {
  const CODEC_CANDIDATES = [
    { codec: 'vp8', hw: 'no-preference', label: 'VP8' },
    { codec: 'vp8', hw: 'prefer-software', label: 'VP8(sw)' },
    { codec: 'vp8', hw: 'prefer-hardware', label: 'VP8(hw)' },
    { codec: 'vp09.00.10.08', hw: 'no-preference', label: 'VP9' },
    { codec: 'av01.0.04M.08', hw: 'no-preference', label: 'AV1' },
    { codec: 'avc1.42E01E', hw: 'no-preference', label: 'H.264' },
  ];

  const DEFAULT_ENCODE_FPS = 15;
  const DEFAULT_MAX_WIDTH = 1280;
  const DEFAULT_MAX_HEIGHT = 720;
  const DEFAULT_BITRATE = 2_500_000;
  const ENCODE_QUEUE_MAX = 4;
  const DECODE_LEAD_SEC = 0.08;
  const PENDING_DRAW_CAP = 60;
  const STALE_DRAW_SEC = 1.0;

  function safeClose(obj) {
    if (!obj) return;
    try { obj.close(); } catch (_e) {}
  }

  function computeTargetDimensions(srcW, srcH, maxW = DEFAULT_MAX_WIDTH, maxH = DEFAULT_MAX_HEIGHT) {
    const sw = (Number.isFinite(Number(srcW)) && Number(srcW) > 0) ? Number(srcW) : DEFAULT_MAX_WIDTH;
    const sh = (Number.isFinite(Number(srcH)) && Number(srcH) > 0) ? Number(srcH) : DEFAULT_MAX_HEIGHT;
    const mw = (Number.isFinite(Number(maxW)) && Number(maxW) > 0) ? Number(maxW) : DEFAULT_MAX_WIDTH;
    const mh = (Number.isFinite(Number(maxH)) && Number(maxH) > 0) ? Number(maxH) : DEFAULT_MAX_HEIGHT;
    let w = sw;
    let h = sh;
    if (w > mw || h > mh) {
      const scale = Math.min(mw / w, mh / h);
      w *= scale;
      h *= scale;
    }
    const width = Math.max(2, Math.floor(w) & ~1);
    const height = Math.max(2, Math.floor(h) & ~1);
    return { width, height };
  }

  function computeEncCap(delaySec, encodeFps = DEFAULT_ENCODE_FPS) {
    const d = (Number.isFinite(Number(delaySec)) && Number(delaySec) > 0) ? Number(delaySec) : 12;
    const fps = Math.max(5, Math.min(30, Number(encodeFps) || DEFAULT_ENCODE_FPS));
    return Math.max(300, Math.ceil((d + 10) * fps * 1.5));
  }

  class VideoDelayPipeline {
    constructor(opts) {
      const o = opts || {};
      this.delaySec = (Number.isFinite(Number(o.delaySec)) && Number(o.delaySec) > 0)
        ? Number(o.delaySec) : 12.0;
      this.t0 = Number.isFinite(Number(o.t0)) ? Number(o.t0) : 0.0;
      this.encodeFps = Math.max(5, Math.min(30, Number(o.encodeFps) || DEFAULT_ENCODE_FPS));
      this.maxWidth = Number(o.maxWidth) || DEFAULT_MAX_WIDTH;
      this.maxHeight = Number(o.maxHeight) || DEFAULT_MAX_HEIGHT;
      this.bitrate = Number(o.bitrate) || DEFAULT_BITRATE;
      this.encodeQueueMax = Number.isFinite(Number(o.encodeQueueMax))
        ? Number(o.encodeQueueMax) : ENCODE_QUEUE_MAX;
      this.decodeLeadSec = Number.isFinite(Number(o.decodeLeadSec))
        ? Number(o.decodeLeadSec) : DECODE_LEAD_SEC;
      this.pendingDrawCap = Number.isFinite(Number(o.pendingDrawCap))
        ? Number(o.pendingDrawCap) : PENDING_DRAW_CAP;
      this.staleDrawSec = Number.isFinite(Number(o.staleDrawSec))
        ? Number(o.staleDrawSec) : STALE_DRAW_SEC;

      this.VideoEncoderCtor = o.VideoEncoderCtor || (typeof VideoEncoder !== 'undefined' ? VideoEncoder : null);
      this.VideoDecoderCtor = o.VideoDecoderCtor || (typeof VideoDecoder !== 'undefined' ? VideoDecoder : null);
      this.VideoFrameCtor = o.VideoFrameCtor || (typeof VideoFrame !== 'undefined' ? VideoFrame : null);
      this.createEncCanvas = o.createEncCanvas || ((w, h) => new OffscreenCanvas(w, h));
      this.onDraw = typeof o.onDraw === 'function' ? o.onDraw : (() => {});
      this.onResize = typeof o.onResize === 'function' ? o.onResize : (() => {});
      this.onCodecSelected = typeof o.onCodecSelected === 'function' ? o.onCodecSelected : (() => {});
      this.onError = typeof o.onError === 'function' ? o.onError : (() => {});

      this.encQueue = [];
      this.pendingDraws = [];
      this.encCap = computeEncCap(this.delaySec, this.encodeFps);
      this.keyframeInterval = Math.max(15, Math.round(this.encodeFps * 2));
      this.encoder = null;
      this.decoder = null;
      this.decoderCfg = null;
      this.decoderNeedsKeyFrame = true;
      this.failedCodecs = new Set();
      this.encCanvas = null;
      this.encCtx = null;
      this.encSize = null;
      this.resized = false;
      this.lastEncTsUs = -Infinity;
      this.encodeSubmittedCount = 0;
      this.startedAtSec = null;
      this.stopped = false;
      this.initPromise = null;

      this.stats = {
        codec: null,
        hw: null,
        label: null,
        width: 0,
        height: 0,
        encoded: 0,
        decoded: 0,
        drawn: 0,
        dropped: 0,
        encodeSkipped: 0,
        backlogSkipped: 0,
        drawDropped: 0,
        decoderErrors: 0,
        renderSkewMs: null,
        lastError: '',
      };
    }

    setOrigin(t0, delaySec) {
      if (Number.isFinite(Number(t0))) this.t0 = Number(t0);
      if (delaySec !== undefined && Number.isFinite(Number(delaySec)) && Number(delaySec) > 0) {
        this.delaySec = Number(delaySec);
        this.encCap = computeEncCap(this.delaySec, this.encodeFps);
      }
    }

    async initCodecs(srcW, srcH) {
      if (this.stopped) return null;
      if (!this.VideoEncoderCtor || !this.VideoDecoderCtor || !this.VideoFrameCtor) {
        const err = new Error('当前浏览器不支持 WebCodecs API');
        this.stats.lastError = err.message;
        this.onError(err);
        throw err;
      }
      if (!this.encSize) {
        this.encSize = computeTargetDimensions(srcW, srcH, this.maxWidth, this.maxHeight);
      }
      if (!this.resized) {
        this.resized = true;
        this.onResize(this.encSize.width, this.encSize.height);
      }

      for (const c of CODEC_CANDIDATES) {
        if (this.stopped) return null;
        const key = `${c.codec}|${c.hw}`;
        if (this.failedCodecs.has(key)) continue;
        const cfg = {
          codec: c.codec,
          width: this.encSize.width,
          height: this.encSize.height,
          bitrate: this.bitrate,
          framerate: this.encodeFps,
          hardwareAcceleration: c.hw,
        };
        try {
          const sup = await this.VideoEncoderCtor.isConfigSupported(cfg);
          if (!sup || !sup.supported) continue;
          const enc = new this.VideoEncoderCtor({
            output: (chunk, meta) => this._onEncodedChunk(chunk, meta),
            error: (e) => this._onEncoderError(c, enc, e),
          });
          enc.configure(cfg);
          this.encoder = enc;
          this.encodeSubmittedCount = 0;
          this.lastEncTsUs = -Infinity;
          this.stats.codec = c.codec;
          this.stats.hw = c.hw;
          this.stats.label = c.label;
          this.stats.width = this.encSize.width;
          this.stats.height = this.encSize.height;
          this.onCodecSelected({
            codec: c.codec,
            hw: c.hw,
            label: c.label,
            width: this.encSize.width,
            height: this.encSize.height,
          });
          return c.codec;
        } catch (e) {
          this.failedCodecs.add(key);
          this.stats.lastError = String((e && e.message) || e);
        }
      }
      const err = new Error('无可用 WebCodecs 视频编码器');
      this.stats.lastError = err.message;
      this.onError(err);
      throw err;
    }

    _onEncoderError(cand, encObj, err) {
      this.stats.lastError = String((err && err.message) || err);
      this.failedCodecs.add(`${cand.codec}|${cand.hw}`);
      if (this.encoder === encObj && this.stats.encoded === 0 && !this.stopped) {
        safeClose(encObj);
        this.encoder = null;
      }
      this.onError(err);
    }

    _onEncodedChunk(chunk, meta) {
      if (this.stopped || !chunk) return;
      this.stats.encoded += 1;
      if (meta && meta.decoderConfig) {
        this.decoderCfg = meta.decoderConfig;
        try { this._ensureDecoder(); } catch (_e) {}
      }
      const isKey = chunk.type === 'key';
      this.encQueue.push({ chunk, tsUs: chunk.timestamp, isKey });
      if (this.encQueue.length > this.encCap) {
        const excess = this.encQueue.length - this.encCap;
        let cut = -1;
        for (let k = excess; k < this.encQueue.length; k++) {
          if (this.encQueue[k].isKey) {
            cut = k;
            break;
          }
        }
        if (cut > 0) {
          this.encQueue.splice(0, cut);
          this.stats.dropped += cut;
        } else {
          let lastKey = -1;
          for (let k = this.encQueue.length - 1; k >= 0; k--) {
            if (this.encQueue[k].isKey) {
              lastKey = k;
              break;
            }
          }
          if (lastKey > 0) {
            this.encQueue.splice(0, lastKey);
            this.stats.dropped += lastKey;
          } else if (lastKey === -1) {
            this.stats.dropped += this.encQueue.length;
            this.encQueue.length = 0;
            this.decoderNeedsKeyFrame = true;
          }
        }
      }
    }

    _ensureDecoder() {
      if (this.stopped || !this.decoderCfg || !this.VideoDecoderCtor) return;
      if (this.decoder && this.decoder.state === 'configured') return;
      const dec = new this.VideoDecoderCtor({
        output: (frame) => this._onDecodedFrame(frame),
        error: (e) => this._onDecoderError(e),
      });
      dec.configure(this.decoderCfg);
      this.decoder = dec;
      this.decoderNeedsKeyFrame = true;
    }

    _onDecoderError(err) {
      this.stats.decoderErrors += 1;
      this.stats.lastError = String((err && err.message) || err);
      safeClose(this.decoder);
      this.decoder = null;
      this.decoderNeedsKeyFrame = true;
      this.onError(err);
    }

    async onInputFrame(frame, nowSec) {
      if (!frame) return;
      try {
        if (this.stopped) return;
        const tNow = Number.isFinite(Number(nowSec)) ? Number(nowSec) : this.t0;
        if (this.startedAtSec === null) {
          this.startedAtSec = tNow;
        }

        if (!this.encoder) {
          if (this.initPromise) {
            this.stats.encodeSkipped += 1;
            return;
          }
          const w = frame.displayWidth || frame.codedWidth || this.maxWidth;
          const h = frame.displayHeight || frame.codedHeight || this.maxHeight;
          this.initPromise = this.initCodecs(w, h);
          try {
            await this.initPromise;
          } finally {
            this.initPromise = null;
          }
          if (this.stopped || !this.encoder) return;
        }

        const tsUs = Math.max(0, Math.round((tNow - this.t0) * 1e6));
        const minIntervalUs = 1e6 / this.encodeFps;
        const encReady = this.encoder && this.encoder.state === 'configured';
        const backlogged = encReady && (Number(this.encoder.encodeQueueSize) || 0) > this.encodeQueueMax;
        if (!encReady || backlogged || (tsUs - this.lastEncTsUs < minIntervalUs)) {
          this.stats.encodeSkipped += 1;
          if (backlogged) this.stats.backlogSkipped += 1;
          return;
        }

        if (!this.encCanvas) {
          this.encCanvas = this.createEncCanvas(this.encSize.width, this.encSize.height);
          this.encCtx = this.encCanvas.getContext('2d', { alpha: false });
        }
        this.encCtx.drawImage(frame, 0, 0, this.encSize.width, this.encSize.height);

        const outFrame = new this.VideoFrameCtor(this.encCanvas, {
          timestamp: tsUs,
          duration: Math.round(1e6 / this.encodeFps),
        });
        try {
          const keyFrame = (this.stats.encoded === 0) || (this.encodeSubmittedCount % this.keyframeInterval === 0);
          this.encoder.encode(outFrame, { keyFrame });
          this.encodeSubmittedCount += 1;
          this.lastEncTsUs = tsUs;
        } catch (e) {
          this.stats.lastError = String((e && e.message) || e);
          this.onError(e);
        } finally {
          safeClose(outFrame);
        }
      } finally {
        safeClose(frame);
      }
    }

    _onDecodedFrame(frame) {
      if (!frame) return;
      if (this.stopped) {
        safeClose(frame);
        return;
      }
      this.stats.decoded += 1;
      const targetSec = this.t0 + (Number(frame.timestamp || 0) / 1e6) + this.delaySec;
      this.pendingDraws.push({ frame, targetSec });
      while (this.pendingDraws.length > this.pendingDrawCap) {
        const old = this.pendingDraws.shift();
        safeClose(old && old.frame);
        this.stats.drawDropped += 1;
      }
    }

    pumpDecoder(nowSec) {
      if (this.stopped) return;
      if (!this.decoder || this.decoder.state !== 'configured') {
        try { this._ensureDecoder(); } catch (_e) { return; }
        if (!this.decoder || this.decoder.state !== 'configured') return;
      }
      const now = Number.isFinite(Number(nowSec)) ? Number(nowSec) : this.t0;
      while (this.encQueue.length) {
        const head = this.encQueue[0];
        const targetSec = this.t0 + (head.tsUs / 1e6) + this.delaySec;
        if (now + this.decodeLeadSec < targetSec) break;
        this.encQueue.shift();
        if (this.decoderNeedsKeyFrame) {
          if (!head.isKey) {
            this.stats.dropped += 1;
            continue;
          }
          this.decoderNeedsKeyFrame = false;
        }
        try {
          this.decoder.decode(head.chunk);
        } catch (e) {
          this._onDecoderError(e);
          break;
        }
      }
    }

    pumpDraws(nowSec) {
      if (this.stopped || !this.pendingDraws.length) return 0;
      const now = Number.isFinite(Number(nowSec)) ? Number(nowSec) : this.t0;
      let dueCount = 0;
      while (dueCount < this.pendingDraws.length && this.pendingDraws[dueCount].targetSec <= now) {
        dueCount += 1;
      }
      if (dueCount === 0) return 0;

      // Anti-avalanche: discard earlier due frames, keep only the newest due frame
      const skipped = dueCount - 1;
      for (let i = 0; i < skipped; i++) {
        const old = this.pendingDraws.shift();
        safeClose(old && old.frame);
        this.stats.drawDropped += 1;
      }
      const chosen = this.pendingDraws.shift();
      if (now - chosen.targetSec > this.staleDrawSec && this.pendingDraws.length > 0) {
        safeClose(chosen.frame);
        this.stats.drawDropped += 1;
        return 0;
      }
      const skewMs = Math.round((now - chosen.targetSec) * 1000);
      try {
        this.onDraw(chosen.frame, { targetSec: chosen.targetSec, renderSkewMs: skewMs });
      } finally {
        safeClose(chosen.frame);
      }
      this.stats.drawn += 1;
      this.stats.renderSkewMs = skewMs;
      return 1;
    }

    getStats(nowSec) {
      const now = Number.isFinite(Number(nowSec)) ? Number(nowSec) : this.t0;
      const elapsed = this.startedAtSec !== null ? Math.max(0, now - this.startedAtSec) : 0;
      const bufferFillRatio = this.delaySec > 0 ? Math.min(1, elapsed / this.delaySec) : 1;
      const remainingBufferSec = this.stats.drawn > 0 ? 0 : Math.max(0, this.delaySec - elapsed);
      return {
        ...this.stats,
        queued: this.encQueue.length,
        pendingDraws: this.pendingDraws.length,
        encCap: this.encCap,
        delaySec: this.delaySec,
        encodeFps: this.encodeFps,
        bufferFillRatio,
        remainingBufferSec,
      };
    }

    stop() {
      this.stopped = true;
      while (this.pendingDraws.length) {
        const item = this.pendingDraws.shift();
        safeClose(item && item.frame);
      }
      this.encQueue.length = 0;
      safeClose(this.encoder);
      safeClose(this.decoder);
      this.encoder = null;
      this.decoder = null;
      this.encCanvas = null;
      this.encCtx = null;
    }
  }

  class SubtitleDelayQueue {
    constructor(t0 = 0, delaySec = 12.0, maxLen = 280) {
      this.t0 = Number.isFinite(Number(t0)) ? Number(t0) : 0.0;
      this.delaySec = Number.isFinite(Number(delaySec)) ? Number(delaySec) : 12.0;
      this.maxLen = Math.max(40, Number(maxLen) || 280);
      this.queue = [];
      this.visibleText = '';
    }

    setOrigin(t0, delaySec) {
      if (Number.isFinite(Number(t0))) this.t0 = Number(t0);
      if (delaySec !== undefined && Number.isFinite(Number(delaySec))) this.delaySec = Number(delaySec);
    }

    push(text, tStartSec, nowSec) {
      if (!text) return;
      const s = String(text);
      const hasTs = tStartSec !== undefined && tStartSec !== null && Number.isFinite(Number(tStartSec));
      const targetSec = hasTs
        ? (this.t0 + Number(tStartSec) + this.delaySec)
        : (Number.isFinite(Number(nowSec)) ? Number(nowSec) : this.t0);
      const item = { text: s, targetSec };
      let idx = this.queue.length;
      while (idx > 0 && this.queue[idx - 1].targetSec > targetSec) {
        idx -= 1;
      }
      this.queue.splice(idx, 0, item);
    }

    drainDue(nowSec) {
      const now = Number.isFinite(Number(nowSec)) ? Number(nowSec) : this.t0;
      let added = '';
      while (this.queue.length && this.queue[0].targetSec <= now) {
        added += this.queue.shift().text;
      }
      if (added) {
        this.visibleText += added;
        if (this.visibleText.length > this.maxLen) {
          this.visibleText = this.visibleText.slice(-this.maxLen);
        }
      }
      return {
        changed: added.length > 0,
        added,
        text: this.visibleText,
        pending: this.queue.length,
      };
    }

    clear() {
      this.queue.length = 0;
      this.visibleText = '';
    }
  }

  return {
    CODEC_CANDIDATES,
    DEFAULT_ENCODE_FPS,
    DEFAULT_MAX_WIDTH,
    DEFAULT_MAX_HEIGHT,
    DEFAULT_BITRATE,
    ENCODE_QUEUE_MAX,
    DECODE_LEAD_SEC,
    PENDING_DRAW_CAP,
    STALE_DRAW_SEC,
    computeTargetDimensions,
    computeEncCap,
    VideoDelayPipeline,
    SubtitleDelayQueue,
  };
});
