/**
 * bg-scheduler.js — Binary protocol helpers (0x03/0x04/0x05) and timestamp-aligned
 * BGM + dubbing Web Audio scheduler for LIVoice-Simul v1.2.0.
 * Works both in browser contexts (global `self.LivBgAudio`) and Node.js (`module.exports`).
 */
(function (root, factory) {
  const api = factory();
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
  if (root) {
    root.LivBgAudio = api;
  }
})(typeof self !== 'undefined' ? self : this, function () {
  const PROTO_BG_IN = 0x03;
  const PROTO_BG_OUT = 0x04;
  const PROTO_DUB_OUT = 0x05;
  const BG_IN_HDR = 16;
  const BG_OUT_HDR = 16;
  const DUB_OUT_HDR = 24;

  function dbToGain(db) {
    const v = Number(db);
    if (!Number.isFinite(v)) return 1.0;
    if (v <= -55) return 0.0;
    return Math.pow(10, v / 20);
  }

  /** Pack 48 kHz stereo uplink frame (0x03): <B3xQHBB + interleaved int16 LE PCM */
  function packBgInPacket(sampleIndexBg, sampleRate, channels, pcmBuffer) {
    const pcmBytes = pcmBuffer instanceof Uint8Array
      ? pcmBuffer
      : new Uint8Array(pcmBuffer);
    const out = new Uint8Array(BG_IN_HDR + pcmBytes.length);
    const dv = new DataView(out.buffer);
    const idx = Math.max(0, Math.floor(Number(sampleIndexBg) || 0));
    const lo = idx >>> 0;
    const hi = Math.floor(idx / 4294967296) >>> 0;
    dv.setUint8(0, PROTO_BG_IN);
    dv.setUint32(4, lo, true);
    dv.setUint32(8, hi, true);
    dv.setUint16(12, Number(sampleRate) || 48000, true);
    dv.setUint8(14, Number(channels) || 2);
    dv.setUint8(15, 0);
    out.set(pcmBytes, BG_IN_HDR);
    return out.buffer;
  }

  /** Unpack separated BGM block (0x04): <B3xdHH + interleaved int16 LE PCM */
  function unpackBgOutPacket(arrayBuffer) {
    const view = new Uint8Array(arrayBuffer);
    if (view.byteLength < BG_OUT_HDR || view[0] !== PROTO_BG_OUT) {
      throw new Error('invalid PROTO_BG_OUT packet');
    }
    const dv = new DataView(arrayBuffer, 0, BG_OUT_HDR);
    const tStart = dv.getFloat64(4, true);
    const sampleRate = dv.getUint16(12, true) || 48000;
    const channels = dv.getUint16(14, true) || 2;
    const pcmLen = view.byteLength - BG_OUT_HDR;
    const pcmCopy = arrayBuffer.slice(BG_OUT_HDR, BG_OUT_HDR + Math.floor(pcmLen / 2) * 2);
    return { tStart, sampleRate, channels, pcmI16: new Int16Array(pcmCopy) };
  }

  /** Unpack stamped 24 kHz mono dubbing block (0x05): <B3xdII4x + int16 LE PCM */
  function unpackDubOutPacket(arrayBuffer) {
    const view = new Uint8Array(arrayBuffer);
    if (view.byteLength < DUB_OUT_HDR || view[0] !== PROTO_DUB_OUT) {
      throw new Error('invalid PROTO_DUB_OUT packet');
    }
    const dv = new DataView(arrayBuffer, 0, DUB_OUT_HDR);
    const tStart = dv.getFloat64(4, true);
    const writeId = dv.getUint32(12, true);
    const subIdx = dv.getUint32(16, true);
    const pcmLen = view.byteLength - DUB_OUT_HDR;
    const pcmCopy = arrayBuffer.slice(DUB_OUT_HDR, DUB_OUT_HDR + Math.floor(pcmLen / 2) * 2);
    return { tStart, writeId, subIdx, pcmI16: new Int16Array(pcmCopy) };
  }

  class BgAudioScheduler {
    constructor(audioCtx, opts) {
      const o = opts || {};
      this.ctx = audioCtx;
      this.delaySec = Number(o.delaySec) || 12.0;
      this.bgDuckDb = Number.isFinite(Number(o.bgDuckDb)) ? Number(o.bgDuckDb) : -4.0;
      this.origMixGain = o.origMixGain || null;
      this.bgDuckGain = o.bgDuckGain || null;
      this.bgGateGain = o.bgGateGain || null;
      this.dubDestNode = o.dubDestNode || null;
      this.t0 = o.t0 !== undefined ? Number(o.t0) : audioCtx.currentTime;
      this.bgSources = new Set();
      this.dubSources = new Set();
      this.bgCoveredUntil = 0;
      this.bgDuckUntil = 0;
      this.dubCursor = 0;
      this.lastWriteId = -1;
      this.lastRate = 1.0;
      this.bgActive = o.bgActive !== undefined ? Boolean(o.bgActive) : true;
      this.stats = {
        bgBlocks: 0,
        bgLate: 0,
        bgDropped: 0,
        dubBlocks: 0,
        dubLagMs: 0,
        dubSyncMs: null,
        dubRate: 1.0,
        reason: '',
      };
    }

    setOrigin(t0) {
      this.t0 = Number(t0);
    }

    bgCover(start, end) {
      if (!this.origMixGain || !this.bgGateGain) return;
      const now = this.ctx.currentTime;
      const og = this.origMixGain.gain;
      const bg = this.bgGateGain.gain;
      const X = 0.012;
      if (this.bgCoveredUntil > now && start <= this.bgCoveredUntil + 0.002) {
        const t = Math.max(now, this.bgCoveredUntil - X - 0.001);
        og.cancelScheduledValues(t);
        bg.cancelScheduledValues(t);
        og.setValueAtTime(0, t);
        bg.setValueAtTime(1, t);
      } else {
        const t = Math.max(now, start - X);
        og.cancelScheduledValues(t);
        bg.cancelScheduledValues(t);
        og.setValueAtTime(1, t);
        bg.setValueAtTime(0, t);
        og.linearRampToValueAtTime(0, t + X);
        bg.linearRampToValueAtTime(1, t + X);
      }
      const t2 = Math.max(now, end - X);
      og.setValueAtTime(0, t2);
      bg.setValueAtTime(1, t2);
      og.linearRampToValueAtTime(1, end);
      bg.linearRampToValueAtTime(0, end);
      this.bgCoveredUntil = end;
    }

    bgDuckDub(when, dur) {
      if (!this.bgDuckGain) return;
      const g = this.bgDuckGain.gain;
      const now = this.ctx.currentTime;
      const a = Math.max(now, when - 0.08);
      const b = when + dur + 0.05;
      if (a <= this.bgDuckUntil && this.bgDuckUntil > now) {
        g.cancelScheduledValues(Math.max(now, this.bgDuckUntil - 0.0001));
      } else {
        g.setTargetAtTime(dbToGain(this.bgDuckDb), a, 0.03);
      }
      g.setTargetAtTime(1, b, 0.1);
      this.bgDuckUntil = Math.max(this.bgDuckUntil, b);
    }

    scheduleBg(pkt) {
      if (!this.bgActive || !this.bgDuckGain || !pkt || !pkt.pcmI16 || !pkt.pcmI16.length) return false;
      const sr = Number(pkt.sampleRate) || 48000;
      const ch = Math.max(1, Number(pkt.channels) || 2);
      const frames = Math.floor(pkt.pcmI16.length / ch);
      if (frames <= 0) return false;

      const buf = this.ctx.createBuffer(ch, frames, sr);
      for (let c = 0; c < ch; c++) {
        const d = buf.getChannelData(c);
        for (let i = 0; i < frames; i++) {
          d[i] = pkt.pcmI16[i * ch + c] / 32768.0;
        }
      }
      const when = this.t0 + Number(pkt.tStart || 0) + this.delaySec;
      const end = when + buf.duration;
      const now = this.ctx.currentTime;
      this.stats.bgBlocks += 1;

      let start = when;
      let offset = 0;
      if (when < now + 0.03) {
        if (end <= now + 0.05) {
          this.stats.bgDropped += 1;
          return false;
        }
        offset = now + 0.03 - when;
        start = now + 0.03;
        this.stats.bgLate += 1;
      }

      const src = this.ctx.createBufferSource();
      src.buffer = buf;
      src.connect(this.bgDuckGain);
      src.onended = () => { this.bgSources.delete(src); };
      this.bgSources.add(src);
      src.start(start, offset);
      this.bgCover(start, end);
      return true;
    }

    scheduleDub(pkt) {
      if (!this.dubDestNode || !pkt || !pkt.pcmI16 || !pkt.pcmI16.length) return false;
      const sr = 24000;
      const frames = pkt.pcmI16.length;
      const buf = this.ctx.createBuffer(1, frames, sr);
      const d = buf.getChannelData(0);
      for (let i = 0; i < frames; i++) {
        d[i] = pkt.pcmI16[i] / 32768.0;
      }
      const now = this.ctx.currentTime;
      let when;
      let rate = 1.0;
      if (pkt.subIdx === 0 || pkt.writeId !== this.lastWriteId) {
        const want = this.t0 + Number(pkt.tStart || 0) + this.delaySec;
        when = Math.max(now + 0.03, want, this.dubCursor);
        const lag = when - want;
        this.stats.dubLagMs = Math.round(lag * 1000);
        this.stats.dubSyncMs = Math.round((when - want) * 1000);
        if (lag > 2.0) {
          rate = Math.min(1.18, 1.0 + 0.04 * (lag - 1.0));
        }
        this.stats.dubRate = Number(rate.toFixed(2));
        this.lastRate = rate;
        this.lastWriteId = pkt.writeId;
      } else {
        when = Math.max(now + 0.02, this.dubCursor);
        rate = this.lastRate;
      }
      const dur = buf.duration / rate;
      const src = this.ctx.createBufferSource();
      src.buffer = buf;
      if (src.playbackRate) {
        src.playbackRate.value = rate;
      }
      src.connect(this.dubDestNode);
      src.onended = () => { this.dubSources.delete(src); };
      this.dubSources.add(src);
      src.start(when);
      this.dubCursor = when + dur;
      this.stats.dubBlocks += 1;
      this.bgDuckDub(when, dur);
      return true;
    }

    stopAllBg(reason) {
      this.bgActive = false;
      for (const s of this.bgSources) {
        try { s.stop(); } catch (_e) {}
      }
      this.bgSources.clear();
      if (this.origMixGain && this.bgGateGain) {
        const t = this.ctx.currentTime;
        const og = this.origMixGain.gain;
        const bg = this.bgGateGain.gain;
        og.cancelScheduledValues(t);
        bg.cancelScheduledValues(t);
        og.setValueAtTime(og.value, t);
        og.linearRampToValueAtTime(1, t + 0.02);
        bg.setValueAtTime(bg.value, t);
        bg.linearRampToValueAtTime(0, t + 0.02);
      }
      this.bgCoveredUntil = 0;
      if (reason) this.stats.reason = String(reason);
    }

    setBgActive(on) {
      if (on) {
        this.bgActive = true;
        this.stats.reason = '';
      } else {
        this.stopAllBg('off');
      }
    }

    stopAll() {
      this.stopAllBg('');
      for (const s of this.dubSources) {
        try { s.stop(); } catch (_e) {}
      }
      this.dubSources.clear();
      this.dubCursor = 0;
    }

    getStats() {
      return { ...this.stats };
    }
  }

  return {
    PROTO_BG_IN,
    PROTO_BG_OUT,
    PROTO_DUB_OUT,
    BG_IN_HDR,
    BG_OUT_HDR,
    DUB_OUT_HDR,
    dbToGain,
    packBgInPacket,
    unpackBgOutPacket,
    unpackDubOutPacket,
    BgAudioScheduler,
  };
});
