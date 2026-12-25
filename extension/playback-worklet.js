/**
 * playback-worklet.js — Jitter-smoothed ring-buffered 24 kHz -> AudioContext-rate player
 * with adaptive tempo catch-up (1.00x–1.18x), silence pause compression (2.0x), and bounded
 * live buffer cap (8 s) so output lag never drifts past 20+ seconds.
 */
class LivPlaybackProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const opt = (options && options.processorOptions) || {};
    this.srcRate = opt.srcRate || 24000;
    this.realtime = opt.realtime !== false;
    this.catchup = opt.catchup !== undefined ? Boolean(opt.catchup) : this.realtime;
    this.baseStep = this.srcRate / sampleRate;
    this.step = this.baseStep;
    const maxMs = Number(opt.maxBufferMs) || (this.realtime ? 8000 : 30000);
    this.cap = Math.max(this.srcRate * 2, Math.round(this.srcRate * (maxMs / 1000)));
    this.prebufferSamples = Math.round(this.srcRate * ((Number(opt.prebufferMs) || 450) / 1000));
    this.recoverSamples = Math.round(this.srcRate * ((Number(opt.recoverMs) || 250) / 1000));
    this.fadeSamples = Math.max(1, Math.round(sampleRate * 0.015));
    this.ring = new Float32Array(this.cap);
    this.rPos = 0;
    this.wPos = 0;
    this.avail = 0;
    this.frac = 0;
    this.volume = 1.0;
    this.primed = false;
    this.wasPlaying = false;
    this.needFadeIn = false;
    this.fadeInIdx = 0;
    this.fadeOutRem = 0;
    this.lastOut = 0;
    this.flushing = false;
    this.curRate = 1.0;
    this.underruns = 0;
    this.droppedSamples = 0;
    this.statsCounter = 0;
    this.statsInterval = Math.max(128, Math.round(sampleRate * 1.0));

    this.port.onmessage = (ev) => {
      const d = ev.data || {};
      if (d.cmd === 'clear') {
        this.rPos = 0;
        this.wPos = 0;
        this.avail = 0;
        this.frac = 0;
        this.primed = false;
        this.wasPlaying = false;
        this.needFadeIn = false;
        this.fadeInIdx = 0;
        this.fadeOutRem = 0;
        this.lastOut = 0;
        this.flushing = false;
        this.curRate = 1.0;
        this.underruns = 0;
        this.droppedSamples = 0;
        this.statsCounter = 0;
      } else if (d.cmd === 'flush') {
        this.flushing = true;
      } else if (d.cmd === 'volume') {
        this.volume = Math.max(0, Math.min(2, Number(d.volume) || 0));
      } else if (d.pcm) {
        this.flushing = false;
        const nSamples = Math.floor(d.pcm.byteLength / 2);
        const i16 = new Int16Array(d.pcm, 0, nSamples);
        let overflowed = false;
        for (let i = 0; i < i16.length; i++) {
          if (this.avail >= this.cap) {
            this.rPos = (this.rPos + 1) % this.cap;
            this.avail -= 1;
            this.droppedSamples += 1;
            overflowed = true;
          }
          this.ring[this.wPos] = i16[i] / 32768.0;
          this.wPos = (this.wPos + 1) % this.cap;
          this.avail += 1;
        }
        if (overflowed && this.primed) {
          this.needFadeIn = true;
          this.fadeInIdx = 0;
        }
      }
    };
  }

  process(_inputs, outputs) {
    const out = outputs[0];
    if (!out || !out.length) return true;
    const ch0 = out[0];
    const target = this.wasPlaying ? this.recoverSamples : this.prebufferSamples;

    const bufSec = this.avail / this.srcRate;
    let targetRate = 1.0;
    if (this.catchup && !this.flushing && bufSec > 2.0) {
      if (bufSec <= 5.0) {
        targetRate = 1.0 + 0.12 * ((bufSec - 2.0) / 3.0);
      } else {
        targetRate = Math.min(1.18, 1.12 + 0.06 * ((bufSec - 5.0) / 3.0));
      }
    }
    this.curRate += (targetRate - this.curRate) * 0.08;
    if (!this.catchup || (targetRate === 1.0 && Math.abs(this.curRate - 1.0) < 0.002)) {
      this.curRate = 1.0;
    }

    let effRate = this.curRate;
    if (this.primed && this.catchup && !this.flushing && bufSec > 2.5 && this.avail >= 240) {
      let maxAbs = 0;
      const checkLen = Math.min(160, this.avail);
      for (let k = 0; k < checkLen; k++) {
        const a = Math.abs(this.ring[(this.rPos + k) % this.cap]);
        if (a > maxAbs) maxAbs = a;
      }
      if (maxAbs < 0.008) {
        effRate = Math.max(this.curRate, 2.0);
      }
    }
    const step = this.baseStep * effRate;
    this.step = step;

    for (let i = 0; i < ch0.length; i++) {
      if (!this.primed) {
        if (this.avail >= target || (this.flushing && this.avail >= 2)) {
          this.primed = true;
          this.wasPlaying = true;
          this.needFadeIn = true;
          this.fadeInIdx = 0;
          this.fadeOutRem = 0;
        } else if (this.fadeOutRem > 0) {
          const g = this.fadeOutRem / this.fadeSamples;
          ch0[i] = this.lastOut * g;
          this.fadeOutRem -= 1;
          if (this.fadeOutRem === 0) this.lastOut = 0;
          continue;
        } else {
          ch0[i] = 0;
          this.lastOut = 0;
          continue;
        }
      }

      if (this.avail >= 2) {
        const s0 = this.ring[this.rPos];
        const s1 = this.ring[(this.rPos + 1) % this.cap];
        let v = (s0 + (s1 - s0) * this.frac) * this.volume;
        if (this.needFadeIn) {
          const g = Math.min(1, this.fadeInIdx / this.fadeSamples);
          v *= g;
          this.fadeInIdx += 1;
          if (this.fadeInIdx >= this.fadeSamples) {
            this.needFadeIn = false;
            this.fadeInIdx = 0;
          }
        }
        v = Math.max(-1, Math.min(1, v));
        ch0[i] = v;
        this.lastOut = v;
        this.frac += step;
        while (this.frac >= 1.0 && this.avail > 0) {
          this.frac -= 1.0;
          this.rPos = (this.rPos + 1) % this.cap;
          this.avail -= 1;
        }
      } else {
        this.primed = false;
        this.underruns += 1;
        this.needFadeIn = false;
        this.fadeInIdx = 0;
        this.frac = 0;
        this.fadeOutRem = this.fadeSamples;
        const g = this.fadeOutRem / this.fadeSamples;
        ch0[i] = this.lastOut * g;
        this.fadeOutRem -= 1;
        if (this.fadeOutRem === 0) this.lastOut = 0;
      }
    }
    for (let c = 1; c < out.length; c++) {
      out[c].set(ch0);
    }

    this.statsCounter += ch0.length;
    if (this.statsCounter >= this.statsInterval) {
      this.statsCounter = 0;
      this.port.postMessage({
        event: 'stats',
        bufMs: Math.round((this.avail / this.srcRate) * 1000),
        rate: Math.round(this.curRate * 100) / 100,
        underruns: this.underruns,
        droppedMs: Math.round((this.droppedSamples / this.srcRate) * 1000),
      });
    }
    return true;
  }
}

registerProcessor('liv-playback-processor', LivPlaybackProcessor);
