/**
 * playback-worklet.js — Ring-buffered streaming 24 kHz -> AudioContext-rate player.
 */
class LivPlaybackProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const opt = (options && options.processorOptions) || {};
    this.srcRate = opt.srcRate || 24000;
    this.step = this.srcRate / sampleRate;
    this.cap = 24000 * 30; // 30 s ring buffer
    this.ring = new Float32Array(this.cap);
    this.rPos = 0;
    this.wPos = 0;
    this.avail = 0;
    this.frac = 0;
    this.volume = 1.0;

    this.port.onmessage = (ev) => {
      const d = ev.data || {};
      if (d.cmd === 'clear') {
        this.rPos = 0;
        this.wPos = 0;
        this.avail = 0;
        this.frac = 0;
      } else if (d.cmd === 'volume') {
        this.volume = Math.max(0, Math.min(2, Number(d.volume) || 0));
      } else if (d.pcm) {
        const i16 = new Int16Array(d.pcm);
        for (let i = 0; i < i16.length; i++) {
          if (this.avail >= this.cap) {
            this.rPos = (this.rPos + 1) % this.cap;
            this.avail -= 1;
          }
          this.ring[this.wPos] = i16[i] / 32768.0;
          this.wPos = (this.wPos + 1) % this.cap;
          this.avail += 1;
        }
      }
    };
  }

  process(_inputs, outputs) {
    const out = outputs[0];
    if (!out || !out.length) return true;
    const ch0 = out[0];
    for (let i = 0; i < ch0.length; i++) {
      if (this.avail >= 2) {
        const s0 = this.ring[this.rPos];
        const s1 = this.ring[(this.rPos + 1) % this.cap];
        ch0[i] = (s0 + (s1 - s0) * this.frac) * this.volume;
        this.frac += this.step;
        while (this.frac >= 1.0 && this.avail > 0) {
          this.frac -= 1.0;
          this.rPos = (this.rPos + 1) % this.cap;
          this.avail -= 1;
        }
      } else {
        ch0[i] = 0;
      }
    }
    for (let c = 1; c < out.length; c++) {
      out[c].set(ch0);
    }
    return true;
  }
}

registerProcessor('liv-playback-processor', LivPlaybackProcessor);
