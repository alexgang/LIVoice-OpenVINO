/**
 * capture-bg-worklet.js — 48 kHz stereo Int16 PCM uplink for BGM separation.
 * Kept in its own AudioWorklet file so capture-worklet.js stays untouched.
 *
 * Emits contiguous stereo frames tagged with monotonic sampleIndexBg at sampleRate.
 * When disabled via {cmd:'enable', enabled:false}, advances sampleIndexBg without posting
 * so the time base stays locked to the AudioContext clock.
 */
class LivCaptureBgProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const opt = (options && options.processorOptions) || {};
    this.frame = Math.max(480, Math.round(sampleRate * ((Number(opt.frameMs) || 100) / 1000)));
    this.buf = new Int16Array(this.frame * 2);
    this.len = 0;
    this.total = 0;
    this.seq = 0;
    this.active = true;
    this.enabled = opt.enabled !== false;
    this.port.onmessage = (ev) => {
      const d = ev.data || {};
      if (d.cmd === 'stop') {
        this.active = false;
      } else if (d.cmd === 'enable') {
        this.enabled = Boolean(d.enabled);
      }
    };
  }

  _post() {
    if (this.len === 0) return;
    const startIdx = this.total;
    const nFrames = this.len;
    this.total += nFrames;
    this.len = 0;
    if (!this.enabled) return;
    const copy = this.buf.slice(0, nFrames * 2);
    this.port.postMessage(
      { pcm: copy.buffer, sampleIndexBg: startIdx, seq: this.seq++, rate: sampleRate, ch: 2 },
      [copy.buffer]
    );
  }

  process(inputs) {
    if (!this.active) return false;
    const input = inputs[0];
    if (!input || !input.length || !input[0] || !input[0].length) return true;
    const l = input[0];
    const r = input.length > 1 ? input[1] : input[0];
    for (let i = 0; i < l.length; i++) {
      let a = l[i];
      let b = r[i];
      if (a > 1) a = 1; else if (a < -1) a = -1;
      if (b > 1) b = 1; else if (b < -1) b = -1;
      const off = this.len * 2;
      this.buf[off] = (a * 32767) | 0;
      this.buf[off + 1] = (b * 32767) | 0;
      this.len += 1;
      if (this.len >= this.frame) this._post();
    }
    return true;
  }
}

registerProcessor('liv-capture-bg-processor', LivCaptureBgProcessor);
