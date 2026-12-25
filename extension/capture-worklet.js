/**
 * capture-worklet.js — 96-tap Blackman-windowed sinc FIR anti-aliasing downsampler
 * from AudioContext sampleRate (e.g. 48 kHz) to 16 kHz mono Int16 PCM frames.
 */
const TAPS = 96;
const CENTER = 47;
const HB = 1024;

function buildFir(inRate, targetRate) {
  const fc = (targetRate * 0.5) / inRate;
  const h = new Float32Array(TAPS);
  let sum = 0;
  for (let k = 0; k < TAPS; k++) {
    const x = k - CENTER;
    const sx = 2 * fc * x;
    const s = Math.abs(sx) < 1e-9 ? 1 : Math.sin(Math.PI * sx) / (Math.PI * sx);
    const w = 0.42 - 0.5 * Math.cos((2 * Math.PI * k) / (TAPS - 1))
                   + 0.08 * Math.cos((4 * Math.PI * k) / (TAPS - 1));
    h[k] = s * w;
    sum += h[k];
  }
  for (let k = 0; k < TAPS; k++) h[k] /= sum;
  return h;
}

class LivCaptureProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const opt = (options && options.processorOptions) || {};
    this.targetRate = opt.targetRate || 16000;
    this.inRate = opt.inputRate || sampleRate;
    this.ratio = this.inRate / this.targetRate;
    this.fir = this.ratio > 1.01 ? buildFir(this.inRate, this.targetRate) : null;
    this.frameSamples = Math.max(160, Math.round(this.targetRate * ((opt.frameMs || 40) / 1000)));
    this.captureChannel = ['left', 'right', 'mix'].includes(opt.captureChannel) ? opt.captureChannel : 'mix';
    this.hist = new Float32Array(HB);
    this.histWrite = 0;
    this.phase = 0;
    this.out = new Int16Array(this.frameSamples);
    this.outLen = 0;
    this.active = true;
    this.port.onmessage = (ev) => {
      if (!ev.data) return;
      if (ev.data.cmd === 'stop') {
        this.active = false;
      } else if (ev.data.cmd === 'channel' && ['left', 'right', 'mix'].includes(ev.data.channel)) {
        this.captureChannel = ev.data.channel;
      }
    };
  }

  _sampleFir() {
    let acc = 0;
    let idx = (this.histWrite - 1 + HB) % HB;
    for (let k = 0; k < TAPS; k++) {
      acc += this.hist[idx] * this.fir[k];
      idx = (idx - 1 + HB) % HB;
    }
    return acc;
  }

  process(inputs) {
    if (!this.active) return false;
    const input = inputs[0];
    if (!input || !input.length) return true;
    const ch0 = input[0];
    const ch1 = input.length > 1 ? input[1] : null;
    for (let i = 0; i < ch0.length; i++) {
      let s;
      if (this.captureChannel === 'left') {
        s = ch0[i];
      } else if (this.captureChannel === 'right') {
        s = ch1 ? ch1[i] : ch0[i];
      } else {
        s = ch1 ? 0.5 * (ch0[i] + ch1[i]) : ch0[i];
      }
      this.hist[this.histWrite] = s;
      this.histWrite = (this.histWrite + 1) % HB;
      this.phase += 1;
      if (this.phase >= this.ratio) {
        this.phase -= this.ratio;
        const val = this.fir ? this._sampleFir() : s;
        const clamped = Math.max(-1, Math.min(1, val));
        this.out[this.outLen++] = (clamped * 32767) | 0;
        if (this.outLen >= this.frameSamples) {
          const copy = this.out.slice(0, this.outLen);
          this.port.postMessage({ pcm: copy.buffer }, [copy.buffer]);
          this.outLen = 0;
        }
      }
    }
    return true;
  }
}

registerProcessor('liv-capture-processor', LivCaptureProcessor);
