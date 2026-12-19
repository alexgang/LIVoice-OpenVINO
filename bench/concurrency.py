"""NPU || GPU || CPU concurrency check: per-call latency of each pipeline stage alone vs all at once (LIV-009/010).

    python -m bench.concurrency --thinker_ir ir/thinker_v5sm --thinker_device NPU \
        --talker_ir ir/talker_int8_m1024 --talker_device GPU.0 [--talker_lens 16 | dyn | 1 16] \
        [--flow_ir ir/flow_fp16 [--flow_device GPU.0] [--flow_buckets ...|dyn]] \
        [--hift_ir ir/hift_fp16 --model_dir M [--hift_device GPU.0] [--hift_buckets ...|dyn]] \
        [--encoder_ir ir/encoder_c1920 [--encoder_device CPU]] \
        [--paced] [--talker_period_ms 40] [--gpu_yield_ms 0] [--chunk_ms 1920] \
        [--seconds 30] [--n1 30] --out results/x.json --timing_valid true

Workers (each its own compiled models / infer requests, synthetic inputs, run in Python threads -- OV releases
the GIL inside infer, like upstream's thinker / talker / vocoder threads):
  thinker  rounds of 1 x L10 + n1 x L1 (+ lm_head each), = bench.g1_thinker speed loop; metric = round_ms
           (one chunk's decision work) and L1_ms.
  talker   speech-token steps (+ a 17-token cond prefill every --talker_prefill_every steps, like WRITE
           segments); metric = step_ms / prefill_ms.  Max_len comes from the IR (e.g. talker_int8_m1024).
  flow     (optional) OVFlow.inference on live window shapes (2 s prompt, 10 s left context, 48 new tokens,
           streaming, 5 ODE steps); metric = call_ms.
  hift     (optional, needs --model_dir for the torch host parts) BoundedCausalHiFT(OVHiFT) feeding 96-frame
           blocks (= one 1920 ms chunk of mel) with a rolling 10 s context; metric = feed_ms.
  encoder  (optional, LIV-010) OVVoxtralEncoder on one chunk of mel per call (chunk_mel of the IR); metric =
           chunk_ms.
Pacing (LIV-010):
  default  every worker runs back to back at full speed (the LIV-009 arm; overstates contention: a real Talker
           only has to emit one token per 40 ms).
  --paced  real cadence: talker one step per --talker_period_ms (40 ms = 25 Hz); thinker / encoder / flow / hift
           one call per --chunk_ms (1920 ms), chunk-rate workers staggered across the chunk (--no_stagger to
           align them).  Deadline schedule: a call that overruns its slot is counted as a miss and the next one
           starts at once (no burst catch-up).  Both phases (solo and concurrent) use the same pacing.
  --talker_period_ms alone paces only the Talker; --gpu_yield_ms N sleeps N ms after every call of a GPU worker
  (simple yield, also without --paced).
Phase 1: every worker alone for --seconds (one after the other); phase 2: all workers together for --seconds.
Reported: solo / concurrent p50 / p95 / max, the slowdown factor (concurrent p95 / solo p95) per worker metric,
per-worker pacing (period, calls, misses, achieved rate) and `budget`: the per-chunk cost of each stage
(talker = tokens_per_chunk x step_p95 + prefills x prefill_p95, others = one call p95) against --chunk_ms, per
phase, plus the per-device serial sum (a conservative bound: all of that device's stages back to back).
Hold MACHINE_LOCK (timing).
"""
import argparse
import json
import os
import sys
import threading
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UPSTREAM = os.path.join(ROOT, 'third_party', 'LIVoice-Simul')
for _p in (ROOT, UPSTREAM):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from runtime.devices import compile_config, device_names  # noqa: E402


def stats(ts):
    a = np.asarray(ts, dtype=np.float64) * 1000
    if not len(a):
        return dict(n=0)
    return dict(p50=round(float(np.percentile(a, 50)), 2), p95=round(float(np.percentile(a, 95)), 2),
                max=round(float(a.max()), 2), n=int(len(a)))


class Worker:
    name = 'worker'
    device = '?'
    period = 0.0            # s between call starts (0 = back to back)
    offset = 0.0            # s before the first call (stagger)
    yield_s = 0.0           # s of sleep after every call

    def __init__(self):
        self.samples = {}
        self.pace = dict(calls=0, misses=0, late=[], wall=0.0)

    def add(self, key, dt):
        self.samples.setdefault(key, []).append(dt)

    def one(self):
        raise NotImplementedError

    def run(self, stop):
        t_start = time.perf_counter()
        if self.offset and stop.wait(self.offset):
            return
        nxt = time.perf_counter()
        while not stop.is_set():
            self.one()
            self.pace['calls'] += 1
            if self.yield_s and stop.wait(self.yield_s):
                break
            if self.period:
                nxt += self.period
                now = time.perf_counter()
                if now > nxt:                               # overran the slot: count it, no burst catch-up
                    self.pace['misses'] += 1
                    self.pace['late'].append(now - nxt)
                    nxt = now
                elif stop.wait(nxt - now):
                    break
        self.pace['wall'] += time.perf_counter() - t_start

    def take(self):
        s, self.samples = self.samples, {}
        p, self.pace = self.pace, dict(calls=0, misses=0, late=[], wall=0.0)
        out = {k: stats(v) for k, v in s.items()}
        out['_pace'] = dict(period_ms=round(self.period * 1000, 2), yield_ms=round(self.yield_s * 1000, 2),
                            calls=p['calls'], misses=p['misses'],
                            miss_rate=round(p['misses'] / p['calls'], 4) if p['calls'] else None,
                            rate_hz=round(p['calls'] / p['wall'], 3) if p['wall'] else None,
                            late_ms=stats(p['late']))
        return out


class ThinkerWorker(Worker):
    name = 'thinker'

    def __init__(self, ir, device, cfg, core, n1, seed=0):
        super().__init__()
        from runtime.ov_thinker import OVLmHead, compile_thinker, make_thinker
        t0 = time.perf_counter()
        comp = compile_thinker(ir, device, config=cfg, core=core)
        self.lm = OVLmHead(ir, device, core=core, config=cfg)
        self.compile_sec = round(time.perf_counter() - t0, 2)
        self.th = make_thinker(comp)
        self.D = int(comp['meta']['hidden_size'])
        self.n1 = n1
        self.rng = np.random.default_rng(seed)
        self.th.reset()
        self.th(torch.from_numpy(self.rng.standard_normal((1, 64, self.D)).astype(np.float32) * 0.1))

    def one(self):
        t0 = time.perf_counter()
        h = self.th(torch.from_numpy(self.rng.standard_normal((1, 10, self.D)).astype(np.float32) * 0.1))
        self.lm(h[0, -1])
        for _ in range(self.n1):
            a = time.perf_counter()
            h = self.th(torch.from_numpy(self.rng.standard_normal((1, 1, self.D)).astype(np.float32) * 0.1))
            self.lm(h[0, -1])
            self.add('L1_ms', time.perf_counter() - a)
        self.add('round_ms', time.perf_counter() - t0)


class TalkerWorker(Worker):
    name = 'talker'

    def __init__(self, ir, device, cfg, core, lens=None, seed=1, prefill_every=40):
        super().__init__()
        from runtime.ov_talker import OVTalkerDecodeGraph, compile_talker
        t0 = time.perf_counter()
        comp = compile_talker(ir, device, lens=lens, config=cfg, core=core)
        self.compile_sec = round(time.perf_counter() - t0, 2)
        self.prefill_every = int(prefill_every)
        self.max_len = int(comp['meta']['max_len'])
        self.g = OVTalkerDecodeGraph(compiled=comp, ring=True, pin_sos=True, on_nan='raise')
        self.emb = np.load(os.path.join(ir, 'speech_embedding.npy')).astype(np.float32)
        self.n_speech = int(comp['meta']['speech_token_size'])
        self.D = int(comp['meta']['hidden_size'])
        self.rng = np.random.default_rng(seed)
        self.i = 0
        self.g.prefill(torch.from_numpy(self.emb[[comp['meta']['sos_token']]][None]))

    def one(self):
        if self.i % self.prefill_every == 0:
            x = torch.from_numpy(self.rng.standard_normal((1, 17, self.D)).astype(np.float32))
            a = time.perf_counter()
            self.g.prefill(x)
            self.add('prefill_ms', time.perf_counter() - a)
        x = torch.from_numpy(self.emb[self.rng.integers(0, self.n_speech)][None, None])
        h0 = self.g.stats['handoff_sec']
        a = time.perf_counter()
        self.g.step(x)
        dt = time.perf_counter() - a
        self.add('step_ms', dt)
        if self.g.stats['handoff_sec'] > h0:
            self.add('handoff_ms', self.g.stats['handoff_sec'] - h0)
        self.i += 1


class FlowWorker(Worker):
    name = 'flow'

    def __init__(self, ir, device, cfg, core, seed=2, buckets=None):
        super().__init__()
        from model.model_si import SI
        from runtime.ov_flow import OVFlow
        t0 = time.perf_counter()
        self.f = OVFlow(ir, device, config=cfg, core=core, buckets=buckets)
        self.compile_sec = round(time.perf_counter() - t0, 2)
        SI._set_ode_steps(self.f, 5)
        self.SI = SI
        m = self.f.meta
        self.rng = np.random.default_rng(seed)
        self.vocab = int(m['vocab_size'])
        self.pf = torch.from_numpy((self.rng.standard_normal((1, 100, 80)) - 5).astype(np.float32))
        self.emb = torch.from_numpy(self.rng.standard_normal((1, m['spk_embed_dim'])).astype(np.float32))

    def one(self):
        n = 250 + 48 + 3
        tok = torch.from_numpy(self.rng.integers(0, self.vocab, (1, n)).astype(np.int64))
        pt = torch.from_numpy(self.rng.integers(0, self.vocab, (1, 50)).astype(np.int64))
        a = time.perf_counter()
        self.SI._flow_infer(self.f, tok, torch.tensor([n]), pt, torch.tensor([50]), self.pf, torch.tensor([100]),
                            self.emb, streaming=True, finalize=False)
        self.add('call_ms', time.perf_counter() - a)


class HiftWorker(Worker):
    name = 'hift'

    def __init__(self, ir, device, cfg, core, hift, seed=3, buckets=None):
        super().__init__()
        from inference.hift_stream import BoundedCausalHiFT
        from runtime.ov_hift import OVHiFT
        t0 = time.perf_counter()
        self.h = OVHiFT(ir, hift, device, config=cfg, core=core, buckets=buckets)
        self.compile_sec = round(time.perf_counter() - t0, 2)
        self.b = BoundedCausalHiFT(self.h, context_sec=10., rolling=True)
        self.rng = np.random.default_rng(seed)

    def one(self):
        mel = torch.from_numpy((self.rng.standard_normal((1, 80, 96)) * 1.5 - 5).astype(np.float32))
        a = time.perf_counter()
        self.b.feed(mel)
        self.add('feed_ms', time.perf_counter() - a)


class EncoderWorker(Worker):
    name = 'encoder'

    def __init__(self, ir, device, cfg, core, seed=4):
        super().__init__()
        from runtime.ov_encoder import OVVoxtralEncoder, compile_encoder
        t0 = time.perf_counter()
        self.enc = OVVoxtralEncoder(compiled=compile_encoder(ir, device, cfg, core))
        self.compile_sec = round(time.perf_counter() - t0, 2)
        self.rng = np.random.default_rng(seed)

    def one(self):
        mel = (self.rng.standard_normal((self.enc.n_mel, self.enc.T)) * 0.5 - 0.3).astype(np.float32)
        a = time.perf_counter()
        self.enc(mel)
        self.add('chunk_ms', time.perf_counter() - a)


def chunk_budget(phase, workers, chunk_ms, tokens_per_chunk):
    """Per-chunk cost (ms, from p95) of every stage in one phase; fits = cost <= chunk_ms."""
    out, by_dev = {}, {}
    for w in workers:
        st = phase.get(w.name, {})
        if w.name == 'talker':
            step, pre = st.get('step_ms', {}).get('p95'), st.get('prefill_ms', {}).get('p95') or 0.0
            if step is None:
                continue
            n_pre = tokens_per_chunk / w.prefill_every
            cost = tokens_per_chunk * step + n_pre * pre
            out[w.name] = dict(cost_ms=round(cost, 1), formula=f'{tokens_per_chunk} x step_p95 {step} + '
                                                               f'{n_pre:.2f} x prefill_p95 {pre}')
        else:
            key = dict(thinker='round_ms', flow='call_ms', hift='feed_ms', encoder='chunk_ms')[w.name]
            v = st.get(key, {}).get('p95')
            if v is None:
                continue
            out[w.name] = dict(cost_ms=round(v, 1), formula=f'{key} p95')
        out[w.name].update(device=w.device, fits=out[w.name]['cost_ms'] <= chunk_ms)
        by_dev.setdefault(w.device, []).append(w.name)
    serial = {}
    for d, names in by_dev.items():
        c = sum(out[n]['cost_ms'] for n in names)
        serial[d] = dict(workers=names, cost_ms=round(c, 1), fits=c <= chunk_ms,
                         headroom_ms=round(chunk_ms - c, 1))
    return dict(chunk_ms=chunk_ms, tokens_per_chunk=tokens_per_chunk, stages=out, device_serial=serial,
                all_stages_fit=all(v['fits'] for v in out.values()),
                all_devices_serial_fit=all(v['fits'] for v in serial.values()))


def run_phase(workers, seconds):
    stop = threading.Event()
    errs = []

    def body(w):
        try:
            w.run(stop)
        except Exception as e:                           # noqa: BLE001
            errs.append(f'{w.name}: {e!r}')
            stop.set()

    ths = [threading.Thread(target=body, args=(w,), daemon=True) for w in workers]
    for t in ths:
        t.start()
    time.sleep(seconds)
    stop.set()
    for t in ths:
        t.join()
    if errs:
        raise RuntimeError('; '.join(errs))
    return {w.name: w.take() for w in workers}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--thinker_ir', default=None)
    ap.add_argument('--thinker_device', default='NPU')
    ap.add_argument('--talker_ir', default=None)
    ap.add_argument('--talker_device', default='GPU.0')
    ap.add_argument('--talker_lens', nargs='+', default=None, help='e.g. 16 | dyn | 1 16 (default: all static)')
    ap.add_argument('--talker_prefill_every', type=int, default=40, help='steps between 17-token cond prefills')
    ap.add_argument('--flow_ir', default=None)
    ap.add_argument('--flow_device', default='GPU.0')
    ap.add_argument('--flow_buckets', nargs='+', default=None, help='static buckets or "dyn" (default: IR meta)')
    ap.add_argument('--hift_ir', default=None)
    ap.add_argument('--hift_device', default='GPU.0')
    ap.add_argument('--hift_buckets', nargs='+', default=None, help='static buckets or "dyn" (default: IR meta)')
    ap.add_argument('--encoder_ir', default=None)
    ap.add_argument('--encoder_device', default='CPU')
    ap.add_argument('--model_dir', default=None, help='needed with --hift_ir (torch HiFT host parts)')
    ap.add_argument('--paced', action='store_true', help='real cadence (see module doc)')
    ap.add_argument('--talker_period_ms', type=float, default=None, help='Talker step period (paced: 40 = 25 Hz)')
    ap.add_argument('--gpu_yield_ms', type=float, default=0.0, help='sleep after every GPU worker call')
    ap.add_argument('--chunk_ms', type=float, default=1920.0)
    ap.add_argument('--tokens_per_chunk', type=int, default=None, help='default chunk_ms / 40')
    ap.add_argument('--no_stagger', action='store_true')
    ap.add_argument('--seconds', type=float, default=30.0)
    ap.add_argument('--warmup', type=float, default=3.0)
    ap.add_argument('--n1', type=int, default=30)
    ap.add_argument('--no_turbo', action='store_true')
    ap.add_argument('--timing_valid', default='unknown')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    import openvino as ov
    core = ov.Core()
    res = dict(ov=ov.__version__, devices=device_names(core), args=vars(a), timing_valid=a.timing_valid,
               mode='paced' if a.paced else ('talker_paced' if a.talker_period_ms else 'full_speed'))
    cfg = lambda d: compile_config(core, d, turbo=not a.no_turbo)[0]      # noqa: E731
    bk = lambda b: None if not b else ('dyn' if b == ['dyn'] else [int(x) for x in b])   # noqa: E731
    workers = []
    if a.thinker_ir:
        workers.append(ThinkerWorker(a.thinker_ir, a.thinker_device, cfg(a.thinker_device), core, a.n1))
        workers[-1].device = a.thinker_device
    if a.talker_ir:
        lens = [x if x == 'dyn' else int(x) for x in a.talker_lens] if a.talker_lens else None
        workers.append(TalkerWorker(a.talker_ir, a.talker_device, cfg(a.talker_device), core, lens,
                                    prefill_every=a.talker_prefill_every))
        workers[-1].device = a.talker_device
        res['talker_max_len'] = workers[-1].max_len
    if a.flow_ir:
        workers.append(FlowWorker(a.flow_ir, a.flow_device, cfg(a.flow_device), core, buckets=bk(a.flow_buckets)))
        workers[-1].device = a.flow_device
    if a.hift_ir:
        if not a.model_dir:
            raise SystemExit('--hift_ir needs --model_dir')
        from export.upstream_load import load_flow_hift
        _, hift, _, _ = load_flow_hift(a.model_dir, keep=('hift',))
        workers.append(HiftWorker(a.hift_ir, a.hift_device, cfg(a.hift_device), core, hift,
                                  buckets=bk(a.hift_buckets)))
        workers[-1].device = a.hift_device
    if a.encoder_ir:
        workers.append(EncoderWorker(a.encoder_ir, a.encoder_device, cfg(a.encoder_device), core))
        workers[-1].device = a.encoder_device
    if len(workers) < 2:
        raise SystemExit('need at least two workers')
    tokens_per_chunk = a.tokens_per_chunk or int(round(a.chunk_ms / 40.0))
    chunk_rate = [w for w in workers if w.name != 'talker']
    for w in workers:
        if w.name == 'talker':
            w.period = (a.talker_period_ms if a.talker_period_ms is not None else (40.0 if a.paced else 0.0)) / 1000
        elif a.paced:
            w.period = a.chunk_ms / 1000
            if not a.no_stagger:
                w.offset = a.chunk_ms / 1000 * chunk_rate.index(w) / len(chunk_rate)
        if a.gpu_yield_ms and w.device.startswith('GPU'):
            w.yield_s = a.gpu_yield_ms / 1000
    res['compile_sec'] = {w.name: w.compile_sec for w in workers}
    res['devices_used'] = {w.name: w.device for w in workers}
    res['pacing'] = {w.name: dict(period_ms=round(w.period * 1000, 2), offset_ms=round(w.offset * 1000, 1),
                                  yield_ms=round(w.yield_s * 1000, 2)) for w in workers}
    run_phase(workers, a.warmup)                        # warm every graph / bucket once, discarded
    solo = {}
    for w in workers:
        solo.update(run_phase([w], a.seconds))
    conc = run_phase(workers, a.seconds)
    slow = {}
    for w in workers:
        for k, s in solo[w.name].items():
            c = conc[w.name].get(k, {})
            if k.startswith('_'):
                continue
            if s.get('p95') and c.get('p95'):
                slow[f'{w.name}.{k}'] = dict(solo_p50=s['p50'], solo_p95=s['p95'], conc_p50=c['p50'],
                                             conc_p95=c['p95'], factor_p95=round(c['p95'] / s['p95'], 3),
                                             factor_p50=round(c['p50'] / s['p50'], 3))
    budget = dict(solo=chunk_budget(solo, workers, a.chunk_ms, tokens_per_chunk),
                  concurrent=chunk_budget(conc, workers, a.chunk_ms, tokens_per_chunk))
    res.update(solo=solo, concurrent=conc, slowdown=slow, budget=budget)
    print(json.dumps(dict(slowdown=slow, budget=budget), indent=1))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=1, default=str)
    print('wrote', a.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
