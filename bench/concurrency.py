"""LIV-009 minimal NPU || GPU concurrency check: per-call latency of each pipeline stage alone vs all at once.

    python -m bench.concurrency --thinker_ir ir/thinker_v5sm --thinker_device NPU \
        --talker_ir ir/talker_int8 --talker_device GPU.0 [--talker_lens 16 | dyn | 1 16] \
        [--flow_ir ir/flow_fp16 [--flow_device GPU.0]] [--hift_ir ir/hift_fp16 --model_dir M [--hift_device GPU.0]] \
        [--seconds 30] [--n1 30] --out results/x.json --timing_valid true

Workers (each its own compiled models / infer requests, synthetic inputs, run in Python threads -- OV releases
the GIL inside infer, like upstream's thinker / talker / vocoder threads):
  thinker  rounds of 1 x L10 + n1 x L1 (+ lm_head each), = bench.g1_thinker speed loop; metric = round_ms
           (one chunk's decision work) and L1_ms.
  talker   speech-token steps (+ a 17-token cond prefill every 40 steps, like WRITE segments); metric = step_ms.
  flow     (optional) OVFlow.inference on live window shapes (2 s prompt, 10 s left context, 48 new tokens,
           streaming, 5 ODE steps); metric = call_ms.
  hift     (optional, needs --model_dir for the torch host parts) BoundedCausalHiFT(OVHiFT) feeding 96-frame
           blocks with a rolling 10 s context; metric = feed_ms.
Phase 1: every worker alone for --seconds (one after the other); phase 2: all workers together for --seconds.
Reported: solo / concurrent p50 / p95 / max and the slowdown factor (concurrent p95 / solo p95) per worker.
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

    def __init__(self):
        self.samples = {}

    def add(self, key, dt):
        self.samples.setdefault(key, []).append(dt)

    def one(self):
        raise NotImplementedError

    def run(self, stop):
        while not stop.is_set():
            self.one()

    def take(self):
        s, self.samples = self.samples, {}
        return {k: stats(v) for k, v in s.items()}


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

    def __init__(self, ir, device, cfg, core, lens=None, seed=1):
        super().__init__()
        from runtime.ov_talker import OVTalkerDecodeGraph, compile_talker
        t0 = time.perf_counter()
        comp = compile_talker(ir, device, lens=lens, config=cfg, core=core)
        self.compile_sec = round(time.perf_counter() - t0, 2)
        self.g = OVTalkerDecodeGraph(compiled=comp, ring=True, pin_sos=True, on_nan='raise')
        self.emb = np.load(os.path.join(ir, 'speech_embedding.npy')).astype(np.float32)
        self.n_speech = int(comp['meta']['speech_token_size'])
        self.D = int(comp['meta']['hidden_size'])
        self.rng = np.random.default_rng(seed)
        self.i = 0
        self.g.prefill(torch.from_numpy(self.emb[[comp['meta']['sos_token']]][None]))

    def one(self):
        if self.i % 40 == 0:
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

    def __init__(self, ir, device, cfg, core, seed=2):
        super().__init__()
        from model.model_si import SI
        from runtime.ov_flow import OVFlow
        t0 = time.perf_counter()
        self.f = OVFlow(ir, device, config=cfg, core=core)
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

    def __init__(self, ir, device, cfg, core, hift, seed=3):
        super().__init__()
        from inference.hift_stream import BoundedCausalHiFT
        from runtime.ov_hift import OVHiFT
        t0 = time.perf_counter()
        self.h = OVHiFT(ir, hift, device, config=cfg, core=core)
        self.compile_sec = round(time.perf_counter() - t0, 2)
        self.b = BoundedCausalHiFT(self.h, context_sec=10., rolling=True)
        self.rng = np.random.default_rng(seed)

    def one(self):
        mel = torch.from_numpy((self.rng.standard_normal((1, 80, 96)) * 1.5 - 5).astype(np.float32))
        a = time.perf_counter()
        self.b.feed(mel)
        self.add('feed_ms', time.perf_counter() - a)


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
    ap.add_argument('--flow_ir', default=None)
    ap.add_argument('--flow_device', default='GPU.0')
    ap.add_argument('--hift_ir', default=None)
    ap.add_argument('--hift_device', default='GPU.0')
    ap.add_argument('--model_dir', default=None, help='needed with --hift_ir (torch HiFT host parts)')
    ap.add_argument('--seconds', type=float, default=30.0)
    ap.add_argument('--warmup', type=float, default=3.0)
    ap.add_argument('--n1', type=int, default=30)
    ap.add_argument('--no_turbo', action='store_true')
    ap.add_argument('--timing_valid', default='unknown')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    import openvino as ov
    core = ov.Core()
    res = dict(ov=ov.__version__, devices=device_names(core), args=vars(a), timing_valid=a.timing_valid)
    cfg = lambda d: compile_config(core, d, turbo=not a.no_turbo)[0]      # noqa: E731
    workers = []
    if a.thinker_ir:
        workers.append(ThinkerWorker(a.thinker_ir, a.thinker_device, cfg(a.thinker_device), core, a.n1))
    if a.talker_ir:
        lens = [x if x == 'dyn' else int(x) for x in a.talker_lens] if a.talker_lens else None
        workers.append(TalkerWorker(a.talker_ir, a.talker_device, cfg(a.talker_device), core, lens))
    if a.flow_ir:
        workers.append(FlowWorker(a.flow_ir, a.flow_device, cfg(a.flow_device), core))
    if a.hift_ir:
        if not a.model_dir:
            raise SystemExit('--hift_ir needs --model_dir')
        from export.upstream_load import load_flow_hift
        _, hift, _, _ = load_flow_hift(a.model_dir, keep=('hift',))
        workers.append(HiftWorker(a.hift_ir, a.hift_device, cfg(a.hift_device), core, hift))
    if len(workers) < 2:
        raise SystemExit('need at least two workers')
    res['compile_sec'] = {w.name: w.compile_sec for w in workers}
    res['devices_used'] = {w.name: d for w, d in zip(workers, [x for x in (
        a.thinker_device if a.thinker_ir else None, a.talker_device if a.talker_ir else None,
        a.flow_device if a.flow_ir else None, a.hift_device if a.hift_ir else None) if x])}
    run_phase(workers, a.warmup)                        # warm every graph / bucket once, discarded
    solo = {}
    for w in workers:
        solo.update(run_phase([w], a.seconds))
    conc = run_phase(workers, a.seconds)
    slow = {}
    for w in workers:
        for k, s in solo[w.name].items():
            c = conc[w.name].get(k, {})
            if s.get('p95') and c.get('p95'):
                slow[f'{w.name}.{k}'] = dict(solo_p95=s['p95'], conc_p95=c['p95'],
                                             factor_p95=round(c['p95'] / s['p95'], 3),
                                             factor_p50=round(c['p50'] / s['p50'], 3))
    res.update(solo=solo, concurrent=conc, slowdown=slow)
    print(json.dumps(slow, indent=1))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=1, default=str)
    print('wrote', a.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
