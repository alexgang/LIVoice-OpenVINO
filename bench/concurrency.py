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
LIV-011:
  --chain  upstream trigger order instead of independent talker / flow / hift workers: ONE `speech` worker does a
           WRITE per call exactly like LiveSession._run_talker: a --talker_cond_len cond prefill, then the Talker's
           tokens are produced lazily inside upstream SlidingSpeechDecoder.feed (a Flow -> HiFT block is decoded
           as soon as hop + lookahead tokens are pending: 25 -> 50 -> 100 tokens, same thread, the Talker waits),
           then flush_write (WRITE tail).  --write_tokens per WRITE (default 48 = one 1920 ms chunk of speech).
           Paced (--paced): one WRITE per --chunk_ms; a WRITE longer than the chunk is a miss.  Metrics:
           speech.write_ms (whole WRITE), step_ms, prefill_ms, flow_ms, hift_ms, plus _chain (blocks, rtf).
           Talker / Flow / HiFT never overlap on the GPU (as upstream), they only contend with the other workers.
  --talker_priority / --flow_priority / --hift_priority HIGH|MEDIUM|LOW -> MODEL_PRIORITY in that compile config
           (ov::hint::model_priority; skipped with a note if the device does not list it); --gpu_priority = Talker
           HIGH, Flow / HiFT LOW.  --{talker,flow,hift,encoder}_config KEY=VALUE ... adds any compile option
           (e.g. GPU_QUEUE_THROTTLE=LOW, INFERENCE_NUM_THREADS=4).
  placement: --hift_device default = runtime DEFAULT_PLACEMENT (CPU since LIV-011), --flow_device CPU / a Flow
           INT8 IR (--flow_ir ir/flow_int8), --flow_precision / --hift_precision f16|f32 (CPU workers get f32).
  Talker prefill diagnosis (LIV-010 paced prefill p95 388 ms vs 74 ms in component_parity): the upstream ring rule
           splits a prefill that does not fit before max_len into single steps (17 x step).  The talker worker now
           reports prefill_fresh_ms / prefill_wrap_ms and `_prefill` (counts, graph pieces per prefill);
           --talker_reset_at_wrap resets the graph before such a prefill (the live session re-creates its Talker
           state when the next WRITE has no room).  bench/talker_prefill_diag.py sweeps it in isolation.
LIV-013:
  --talker_wrap split2|steps|reset  ring-wrap prefill policy of the Talker (talker and speech workers).  Default
           split2 (runtime/ov_talker.py: room + ONE windowed prefill, <= 2 pieces, no reset, context kept); steps =
           upstream single steps; reset = LIV-011 --chain default.  _prefill.wrap_mode records it.
  --hift_async (--chain)  HiFT in its own thread (runtime/async_hift.py, bounded queue --hift_max_pending), same
           call order -> identical audio; the Talker / Flow go on with the next WRITE.  Extra speech metrics:
           hift_write_ms (HiFT busy time per WRITE), hift_queue_ms, hift_wait_ms (producer blocked on a full queue),
           audio_ready_ms (WRITE start -> its last sample rendered; serial: = write_ms), hift_lag_ms (= added
           end-to-end latency vs the serial WRITE end), _chain.audio_x_realtime / writes_per_sec (throughput).
           budget: speech cost = max(write_ms p95, hift_write_ms p95) (two pipelined stages).
LIV-015:
  --flow_buckets / --hift_buckets lazy [candidates]  compile a bucket on its first use (runtime/buckets.py); an
           explicit list (e.g. --flow_buckets 800 --hift_buckets 256) compiles exactly those.  json `buckets` = the
           compiled set per component (+ compiles that happened inside a timed phase: buckets_compiled_in_timed).
           With lazy buckets the chain worker first runs --chain_preroll WRITEs (default auto: enough to fill the
           Flow context) so the steady-state buckets compile before the warmup / timed phases.
  timing_valid is judged automatically (bench/memwatch.py): system available memory is sampled every 0.2 s; if
           its minimum over the timed phases (solo + concurrent) is below 2048 MB, timing_valid = false and
           timing_valid_reason says why; otherwise it is the --timing_valid value.  min_sys_avail_mb (timed) and
           min_sys_avail_mb_run (whole process) are in the json.
  --chunk_ms 1920|2560 (fallback chunk, user 12-20): --write_tokens defaults to chunk_ms / 40 (48 / 64), the flow
           worker's new tokens and the hift worker's block (chunk_ms / 20 mel frames) follow it; --thinker_L N|auto
           sets the multi-token forward of a Thinker round (default 10 = legacy L10 round; auto = chunk_ms / 80 + 2,
           i.e. the real <|chunk|> + audio pads + wait forward: 26 at 1920, 34 at 2560).  The encoder IR must be
           exported for the same chunk (ir/encoder_c2560: export.export_encoder --chunk_ms 2560); a mismatch stops.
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

from runtime.devices import DEFAULT_PLACEMENT, compile_config, device_names, parse_kv  # noqa: E402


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
    keepalive = None        # optional GPUKeepAlive (LIV-017: idle-only pings during pacing waits)
    record_trace = False    # LIV-017: per-call/per-WRITE trace

    def __init__(self):
        self.samples = {}
        self.pace = dict(calls=0, misses=0, late=[], wall=0.0)
        self._last_end = None
        self._last_gap_s = None
        self._pings_prev = 0
        self._last_gap_pings = None
        self.trace = []

    def add(self, key, dt):
        self.samples.setdefault(key, []).append(dt)

    def one(self):
        raise NotImplementedError

    def run(self, stop):
        t_start = time.perf_counter()
        if self.offset:
            stopped = (self.keepalive.sleep(self.offset, stop)
                       if self.keepalive is not None else stop.wait(self.offset))
            if stopped:
                return
        nxt = time.perf_counter()
        while not stop.is_set():
            t_before = time.perf_counter()
            if self._last_end is not None:
                gap = t_before - self._last_end
                self._last_gap_s = gap
                self.add('idle_gap_ms', gap)
                if self.keepalive is not None:
                    self._last_gap_pings = self.keepalive.pings - self._pings_prev
                else:
                    self._last_gap_pings = None
            else:
                self._last_gap_s = None
                self._last_gap_pings = None
            self.one()
            self._last_end = time.perf_counter()
            if self.keepalive is not None:
                self._pings_prev = self.keepalive.pings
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
                elif (self.keepalive.sleep_until(nxt, stop)
                      if self.keepalive is not None else stop.wait(nxt - now)):
                    break
        self.pace['wall'] += time.perf_counter() - t_start

    def take(self):
        s, self.samples = self.samples, {}
        p, self.pace = self.pace, dict(calls=0, misses=0, late=[], wall=0.0)
        self._last_end = None
        self._last_gap_s = None
        self._pings_prev = 0
        self._last_gap_pings = None
        out = {k: stats(v) for k, v in s.items()}
        out['_pace'] = dict(period_ms=round(self.period * 1000, 2), yield_ms=round(self.yield_s * 1000, 2),
                            calls=p['calls'], misses=p['misses'],
                            miss_rate=round(p['misses'] / p['calls'], 4) if p['calls'] else None,
                            rate_hz=round(p['calls'] / p['wall'], 3) if p['wall'] else None,
                            late_ms=stats(p['late']))
        if self.keepalive is not None:
            out['_keepalive'] = self.keepalive.take_stats()
        if self.record_trace:
            out['_trace'] = self.trace
            self.trace = []
        return out


class ThinkerWorker(Worker):
    name = 'thinker'

    def __init__(self, ir, device, cfg, core, n1, seed=0, L=10):
        super().__init__()
        from runtime.ov_thinker import OVLmHead, compile_thinker, make_thinker
        self.L = int(L)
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
        h = self.th(torch.from_numpy(self.rng.standard_normal((1, self.L, self.D)).astype(np.float32) * 0.1))
        self.lm(h[0, -1])
        for _ in range(self.n1):
            a = time.perf_counter()
            h = self.th(torch.from_numpy(self.rng.standard_normal((1, 1, self.D)).astype(np.float32) * 0.1))
            self.lm(h[0, -1])
            self.add('L1_ms', time.perf_counter() - a)
        self.add('round_ms', time.perf_counter() - t0)


class TalkerWorker(Worker):
    name = 'talker'

    def __init__(self, ir, device, cfg, core, lens=None, seed=1, prefill_every=40, cond_len=17, reset_at_wrap=False,
                 compiled=None, wrap=None, profile_prefill=False):
        """wrap (LIV-013): 'split2' (ring-wrap prefill in <= 2 pieces, runtime/ov_talker.py), 'steps' (upstream:
        room + single steps), 'reset' (reset the graph before a wrapping prefill).  None: 'reset' if reset_at_wrap
        else 'steps' (pre-LIV-013 behaviour of the constructor; the CLI default is 'split2')."""
        super().__init__()
        from runtime.ov_talker import OVTalkerDecodeGraph, compile_talker
        t0 = time.perf_counter()
        comp = compiled or compile_talker(ir, device, lens=lens, config=cfg, core=core)
        self.compile_sec = round(time.perf_counter() - t0, 2)
        self.prefill_every = int(prefill_every)
        self.cond_len = int(cond_len)
        self.wrap = wrap or ('reset' if reset_at_wrap else 'steps')
        if self.wrap not in ('split2', 'steps', 'reset'):
            raise ValueError(f'wrap must be split2 | steps | reset, got {self.wrap}')
        self.reset_at_wrap = self.wrap == 'reset'
        self.max_len = int(comp['meta']['max_len'])
        self.sos = int(comp['meta']['sos_token'])
        self.g = OVTalkerDecodeGraph(compiled=comp, ring=True, pin_sos=True, on_nan='raise',
                                     wrap_prefill='split2' if self.wrap == 'split2' else 'steps',
                                     profile=profile_prefill)
        self.emb = np.load(os.path.join(ir, 'speech_embedding.npy')).astype(np.float32)
        self.n_speech = int(comp['meta']['speech_token_size'])
        self.D = int(comp['meta']['hidden_size'])
        self.rng = np.random.default_rng(seed)
        self.i = 0
        self.g.prefill(torch.from_numpy(self.emb[[self.sos]][None]))
        self.pdiag = dict(fresh=0, wrap=0, resets=0, pieces_fresh=[], pieces_wrap=[], pos=[])

    def cond_prefill(self, n=None):
        """One cond prefill of n tokens with the wrap diagnosis (see module doc)."""
        n = n or self.cond_len
        wrap = self.g.pos + n > self.max_len
        if wrap and self.reset_at_wrap:
            a = time.perf_counter()
            self.g.reset()
            self.g.prefill(torch.from_numpy(self.emb[[self.sos]][None]))
            self.add('reset_ms', time.perf_counter() - a)
            self.pdiag['resets'] += 1
            wrap = False
        x = torch.from_numpy(self.rng.standard_normal((1, n, self.D)).astype(np.float32))
        k0 = sum(self.g.stats['steps'].values())
        p0 = dict(self.g.stats['profile']) if getattr(self.g, 'profile', False) else None
        self.pdiag['pos'].append(int(self.g.pos))
        a = time.perf_counter()
        self.g.prefill(x)
        dt = time.perf_counter() - a
        self.add('prefill_ms', dt)
        self.add('prefill_wrap_ms' if wrap else 'prefill_fresh_ms', dt)
        if p0 is not None:
            p1 = self.g.stats['profile']
            self.add('prefill_mask_ms', (p1['hide_sec'] - p0['hide_sec']) + (p1['feeds_sec'] - p0['feeds_sec']))
            self.add('prefill_in_ms', p1['set_sec'] - p0['set_sec'])
            self.add('prefill_infer_ms', p1['infer_sec'] - p0['infer_sec'])
            self.add('prefill_out_ms', p1['out_sec'] - p0['out_sec'])
        self.pdiag['wrap' if wrap else 'fresh'] += 1
        self.pdiag['pieces_wrap' if wrap else 'pieces_fresh'].append(sum(self.g.stats['steps'].values()) - k0)

    def take(self):
        out = super().take()
        d, self.pdiag = self.pdiag, dict(fresh=0, wrap=0, resets=0, pieces_fresh=[], pieces_wrap=[], pos=[])
        mean = lambda v: round(float(np.mean(v)), 2) if v else None     # noqa: E731
        out['_prefill'] = dict(cond_len=self.cond_len, max_len=self.max_len, reset_at_wrap=self.reset_at_wrap,
                               wrap_mode=self.wrap,
                               fresh=d['fresh'], wrap=d['wrap'], resets=d['resets'],
                               pieces_mean_fresh=mean(d['pieces_fresh']), pieces_mean_wrap=mean(d['pieces_wrap']),
                               pos_min=min(d['pos']) if d['pos'] else None,
                               pos_max=max(d['pos']) if d['pos'] else None)
        return out

    def one(self):
        if self.i % self.prefill_every == 0:
            self.cond_prefill()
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

    def __init__(self, ir, device, cfg, core, seed=2, buckets=None, precision=None, lazy=False, new_tokens=48,
                 flow_context_sec=None):
        super().__init__()
        self.new_tokens = int(new_tokens)
        self.context_tokens = max(1, int(round(float(flow_context_sec) * 25))) if flow_context_sec is not None else 250
        from model.model_si import SI
        from runtime.ov_flow import OVFlow
        t0 = time.perf_counter()
        self.f = OVFlow(ir, device, config=cfg, core=core, buckets=buckets, precision=precision, lazy=lazy)
        self.compile_sec = round(time.perf_counter() - t0, 2)
        SI._set_ode_steps(self.f, 5)
        self.SI = SI
        m = self.f.meta
        self.rng = np.random.default_rng(seed)
        self.vocab = int(m['vocab_size'])
        self.pf = torch.from_numpy((self.rng.standard_normal((1, 100, 80)) - 5).astype(np.float32))
        self.emb = torch.from_numpy(self.rng.standard_normal((1, m['spk_embed_dim'])).astype(np.float32))

    def one(self):
        n = self.context_tokens + self.new_tokens + 3
        tok = torch.from_numpy(self.rng.integers(0, self.vocab, (1, n)).astype(np.int64))
        pt = torch.from_numpy(self.rng.integers(0, self.vocab, (1, 50)).astype(np.int64))
        a = time.perf_counter()
        self.SI._flow_infer(self.f, tok, torch.tensor([n]), pt, torch.tensor([50]), self.pf, torch.tensor([100]),
                            self.emb, streaming=True, finalize=False)
        self.add('call_ms', time.perf_counter() - a)


class HiftWorker(Worker):
    name = 'hift'

    def __init__(self, ir, device, cfg, core, hift, seed=3, buckets=None, precision=None, lazy=False, block=96):
        super().__init__()
        self.block = int(block)
        from inference.hift_stream import BoundedCausalHiFT
        from runtime.ov_hift import OVHiFT
        t0 = time.perf_counter()
        self.h = OVHiFT(ir, hift, device, config=cfg, core=core, buckets=buckets, precision=precision, lazy=lazy)
        self.compile_sec = round(time.perf_counter() - t0, 2)
        self.b = BoundedCausalHiFT(self.h, context_sec=10., rolling=True)
        self.rng = np.random.default_rng(seed)

    def one(self):
        mel = torch.from_numpy((self.rng.standard_normal((1, 80, self.block)) * 1.5 - 5).astype(np.float32))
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
        self.chunk_ms = int(getattr(self.enc, 'chunk_ms', 0) or self.enc.meta.get('chunk_ms', 0))
        self.compile_sec = round(time.perf_counter() - t0, 2)
        self.rng = np.random.default_rng(seed)

    def one(self):
        mel = (self.rng.standard_normal((self.enc.n_mel, self.enc.T)) * 0.5 - 0.3).astype(np.float32)
        a = time.perf_counter()
        self.enc(mel)
        self.add('chunk_ms', time.perf_counter() - a)


class SpeechChainWorker(Worker):
    """Talker -> Flow -> HiFT in upstream order (LiveSession._run_talker + SlidingSpeechDecoder), one WRITE per call:
    cond prefill, then `write_tokens` Talker steps produced lazily inside SlidingSpeechDecoder.feed (it decodes a
    Flow -> HiFT block whenever hop + lookahead tokens are pending, while the Talker waits), then flush_write."""
    name = 'speech'

    def __init__(self, talker, flow, ov_hift, write_tokens=48, prompt_tokens=50, ode_steps=5, context_sec=10.,
                 anchor_sec=0., seed=5, hift_async=False, max_pending=4, pcm_sink=None,
                 flow_context_sec=None, hift_affinity=None):
        """hift_async (LIV-013): the decoder's HiFT calls go to runtime.async_hift.AsyncHiFT (own thread, same call
        order / arguments -> identical audio), overlapping the next WRITE's Talker / Flow.  pcm_sink: list that
        receives every emitted pcm block in order (tests).
        flow_context_sec (LIV-015): overrides only dec.capacity (= round(flow_context_sec * 25)), leaving HiFT at
        context_sec.  hift_affinity (LIV-015): CPU core list/ranges for AsyncHiFT worker thread."""
        super().__init__()
        import functools
        from inference.acoustic_window import SlidingSpeechDecoder, VoiceReference
        from bench.vocoder_parity import decoder_host_cls, smooth_mel
        self.tk = talker                                   # TalkerWorker (its graph / prefill diagnosis)
        self.flow, self.hift = flow, ov_hift
        self.compile_sec = dict(talker=talker.compile_sec, flow=flow.compile_sec.get('total'),
                                hift={str(k): v for k, v in ov_hift.compile_sec.items()})
        self.write_tokens = int(write_tokens)
        self.rng = np.random.default_rng(seed)
        self.vocab = int(flow.meta['vocab_size'])
        self.ref = VoiceReference(0, 0, self.rng.standard_normal(192).astype(np.float32),
                                  self.rng.integers(0, self.vocab, prompt_tokens),
                                  torch.from_numpy(smooth_mel(2 * prompt_tokens, self.rng).T[None].copy()))
        self.host = decoder_host_cls()(flow, ov_hift)
        self.dec = SlidingSpeechDecoder(self.host, context_sec=context_sec, ode_steps=ode_steps, anchor_sec=anchor_sec)
        self.flow_context_sec = flow_context_sec
        if flow_context_sec is not None:
            self.dec.capacity = max(1, int(round(float(flow_context_sec) * 25)))
        self.chain = dict(writes=0, blocks=0, samples=0)
        inf0 = flow.inference

        @functools.wraps(inf0)                             # SI._flow_infer inspects the signature (via __wrapped__)
        def timed_inference(*a, **k):
            t0 = time.perf_counter()
            try:
                return inf0(*a, **k)
            finally:
                self.add('flow_ms', time.perf_counter() - t0)
        flow.inference = timed_inference
        feed0 = self.dec.hift.feed

        def timed_feed(*a, **k):
            t0 = time.perf_counter()
            try:
                return feed0(*a, **k)
            finally:
                self.add('hift_ms', time.perf_counter() - t0)
        self.dec.hift.feed = timed_feed
        self.pcm_sink = pcm_sink
        self.hift_async = bool(hift_async)
        self.hift_affinity = hift_affinity
        self.ah = None
        self._hift_busy = {}
        if self.hift_async:
            from runtime.async_hift import AsyncHiFT
            self.ah = AsyncHiFT(self.dec.hift, emit=self._emit, max_pending=max_pending, on_done=self._done,
                                affinity=hift_affinity)
            self.dec.hift = self.ah

    def _done(self, tag, t_sub, t_start, t_end, n, tail):
        """AsyncHiFT worker callback (its thread): queue wait, per-WRITE HiFT busy time, audio-ready latency."""
        self.add('hift_queue_ms', t_start - t_sub)
        w, t_write = tag
        self._hift_busy[w] = self._hift_busy.get(w, 0.0) + (t_end - t_start)
        if tail:
            self.add('hift_write_ms', self._hift_busy.pop(w))
            self.add('audio_ready_ms', t_end - t_write)          # WRITE start -> its last sample rendered
            self.add('hift_lag_ms', t_end - t_sub)               # producer finished the WRITE -> audio complete

    def _tokens(self):
        tk = self.tk
        for _ in range(self.write_tokens):
            x = torch.from_numpy(tk.emb[tk.rng.integers(0, tk.n_speech)][None, None])
            a = time.perf_counter()
            tk.g.step(x)
            self.add('step_ms', time.perf_counter() - a)
            yield int(self.rng.integers(0, self.vocab))

    def _emit(self, pcm):
        n = int(pcm.shape[-1])
        self.chain['samples'] += n
        if self.pcm_sink is not None and n:
            self.pcm_sink.append(pcm.detach().clone())

    def one(self):
        t0 = time.perf_counter()
        if self.ah is not None:
            self.ah.tag = (self.chain['writes'], t0)
            w0 = self.ah.stats['wait_sec']
        else:
            h0 = len(self.samples.get('hift_ms', []))
        if self.record_trace:
            p0 = len(self.samples.get('prefill_ms', []))
            s0 = len(self.samples.get('step_ms', []))
            f0 = len(self.samples.get('flow_ms', []))
            pos0 = int(self.tk.g.pos)
            w_idx = self.chain['writes']
        self.tk.cond_prefill()
        for k in ('prefill_ms', 'prefill_fresh_ms', 'prefill_wrap_ms', 'reset_ms',
                  'prefill_mask_ms', 'prefill_in_ms', 'prefill_infer_ms', 'prefill_out_ms'):  # move into this worker
            v = self.tk.samples.pop(k, [])
            if v:
                self.samples.setdefault(k, []).extend(v)
        b0 = self.dec.blocks
        self.dec.feed(self._tokens(), self.ref, self._emit)
        self.dec.flush_write(self._emit)
        self.chain['writes'] += 1
        self.chain['blocks'] += self.dec.blocks - b0
        dt = time.perf_counter() - t0
        self.add('write_ms', dt)
        if self.record_trace:
            pf = self.samples.get('prefill_ms', [])[p0:]
            st = self.samples.get('step_ms', [])[s0:]
            fl = self.samples.get('flow_ms', [])[f0:]
            self.trace.append(dict(
                w=w_idx,
                pos=pos0,
                gap_ms=round(self._last_gap_s * 1000, 1) if self._last_gap_s is not None else None,
                gap_pings=self._last_gap_pings if self.keepalive is not None else None,
                prefill_ms=round(sum(pf) * 1000, 2) if pf else None,
                step_p50_ms=round(float(np.median(st)) * 1000, 2) if st else None,
                step_max_ms=round(max(st) * 1000, 2) if st else None,
                flow_ms=round(sum(fl) * 1000, 2) if fl else None,
                write_ms=round(dt * 1000, 2),
            ))
        if self.ah is not None:
            self.add('hift_wait_ms', self.ah.stats['wait_sec'] - w0)    # producer blocked on a full HiFT queue
        else:                                                            # serial: audio is complete at WRITE end
            self.add('audio_ready_ms', dt)
            self.add('hift_write_ms', sum(self.samples.get('hift_ms', [])[h0:]))

    def drain(self):
        if self.ah is not None:
            self.ah.drain()

    def take(self):
        self.drain()                                     # every queued HiFT block rendered and counted
        wall = self.pace['wall']
        out = super().take()
        out['_prefill'] = self.tk.take()['_prefill']
        c, self.chain = self.chain, dict(writes=0, blocks=0, samples=0)
        audio = c['samples'] / 24000.0
        out['_chain'] = dict(writes=c['writes'], write_tokens=self.write_tokens, flow_hift_blocks=c['blocks'],
                             audio_sec=round(audio, 2), hift_device=self.hift.device,
                             flow_device=self.flow.estimator.device, hift_async=self.hift_async,
                             flow_capacity=int(self.dec.capacity), flow_context_sec=self.flow_context_sec,
                             wall_sec=round(wall, 2),
                             audio_x_realtime=round(audio / wall, 3) if wall else None,
                             writes_per_sec=round(c['writes'] / wall, 3) if wall else None)
        if self.ah is not None:
            st = self.ah.stats
            out['_chain'].update(hift_blocks=st['blocks'], hift_max_queue=st['max_queue'],
                                 hift_max_pending=self.ah.q.maxsize,
                                 hift_affinity=self.hift_affinity,
                                 hift_affinity_applied=self.ah.affinity_applied)
            self.ah.stats = dict(blocks=0, wait_sec=0.0, max_queue=0)
        return out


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
        elif w.name == 'speech' and getattr(w, 'hift_async', False):
            v, h = st.get('write_ms', {}).get('p95'), st.get('hift_write_ms', {}).get('p95')
            if v is None:
                continue
            out[w.name] = dict(cost_ms=round(max(v, h or 0.0), 1),
                               formula=f'max(write_ms p95 {v}, hift_write_ms p95 {h}) (async HiFT: two pipelined '
                                       f'stages, the slower one bounds the throughput)')
        else:
            key = dict(thinker='round_ms', flow='call_ms', hift='feed_ms', encoder='chunk_ms', speech='write_ms')[w.name]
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
    ap.add_argument('--flow_buckets', nargs='+', default=None,
                    help='static buckets (eager), "dyn", or "lazy" [candidates] = compile on first use (LIV-015); '
                         'default: all IR-meta buckets, eager')
    ap.add_argument('--hift_ir', default=None)
    ap.add_argument('--hift_device', default=DEFAULT_PLACEMENT['hift'], help='default CPU (LIV-011)')
    ap.add_argument('--hift_buckets', nargs='+', default=None,
                    help='static buckets (eager), "dyn", or "lazy" [candidates] (LIV-015); default: all IR meta, eager')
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
    # LIV-011
    ap.add_argument('--chain', action='store_true', help='Talker -> Flow -> HiFT in upstream order (one worker)')
    ap.add_argument('--write_tokens', type=int, default=None,
                    help='--chain: speech tokens per WRITE (default chunk_ms / 40: 48 at 1920, 64 at 2560)')
    ap.add_argument('--talker_cond_len', type=int, default=17, help='cond prefill length')
    ap.add_argument('--talker_reset_at_wrap', action='store_true',
                    help='= --talker_wrap reset (reset the Talker graph before a prefill that would wrap the ring)')
    ap.add_argument('--no_reset_at_wrap', action='store_true', help='= --talker_wrap steps (LIV-011 name)')
    # LIV-013
    ap.add_argument('--talker_wrap', default=None, choices=['split2', 'steps', 'reset'],
                    help='ring-wrap prefill: split2 (default since LIV-013: <= 2 pieces at the ring boundary), steps '
                         '(upstream: room + single steps), reset (reset the graph before a wrapping prefill); '
                         '--talker_reset_at_wrap = reset, --no_reset_at_wrap = steps (kept for old commands)')
    ap.add_argument('--hift_async', action='store_true',
                    help='--chain: HiFT in its own thread (runtime/async_hift.py), overlapping the next WRITE')
    ap.add_argument('--hift_max_pending', type=int, default=4, help='--hift_async: queued HiFT blocks before the '
                                                                   'producer blocks')
    ap.add_argument('--gpu_priority', action='store_true', help='MODEL_PRIORITY: Talker HIGH, Flow / HiFT LOW')
    for w in ('talker', 'flow', 'hift'):
        ap.add_argument(f'--{w}_priority', default=None, choices=['HIGH', 'MEDIUM', 'LOW'])
    for w in ('thinker', 'talker', 'flow', 'hift', 'encoder'):
        ap.add_argument(f'--{w}_config', nargs='*', default=None, help='extra compile config KEY=VALUE')
    ap.add_argument('--flow_precision', default=None, choices=['f16', 'f32'])
    ap.add_argument('--hift_precision', default=None, choices=['f16', 'f32'])
    # LIV-015
    ap.add_argument('--chain_preroll', default='auto',
                    help='--chain: WRITEs run before the warmup (compiles lazy buckets); auto = enough to fill the Flow '
                         'context when a bucket set is lazy, else 0')
    ap.add_argument('--thinker_L', default='10', help='multi-token forward per Thinker round: N or auto (chunk_ms/80+2)')
    ap.add_argument('--allow_chunk_mismatch', action='store_true',
                    help='run although the encoder IR chunk differs from --chunk_ms (pacing tests only)')
    ap.add_argument('--mem_period', type=float, default=0.2, help='system available-memory sampling period (s)')
    ap.add_argument('--flow_context_sec', type=float, default=None,
                    help='Flow left context sec (overrides SlidingSpeechDecoder.capacity only; ~7.9 fits T600 at 1920, '
                         '~7.4 at 2560)')
    ap.add_argument('--profile_prefill', action='store_true',
                    help='break down Talker cond prefill into mask/in/infer/out ms')
    ap.add_argument('--hift_affinity', default=None,
                    help='CPU core list/ranges for AsyncHiFT worker thread (e.g. 8-15 or 0,2,4)')
    ap.add_argument('--torch_threads', type=int, default=None,
                    help='set torch.set_num_threads(N) before compiling/running')
    # LIV-017
    ap.add_argument('--gpu_keepalive_ms', type=float, default=0.0,
                    help='LIV-017: idle-only GPU keepalive ping interval ms during pacing waits; 0 = off')
    ap.add_argument('--gpu_keepalive_dim', type=int, default=512,
                    help='LIV-017: square matmul dim for GPU keepalive op')
    ap.add_argument('--gpu_keepalive_guard_ms', type=float, default=25.0,
                    help='LIV-019: stop firing keepalive pings within this many ms of deadline (default 25 ms)')
    ap.add_argument('--gpu_keepalive_sync', action='store_true',
                    help='LIV-019: force synchronous keepalive pings (default: async wait_for, zero overshoot)')
    ap.add_argument('--trace', action='store_true',
                    help='LIV-017: record per-WRITE trace (gap_ms, prefill_ms, step_p50/max, flow_ms, write_ms)')
    a = ap.parse_args()
    if a.torch_threads is not None:
        torch.set_num_threads(int(a.torch_threads))
    if a.write_tokens is None:
        a.write_tokens = int(round(a.chunk_ms / 40.0))
    a.thinker_L = int(round(a.chunk_ms / 80.0)) + 2 if str(a.thinker_L).lower() == 'auto' else int(a.thinker_L)
    if a.talker_wrap is None:
        a.talker_wrap = 'reset' if a.talker_reset_at_wrap else ('steps' if a.no_reset_at_wrap else 'split2')
    if a.hift_async and not a.chain:
        raise SystemExit('--hift_async needs --chain')
    if a.gpu_priority:
        a.talker_priority = a.talker_priority or 'HIGH'
        a.flow_priority = a.flow_priority or 'LOW'
        a.hift_priority = a.hift_priority or 'LOW'
    import openvino as ov
    from bench.memwatch import MemWatch, apply as judge_timing
    watch = MemWatch(period=a.mem_period).start('run')
    core = ov.Core()
    res = dict(ov=ov.__version__, devices=device_names(core), args=vars(a), timing_valid=a.timing_valid,
               torch_threads=int(torch.get_num_threads()),
               mode=('chain_' if a.chain else '') + ('paced' if a.paced else (
                   'talker_paced' if a.talker_period_ms else 'full_speed')))
    res['priority'], res['compile_configs'] = {}, {}

    def cfg(d, who=None):
        c = compile_config(core, d, turbo=not a.no_turbo)[0]
        if d.startswith('CPU') and who in ('flow', 'hift'):
            c['INFERENCE_PRECISION_HINT'] = 'f32'
        prec = getattr(a, f'{who}_precision', None) if who in ('flow', 'hift') else None
        if prec:
            c['INFERENCE_PRECISION_HINT'] = prec
        pr = getattr(a, f'{who}_priority', None) if who in ('talker', 'flow', 'hift') else None
        if pr:
            try:
                ok = 'MODEL_PRIORITY' in core.get_property(d, 'SUPPORTED_PROPERTIES')
            except Exception:                                # noqa: BLE001
                ok = False
            if ok:
                c['MODEL_PRIORITY'] = pr
            res['priority'][who] = dict(device=d, priority=pr, applied=ok)
        c.update(parse_kv(getattr(a, f'{who}_config', None)) if who else {})
        res['compile_configs'][who or d] = {k: str(v) for k, v in c.items()}
        return c
    from runtime.buckets import parse_buckets
    fb, flazy = parse_buckets(a.flow_buckets)
    hb, hlazy = parse_buckets(a.hift_buckets)
    workers = []
    if a.thinker_ir:
        workers.append(ThinkerWorker(a.thinker_ir, a.thinker_device, cfg(a.thinker_device, 'thinker'), core, a.n1,
                                     L=a.thinker_L))
        workers[-1].device = a.thinker_device
    hift = None
    if a.hift_ir:
        if not a.model_dir:
            raise SystemExit('--hift_ir needs --model_dir')
        from export.upstream_load import load_flow_hift
        _, hift, _, _ = load_flow_hift(a.model_dir, keep=('hift',))
    if a.chain:
        if not (a.talker_ir and a.flow_ir and a.hift_ir):
            raise SystemExit('--chain needs --talker_ir --flow_ir --hift_ir (+ --model_dir)')
        from runtime.ov_flow import OVFlow
        from runtime.ov_hift import OVHiFT
        lens = [x if x == 'dyn' else int(x) for x in a.talker_lens] if a.talker_lens else None
        tk = TalkerWorker(a.talker_ir, a.talker_device, cfg(a.talker_device, 'talker'), core, lens,
                          cond_len=a.talker_cond_len, wrap=a.talker_wrap, profile_prefill=a.profile_prefill)
        t0 = time.perf_counter()
        fl = OVFlow(a.flow_ir, a.flow_device, config=cfg(a.flow_device, 'flow'), core=core, buckets=fb, lazy=flazy)
        oh = OVHiFT(a.hift_ir, hift, a.hift_device, config=cfg(a.hift_device, 'hift'), core=core,
                    buckets=hb, lazy=hlazy)
        res['chain_decoder_compile_sec'] = round(time.perf_counter() - t0, 2)
        workers.append(SpeechChainWorker(tk, fl, oh, write_tokens=a.write_tokens, hift_async=a.hift_async,
                                         max_pending=a.hift_max_pending, flow_context_sec=a.flow_context_sec,
                                         hift_affinity=a.hift_affinity))
        workers[-1].device = a.talker_device
        res['talker_max_len'] = tk.max_len
        res['chain_devices'] = dict(talker=a.talker_device, flow=a.flow_device, hift=a.hift_device)
    else:
        if a.talker_ir:
            lens = [x if x == 'dyn' else int(x) for x in a.talker_lens] if a.talker_lens else None
            workers.append(TalkerWorker(a.talker_ir, a.talker_device, cfg(a.talker_device, 'talker'), core, lens,
                                        prefill_every=a.talker_prefill_every, cond_len=a.talker_cond_len,
                                        wrap=a.talker_wrap, profile_prefill=a.profile_prefill))
            workers[-1].device = a.talker_device
            res['talker_max_len'] = workers[-1].max_len
        if a.flow_ir:
            workers.append(FlowWorker(a.flow_ir, a.flow_device, cfg(a.flow_device, 'flow'), core,
                                      buckets=fb, lazy=flazy, new_tokens=a.write_tokens,
                                      flow_context_sec=a.flow_context_sec))
            workers[-1].device = a.flow_device
        if a.hift_ir:
            workers.append(HiftWorker(a.hift_ir, a.hift_device, cfg(a.hift_device, 'hift'), core, hift,
                                      buckets=hb, lazy=hlazy, block=int(round(a.chunk_ms / 20.0))))
            workers[-1].device = a.hift_device
    if a.encoder_ir:
        workers.append(EncoderWorker(a.encoder_ir, a.encoder_device, cfg(a.encoder_device, 'encoder'), core))
        workers[-1].device = a.encoder_device
        if workers[-1].chunk_ms and workers[-1].chunk_ms != int(round(a.chunk_ms)) and not a.allow_chunk_mismatch:
            raise SystemExit(f'--encoder_ir was exported for chunk_ms={workers[-1].chunk_ms}, --chunk_ms {a.chunk_ms} '
                             f'(export.export_encoder --chunk_ms {int(a.chunk_ms)})')
        res['encoder_chunk_ms'] = workers[-1].chunk_ms
    if len(workers) < 2 and not a.chain:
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
    ka = None
    if a.gpu_keepalive_ms and a.gpu_keepalive_ms > 0:
        ka_target = (next((w for w in workers if w.name == 'speech'), None) if a.chain
                     else next((w for w in workers if w.name == 'talker' and w.device.startswith('GPU')), None))
        if ka_target is None:
            ka_target = next((w for w in workers if w.device.startswith('GPU')), None)
        if ka_target is not None:
            from runtime.gpu_keepalive import GPUKeepAlive
            ka = GPUKeepAlive(device=ka_target.device, core=core, interval_ms=a.gpu_keepalive_ms,
                              dim=a.gpu_keepalive_dim, guard_ms=a.gpu_keepalive_guard_ms,
                              async_ping=not a.gpu_keepalive_sync)
            ka_target.keepalive = ka
            res['gpu_keepalive'] = dict(worker=ka_target.name, device=ka_target.device,
                                        interval_ms=a.gpu_keepalive_ms, dim=a.gpu_keepalive_dim,
                                        guard_ms=a.gpu_keepalive_guard_ms,
                                        async_ping=ka.async_ping,
                                        compile_config=ka.compile_config,
                                        compile_sec=ka.compile_sec)
    if a.trace:
        for w in workers:
            w.record_trace = True
    res['compile_sec'] = {w.name: w.compile_sec for w in workers}
    res['devices_used'] = {w.name: w.device for w in workers}
    res['pacing'] = {w.name: dict(period_ms=round(w.period * 1000, 2), offset_ms=round(w.offset * 1000, 1),
                                  yield_ms=round(w.yield_s * 1000, 2)) for w in workers}
    res['thinker_L'] = a.thinker_L if a.thinker_ir else None
    res['write_tokens'] = a.write_tokens
    decoders = {}
    for w in workers:
        if w.name == 'speech':
            decoders = dict(flow=w.flow.estimator, hift=w.hift)
        elif w.name == 'flow':
            decoders['flow'] = w.f.estimator
        elif w.name == 'hift':
            decoders['hift'] = w.h
    snap = lambda: {k: sorted(map(str, d.compiled)) for k, d in decoders.items()}     # noqa: E731
    pre = 0
    sp = next((w for w in workers if w.name == 'speech'), None)
    if sp is not None:
        if str(a.chain_preroll).lower() == 'auto':
            pre = (int(np.ceil(sp.dec.capacity / max(1, a.write_tokens))) + 2) if (flazy or hlazy) else 0
        else:
            pre = int(a.chain_preroll)
        t0 = time.perf_counter()
        for _ in range(pre):
            sp.one()
        sp.drain()
        sp.take()
        res['chain_preroll'] = dict(writes=pre, sec=round(time.perf_counter() - t0, 2))
    run_phase(workers, a.warmup)                        # warm every graph / bucket once, discarded
    before = snap()
    res['buckets_after_warmup'] = before
    if 'hift' in decoders:
        props_keys = ('INFERENCE_NUM_THREADS', 'SCHEDULING_CORE_TYPE', 'NUM_STREAMS',
                      'PERFORMANCE_HINT', 'INFERENCE_PRECISION_HINT', 'EXECUTION_DEVICES')
        hprops = {}
        for bk, cm in decoders['hift'].compiled.items():
            d = {}
            for pk in props_keys:
                try:
                    d[pk] = str(cm.get_property(pk))
                except Exception:                        # noqa: BLE001
                    pass
            hprops[str(bk)] = d
        res['hift_compiled_properties'] = hprops
    enc_w = next((w for w in workers if w.name == 'encoder'), None)
    if enc_w is not None:
        props_keys = ('INFERENCE_NUM_THREADS', 'SCHEDULING_CORE_TYPE', 'NUM_STREAMS',
                      'PERFORMANCE_HINT', 'EXECUTION_DEVICES')
        eprops = {}
        cm = enc_w.enc.compiled['model']
        for pk in props_keys:
            try:
                eprops[pk] = str(cm.get_property(pk))
            except Exception:                            # noqa: BLE001
                pass
        res['encoder_compiled_properties'] = eprops
    watch.begin('timed')
    try:
        solo = {}
        for w in workers:
            solo.update(run_phase([w], a.seconds))
        conc = run_phase(workers, a.seconds)
    finally:
        watch.end('timed')
        if ka is not None:
            ka.close()
    after = snap()
    res['buckets'] = {k: d.bucket_report() for k, d in decoders.items()}
    res['buckets_compiled_in_timed'] = {k: sorted(set(after[k]) - set(before[k])) for k in after
                                        if set(after[k]) - set(before[k])}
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
    watch.stop()
    judge_timing(res, watch, a.timing_valid)
    if res['buckets_compiled_in_timed']:
        res['timing_notes'] = [f'bucket compiled inside a timed phase: {res["buckets_compiled_in_timed"]}']
    print(json.dumps(dict(slowdown=slow, budget=budget, timing_valid=res['timing_valid'],
                          timing_valid_reason=res['timing_valid_reason'], buckets=res['buckets']), indent=1))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=1, default=str)
    print('wrote', a.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
