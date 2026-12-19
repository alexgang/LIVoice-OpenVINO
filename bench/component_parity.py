"""LIV-007: Encoder / Talker(+Bridge) component parity (OV vs upstream torch CPU fp32) and per-call latency.

    python -m bench.component_parity encoder --ir_dir ir/encoder_c1920 --device NPU --out results/x.json \
        [--model_dir models/LIVoice-Simul-4B] [--wav a.wav b.wav | --items results/liv002_items.jsonl] \
        [--seconds 60] [--chunks 40] [--thinker_ms 1320.8] [--skip_acc | --skip_speed] [--cache_dir D] [--no_turbo]
    python -m bench.component_parity talker --ir_dir ir/talker_int8 --device GPU.0 --out results/y.json \
        [--model_dir ...] [--steps 400] [--prompt_len 50] [--lens 1 16] [--skip_acc | --skip_speed] [--no_self_check]

Accuracy (needs --model_dir; loads the upstream model on CPU fp32, keeps only the component; no timing gate):
  encoder: stream the mel through OV and upstream SI.encode_audio_chunk chunk by chunk (chunk_ms of the IR),
           cosine per output frame -> per chunk min/mean; > 15 s of audio exercises the sliding-window ring.
  talker:  [sos] + prompt, then WRITE segments: random thinker hidden + random text ids -> upstream bridge
           (SI._fuse_talker_condition) vs OV bridge (cosine), the upstream cond is prefilled into BOTH graphs,
           then greedy decoding teacher-forced with the reference's tokens (speech tokens + fill, like
           stream_generate); per call hidden cosine (min over positions) and top-1 agreement of llm_decoder logits.
           Reference = upstream TalkerDecodeGraph (ring + pin_sos, same max_len) with eager CPU steps.
Speed (OV only, synthetic inputs; hold MACHINE_LOCK and pass --timing_valid):
  encoder: per-chunk wall time of OVVoxtralEncoder.__call__ (host inputs + infer + output), first call separate;
           budget: chunk_ms - thinker_ms - encoder p95 (encoder and Thinker run serially if on the same device).
  talker:  step (L=1) / prefill / bridge wall times; state handoff between graph lengths timed separately and
           removed from step/prefill samples; real-time margin = 40 ms (25 Hz speech tokens) / step p95.
NPU talker: talker_self_check against OV CPU f32 is run and reported (bench does not fall back).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UPSTREAM = os.path.join(ROOT, 'third_party', 'LIVoice-Simul')
for _p in (ROOT, UPSTREAM):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from runtime.devices import compile_config, device_names  # noqa: E402

SPEECH_TOKEN_MS = 40.0


def rss_mb():
    try:
        import psutil
        return round(psutil.Process().memory_info().rss / 2**20, 1)
    except Exception:                                    # noqa: BLE001
        return None


def stats(ts_sec):
    a = np.asarray(ts_sec, dtype=np.float64) * 1000
    if not len(a):
        return dict(n=0)
    return dict(p50=round(float(np.percentile(a, 50)), 2), p95=round(float(np.percentile(a, 95)), 2),
                max=round(float(a.max()), 2), mean=round(float(a.mean()), 2), n=int(len(a)))


def cos_rows(a, b):
    a, b = np.asarray(a, np.float64).reshape(-1, a.shape[-1]), np.asarray(b, np.float64).reshape(-1, b.shape[-1])
    return (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-12)


def summarize_cos(per_call_min):
    c = np.asarray(per_call_min)
    if not len(c):
        return {}
    return dict(cos_min=round(float(c.min()), 5), cos_p01=round(float(np.percentile(c, 1)), 5),
                cos_mean=round(float(c.mean()), 5), n=int(len(c)))


# ============================================================================== encoder
def synthetic_mel(n_mel, frames, rng):
    """Smooth random log-mel-like features in Voxtral's normalized range (speed runs / no wav)."""
    x = rng.standard_normal((n_mel, frames)).astype(np.float32)
    k = np.ones(5, np.float32) / 5
    x = np.stack([np.convolve(r, k, mode='same') for r in x])
    return np.clip(x * 0.6 - 0.2, -1.0, 1.5).astype(np.float32)


def load_mel(model_dir, wavs, seconds):
    from inference.infer_s2st import load_wav16
    from model.base_model import VoxtralAudioProcessor
    from model.voxtral_compat import VoxtralFeatureExtractor
    proc = VoxtralAudioProcessor(VoxtralFeatureExtractor.from_pretrained(model_dir))
    wav = np.concatenate([load_wav16(w) for w in wavs])
    need = int(seconds * 16000)
    if wav.size < need:
        wav = np.tile(wav, int(np.ceil(need / wav.size)))
    return proc(wav[:need]).numpy()


def run_encoder(opt, ref=None, mel=None, rng=None, core=None):
    """opt: ir_dir, device, config, seconds, chunks, thinker_ms, skip_acc, skip_speed.  ref: (backend, audio_proj)."""
    import openvino as ov
    from runtime.ov_encoder import OVVoxtralEncoder, compile_encoder
    rng = rng if rng is not None else np.random.default_rng(0)
    core = core or ov.Core()
    t0 = time.perf_counter()
    comp = compile_encoder(opt['ir_dir'], opt['device'], opt.get('config'), core)
    meta = comp['meta']
    res = dict(component='encoder', compile_sec=round(time.perf_counter() - t0, 2), rss_after_compile_mb=rss_mb(),
               meta={k: meta[k] for k in ('chunk_ms', 'chunk_mel', 'enc_frames', 'out_frames', 'out_dim',
                                          'window', 'ring_slots', 'num_layers', 'with_proj', 'weights')})
    T, n_mel = meta['chunk_mel'], meta['num_mel_bins']
    if mel is None:
        mel = synthetic_mel(n_mel, int(opt.get('seconds', 60) * 100), rng)
    res['mel_frames'] = int(mel.shape[1])
    if not opt.get('skip_acc') and ref is not None:
        from model.base_model import VoxtralStreamCache
        be, proj = ref
        enc = OVVoxtralEncoder(compiled=comp)
        cache = VoxtralStreamCache()
        per_min, per_mean, tref = [], [], []
        with torch.no_grad():
            for s in range(0, mel.shape[1], T):
                m = torch.from_numpy(mel[None, :, s:s + T])
                a = time.perf_counter()
                want, cache = be.encode_audio_chunk(m, cache)
                if want.size(1) and proj is not None:
                    want = proj(want)
                tref.append(time.perf_counter() - a)
                got = enc(m)
                if want.size(1):
                    c = cos_rows(got.numpy()[0], want.numpy()[0])
                    per_min.append(float(c.min()))
                    per_mean.append(float(c.mean()))
        res['accuracy'] = dict(summarize_cos(per_min), frame_cos_mean=round(float(np.mean(per_mean)), 5),
                               chunks=len(per_min), per_chunk_min=[round(c, 5) for c in per_min],
                               ring_wrapped=bool(enc.pos > meta['ring_slots']))
        res['torch_ref_chunk_ms'] = stats(tref)
        print('[acc] encoder', json.dumps({k: v for k, v in res['accuracy'].items() if k != 'per_chunk_min'}))
    if not opt.get('skip_speed'):
        enc = OVVoxtralEncoder(compiled=comp)
        n = int(opt.get('chunks', 40))
        blocks = [mel[:, (i * T) % max(1, mel.shape[1] - T):][:, :T] for i in range(n + 1)]
        blocks = [b if b.shape[1] == T else synthetic_mel(n_mel, T, rng) for b in blocks]
        a = time.perf_counter()
        enc(blocks[0])
        first = time.perf_counter() - a
        ts = []
        for b in blocks[1:]:
            a = time.perf_counter()
            enc(b)
            ts.append(time.perf_counter() - a)
        st = stats(ts)
        sp = dict(chunk_ms=st, first_call_ms=round(first * 1000, 2), infer_sec_total=round(enc.stats['sec'], 3),
                  frames_seen=enc.pos)
        thinker_ms = opt.get('thinker_ms')
        bud = dict(chunk_ms=meta['chunk_ms'], encoder_p95_ms=st['p95'], thinker_ms=thinker_ms)
        if thinker_ms:
            bud['headroom_serial_ms'] = round(meta['chunk_ms'] - thinker_ms - st['p95'], 1)
            bud['fits_serial'] = bud['headroom_serial_ms'] > 0
        sp['budget'] = bud
        res['speed'] = sp
        print('[speed] encoder', json.dumps(sp))
    res['rss_peak_mb'] = rss_mb()
    return res


# ============================================================================== talker
def _cpu_graph_cls():
    from model.model_si import TalkerDecodeGraph

    class CpuTalkerGraph(TalkerDecodeGraph):
        """Upstream graph with the CUDA-graph replay replaced by the same eager _forward."""

        def step(self, x):
            self._check(1)
            h = self._forward(x, torch.tensor([self.pos]))
            self.pos += 1
            return h

    return CpuTalkerGraph


def talker_accuracy(comp, ref, opt, rng, bridge=None):
    """ref: dict(talker=SITalker-like, fuse=callable(bridge_hidden, text_hidden) or None,
    text_embed=callable(ids)->[1,T,Dth] or None, bridge_dim=int)."""
    from runtime.ov_talker import OVTalkerDecodeGraph
    talker = ref['talker']
    meta = comp['meta']
    M = meta['max_len']
    g_ref = _cpu_graph_cls()(talker, max_len=M, ring=True, pin_sos=True)
    g_ov = OVTalkerDecodeGraph(compiled=comp, ring=True, pin_sos=True, on_nan='raise')
    emb_w = talker.speech_embedding.weight
    head = talker.llm_decoder
    n_speech, fill, eos = meta['speech_token_size'], meta['fill_token'], meta['eos_token']
    allow = torch.full((head.out_features,), float('-inf'))
    allow[:n_speech] = 0
    allow[fill] = 0
    cos_calls, top1, br_cos, kinds = [], [], [], []
    steps_target = int(opt.get('steps', 300))
    seg_max = int(opt.get('seg_max', 60))
    Dth = ref.get('bridge_dim')

    def both(x):
        kind = 'step' if x.size(1) == 1 else 'prefill'
        h_r = (g_ref.step(x) if kind == 'step' else g_ref.prefill(x)).clone()
        h_o = g_ov.step(x) if kind == 'step' else g_ov.prefill(x)
        c = cos_rows(h_o.numpy()[0], h_r.numpy()[0])
        cos_calls.append(float(c.min()))
        kinds.append(kind)
        lr, lo = head(h_r[:, -1])[0] + allow, head(h_o[:, -1].to(h_r.dtype))[0] + allow
        top1.append(int(lr.argmax()) == int(lo.argmax()))
        return int(lr.argmax())

    n_steps, n_seg, stops = 0, 0, dict(fill=0, cap=0)
    with torch.inference_mode():
        pieces = [talker.sos_embed(torch.float32, 'cpu')]
        pl = int(opt.get('prompt_len', 50))
        if pl:
            pieces.append(emb_w[torch.from_numpy(rng.integers(0, n_speech, pl))][None])
        pending = torch.cat(pieces, dim=1)
        while n_steps < steps_target:
            T = int(rng.integers(4, 25))
            if ref.get('fuse') is not None and Dth:
                bh = torch.from_numpy(rng.standard_normal((1, T, Dth)).astype(np.float32))
                th = ref['text_embed'](torch.from_numpy(rng.integers(0, ref.get('text_vocab', 1000), (1, T))))
                cond = ref['fuse'](bh, th).float()
                if bridge is not None:
                    br_cos.append(float(cos_rows(bridge(bh, th).numpy()[0], cond.numpy()[0]).min()))
            else:
                cond = torch.from_numpy(rng.standard_normal((1, T, meta['hidden_size'])).astype(np.float32))
            tok = both(torch.cat([pending, cond], dim=1))
            pending = None
            n_seg += 1
            for _ in range(seg_max):
                if tok == fill:
                    stops['fill'] += 1
                    break
                tok = both(emb_w[tok].reshape(1, 1, -1).float())
                n_steps += 1
            else:
                stops['cap'] += 1
                pending = emb_w[tok].reshape(1, 1, -1).float()
            if pending is None:
                pending = torch.zeros(1, 0, meta['hidden_size'])
        x = torch.cat([pending, talker.task_embed(torch.float32, 'cpu')], dim=1) if hasattr(talker, 'task_embed') \
            else pending
        if x.size(1):
            both(x)
    k = np.asarray(kinds)
    c = np.asarray(cos_calls)
    out = dict(summarize_cos(c), step=summarize_cos(c[k == 'step']), prefill=summarize_cos(c[k == 'prefill']),
               top1_agree=round(float(np.mean(top1)), 4), segments=n_seg, seg_stops=stops, steps=n_steps,
               final_pos=g_ov.pos, ring_wrapped=bool(g_ov.pos > M), handoffs=g_ov.stats['handoffs'])
    if br_cos:
        out['bridge'] = summarize_cos(br_cos)
    return out


def talker_speed(comp, opt, rng, bridge=None):
    from runtime.ov_talker import OVTalkerDecodeGraph
    meta = comp['meta']
    ir = comp['ir_dir']
    emb = np.load(os.path.join(ir, 'speech_embedding.npy')).astype(np.float32)
    n_speech = meta['speech_token_size']
    g = OVTalkerDecodeGraph(compiled=comp, ring=True, pin_sos=True, on_nan='raise')
    D = meta['hidden_size']
    t_step, t_pref, l_pref, t_hand, t_br = [], [], [], [], []

    def timed(fn, x):
        h0 = g.stats['handoff_sec']
        a = time.perf_counter()
        fn(x)
        dt = time.perf_counter() - a
        dh = g.stats['handoff_sec'] - h0
        if dh > 0:
            t_hand.append(dh)
        return dt - dh

    pl = int(opt.get('prompt_len', 50))
    x0 = np.concatenate([emb[[meta['sos_token']]], emb[rng.integers(0, n_speech, pl)]])[None]
    a = time.perf_counter()
    g.prefill(torch.from_numpy(x0))
    first_prefill = time.perf_counter() - a
    steps, seg = int(opt.get('steps', 400)), int(opt.get('seg_steps', 40))
    Tc = int(opt.get('cond_len', 16))
    br_meta = meta.get('bridge')
    while len(t_step) < steps:
        if bridge is not None and br_meta:
            bh = torch.from_numpy(rng.standard_normal((1, Tc, br_meta['in_dim'])).astype(np.float32))
            th = torch.from_numpy(rng.standard_normal((1, Tc, br_meta['text_dim'])).astype(np.float32) * 0.02)
            a = time.perf_counter()
            cond = bridge(bh, th)
            t_br.append(time.perf_counter() - a)
        else:
            cond = torch.from_numpy(rng.standard_normal((1, Tc, D)).astype(np.float32))
        tok = emb[rng.integers(0, n_speech)][None, None]
        x = torch.cat([cond, torch.from_numpy(tok)], dim=1)       # cond segment + pending token, like stream_generate
        t_pref.append(timed(g.prefill, x))
        l_pref.append(int(x.size(1)))
        for _ in range(seg):
            t_step.append(timed(g.step, torch.from_numpy(emb[rng.integers(0, n_speech)][None, None])))
    st = stats(t_step)
    sp = dict(step_ms=st, prefill_ms=stats(t_pref), prefill_len=int(np.median(l_pref)),
              first_prefill_ms=round(first_prefill * 1000, 2), first_prefill_len=int(x0.shape[1]),
              handoff_ms=stats(t_hand), handoffs=g.stats['handoffs'], padded=g.stats['padded'],
              steps_per_graph={str(k): v for k, v in g.stats['steps'].items()}, final_pos=g.pos,
              ring_wrapped=bool(g.pos > meta['max_len']),
              tok_per_s=round(1000.0 / st['p50'], 1) if st.get('p50') else None,
              rt_margin_p95=round(SPEECH_TOKEN_MS / st['p95'], 2) if st.get('p95') else None)
    if t_br:
        sp['bridge_ms'] = stats(t_br)
    return sp


def run_talker(opt, ref=None, rng=None, core=None):
    """opt: ir_dir, device, config, steps, prompt_len, skip_acc, skip_speed, self_check."""
    import openvino as ov
    from runtime.ov_talker import OVTalkerBridge, _default_config, compile_talker, talker_self_check
    rng = rng if rng is not None else np.random.default_rng(0)
    core = core or ov.Core()
    t0 = time.perf_counter()
    comp = compile_talker(opt['ir_dir'], opt['device'], lens=opt.get('lens'), config=opt.get('config'), core=core)
    res = dict(component='talker', compiled_lens=sorted(comp['models']),
               compile_sec=dict(comp['compile_sec'], total=round(time.perf_counter() - t0, 2)))
    meta = comp['meta']
    res['meta'] = {k: meta[k] for k in ('max_len', 'lens', 'num_layers', 'hidden_size', 'num_key_value_heads',
                                        'head_dim', 'weights') if k in meta}
    bridge = None
    if meta.get('bridge'):
        t0 = time.perf_counter()
        bridge = OVTalkerBridge(opt['ir_dir'], opt.get('bridge_device') or opt['device'], core=core,
                                config=opt.get('bridge_config', opt.get('config')))
        res['compile_sec']['bridge'] = round(time.perf_counter() - t0, 2)
    res['rss_after_compile_mb'] = rss_mb()
    if opt.get('self_check'):
        ref_c = compile_talker(opt['ir_dir'], 'CPU', lens=(1,), config=_default_config('CPU'), core=core)
        res['self_check'] = talker_self_check(comp, ref_c)
        del ref_c
        print('[self_check]', json.dumps(res['self_check']))
    if not opt.get('skip_speed'):
        res['speed'] = talker_speed(comp, opt, rng, bridge)
        print('[speed] talker', json.dumps(res['speed']))
    if not opt.get('skip_acc') and ref is not None:
        res['accuracy'] = talker_accuracy(comp, ref, opt, np.random.default_rng(1), bridge)
        print('[acc] talker', json.dumps(res['accuracy']))
    res['rss_peak_mb'] = rss_mb()
    return res


# ============================================================================== CLI
def _wavs_from_items(path, ids):
    rows = [json.loads(line) for line in open(path, encoding='utf-8') if line.strip()]
    if ids:
        rows = [r for r in rows if r.get('id') in set(ids)]
    return [r['audio'] for r in rows]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('component', choices=['encoder', 'talker'])
    ap.add_argument('--ir_dir', required=True)
    ap.add_argument('--device', default='NPU')
    ap.add_argument('--out', required=True)
    ap.add_argument('--model_dir', default=None, help='needed for accuracy (upstream torch reference)')
    ap.add_argument('--skip_acc', action='store_true')
    ap.add_argument('--skip_speed', action='store_true')
    ap.add_argument('--cache_dir', default=None)
    ap.add_argument('--no_turbo', action='store_true')
    ap.add_argument('--timing_valid', default='unknown')
    ap.add_argument('--seed', type=int, default=0)
    # encoder
    ap.add_argument('--wav', nargs='*', default=None)
    ap.add_argument('--items', default=None, help='jsonl with "audio" paths (e.g. results/liv002_items.jsonl)')
    ap.add_argument('--item_ids', nargs='*', default=None)
    ap.add_argument('--seconds', type=float, default=60.0)
    ap.add_argument('--chunks', type=int, default=40)
    ap.add_argument('--thinker_ms', type=float, default=None, help='Thinker replay p95 per chunk on the same device')
    # talker
    ap.add_argument('--steps', type=int, default=400)
    ap.add_argument('--prompt_len', type=int, default=50)
    ap.add_argument('--lens', type=int, nargs='+', default=None,
                    help='compile only these exported lengths, e.g. 1 (prefill as single steps, no handoff) or 16 '
                         '(steps end-padded, no handoff); default = all exported')
    ap.add_argument('--bridge_device', default=None)
    ap.add_argument('--no_self_check', action='store_true')
    a = ap.parse_args()
    import openvino as ov
    core = ov.Core()
    cfg, info = compile_config(core, a.device, turbo=not a.no_turbo, cache_dir=a.cache_dir)
    out = dict(ov=ov.__version__, devices=device_names(core), args=vars(a), compile_config={k: str(v) for k, v in
                                                                                           cfg.items()},
               timing_valid=a.timing_valid, rss_start_mb=rss_mb(), **info)
    rng = np.random.default_rng(a.seed)
    need_ref = not a.skip_acc
    if need_ref and not a.model_dir:
        raise SystemExit('accuracy needs --model_dir (or pass --skip_acc)')
    opt = dict(vars(a), config=cfg)
    if a.component == 'encoder':
        ref, mel = None, None
        if need_ref:
            from export.upstream_load import load_si
            t0 = time.perf_counter()
            model = load_si(a.model_dir, 'float32', keep=('audio',))
            out['ref_load_sec'] = round(time.perf_counter() - t0, 1)
            ref = (model.audio_encoder, model.audio_proj)
        wavs = a.wav or (_wavs_from_items(a.items, a.item_ids) if a.items else None)
        if wavs:
            if not a.model_dir:
                raise SystemExit('--wav/--items need --model_dir (Voxtral feature extractor config)')
            mel = load_mel(a.model_dir, wavs, a.seconds)
            out['wavs'] = [os.path.basename(w) for w in wavs]
        res = run_encoder(opt, ref, mel, rng, core)
    else:
        ref = None
        if need_ref:
            from export.upstream_load import load_si
            t0 = time.perf_counter()
            model = load_si(a.model_dir, 'float32', keep=('talker',))
            out['ref_load_sec'] = round(time.perf_counter() - t0, 1)
            ref = dict(talker=model.talker, fuse=model._fuse_talker_condition, text_embed=model.talker_text_embed,
                       bridge_dim=int(model.talker.thinker_proj.up.in_features),
                       text_vocab=int(model.talker_text_embed.num_embeddings))
        opt['self_check'] = a.device.upper().startswith('NPU') and not a.no_self_check
        if a.bridge_device:
            opt['bridge_config'], _ = compile_config(core, a.bridge_device, turbo=not a.no_turbo,
                                                     cache_dir=a.cache_dir)
        res = run_talker(opt, ref, rng, core)
    out.update(res)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=1, default=str)
    print('wrote', a.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
