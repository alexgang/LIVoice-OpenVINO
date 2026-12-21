"""LIV-009: Flow / HiFT / front-end parity + speed, and OV Flow+HiFT vocoding of real speech tokens.

Driven from bench.component_parity (subcommands flow | hift | frontend | vocode); see that module's docstring
for the CLI.  Everything here compares the OV adapters against the upstream torch CPU fp32 modules THROUGH
upstream's own control code: SI._flow_infer / _set_ode_steps / _prep_decode_inputs / decode_speech /
_stream_decode_speech_impl and inference.acoustic_window.SlidingSpeechDecoder + inference.hift_stream.
BoundedCausalHiFT run unchanged on a small host object (DecoderHost) whose speech_decoder is either
(torch flow, torch hift) or (OVFlow, OVHiFT).
"""
import json
import os
import time

import numpy as np
import torch

SR16, SR24 = 16000, 24000


# ============================================================================== shared helpers
def stats(ts_sec):
    a = np.asarray(ts_sec, dtype=np.float64) * 1000
    if not len(a):
        return dict(n=0)
    return dict(p50=round(float(np.percentile(a, 50)), 2), p95=round(float(np.percentile(a, 95)), 2),
                max=round(float(a.max()), 2), mean=round(float(a.mean()), 2), n=int(len(a)))


def mel_metrics(got, want):
    g = np.asarray(got, np.float64).reshape(-1)
    w = np.asarray(want, np.float64).reshape(-1)
    d = np.abs(g - w)
    gc, wc = g - g.mean(), w - w.mean()
    return dict(cos=float(g @ w / (np.linalg.norm(g) * np.linalg.norm(w) + 1e-12)),
                cos_centered=float(gc @ wc / (np.linalg.norm(gc) * np.linalg.norm(wc) + 1e-12)),
                l1=float(d.mean()), l1_rel=float(d.mean() / (np.abs(w).mean() + 1e-12)), max_abs=float(d.max()))


def snr_db(got, want):
    g = np.asarray(got, np.float64).reshape(-1)
    w = np.asarray(want, np.float64).reshape(-1)
    n = min(g.size, w.size)
    if not n:
        return None
    e = ((g[:n] - w[:n]) ** 2).sum()
    return round(float(10 * np.log10((w[:n] ** 2).sum() / max(e, 1e-20))), 2)


def lsd_db(got, want, n_fft=1024, hop=256):
    """Log-spectral distance (dB): mean over frames of the RMS over bins of 10*log10 power differences."""
    g = torch.as_tensor(np.asarray(got, np.float32).reshape(-1))
    w = torch.as_tensor(np.asarray(want, np.float32).reshape(-1))
    n = min(g.numel(), w.numel())
    if n < n_fft:
        return None
    win = torch.hann_window(n_fft)
    pg = torch.stft(g[:n], n_fft, hop, window=win, return_complex=True).abs() ** 2
    pw = torch.stft(w[:n], n_fft, hop, window=win, return_complex=True).abs() ** 2
    d = 10 * torch.log10(pg + 1e-10) - 10 * torch.log10(pw + 1e-10)
    return round(float(d.pow(2).mean(0).sqrt().mean()), 3)


def wav_metrics(got, want):
    return dict(snr_db=snr_db(got, want), lsd_db=lsd_db(got, want), len_got=int(np.asarray(got).size),
                len_want=int(np.asarray(want).size))


def smooth_mel(frames, rng, n_mel=80):
    """Smooth log-mel-like features in CosyVoice's range (log(clamp(mel, 1e-5)) ~ [-11.5, 2])."""
    x = rng.standard_normal((n_mel, frames + 8)).astype(np.float32)
    k = np.ones(5, np.float32) / 5
    x = np.stack([np.convolve(r, k, mode='same') for r in x])[:, 4:4 + frames]
    x = x + np.linspace(1.0, -1.0, n_mel, dtype=np.float32)[:, None]
    return np.clip(-5.0 + 2.5 * x, -11.5, 2.0).astype(np.float32)


def load_wav(path, sr, max_sec=None):
    """= upstream load_wav16 / load_wav24 (soundfile + torchaudio resample, mono, float32); scipy fallback."""
    try:
        import soundfile as sf
        wav, fs = sf.read(path, dtype='float32', always_2d=False)
    except ImportError:
        from scipy.io import wavfile
        fs, wav = wavfile.read(path)
        if wav.dtype.kind == 'i':
            wav = wav.astype(np.float32) / np.iinfo(wav.dtype).max
        wav = wav.astype(np.float32)
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    if fs != sr:
        import torchaudio
        wav = torchaudio.functional.resample(torch.from_numpy(np.ascontiguousarray(wav)), fs, sr).numpy()
    if max_sec is not None:
        wav = wav[:int(max_sec * sr)]
    return np.ascontiguousarray(wav, dtype=np.float32)


def save_wav(path, wav, sr=SR24):
    from scipy.io import wavfile
    a = np.clip(np.asarray(wav, np.float32).reshape(-1), -1.0, 1.0)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    wavfile.write(path, sr, (a * 32767.0).astype(np.int16))


def decoder_host_cls():
    """Small object carrying upstream SI's speech-decoder methods (unchanged) around a (flow, hift) pair."""
    from model.model_si import SI

    class DecoderHost:
        STREAM_TOKEN_HOP_LEN = SI.STREAM_TOKEN_HOP_LEN
        STREAM_TOKEN_MAX_HOP_LEN = SI.STREAM_TOKEN_MAX_HOP_LEN
        STREAM_SCALE_FACTOR = SI.STREAM_SCALE_FACTOR
        STREAM_MEL_CACHE_LEN = SI.STREAM_MEL_CACHE_LEN
        STREAM_SAMPLES_PER_MEL = SI.STREAM_SAMPLES_PER_MEL
        _set_ode_steps = staticmethod(SI._set_ode_steps)
        _flow_infer = staticmethod(SI._flow_infer)
        _hift_infer = staticmethod(SI._hift_infer)
        _prep_decode_inputs = SI._prep_decode_inputs
        decode_speech = SI.decode_speech
        _stream_decode_speech_impl = SI._stream_decode_speech_impl
        decode_speech_segment = SI.decode_speech_segment

        def __init__(self, flow, hift):
            self.speech_decoder = (flow, hift)

    return DecoderHost


def live_decode(host, tokens, ref, block_tokens=48, ode_steps=5, context_sec=10., anchor_sec=0., mel_out=None,
                flow_context_sec=None):
    """Upstream SlidingSpeechDecoder (live path, BoundedCausalHiFT) fed `block_tokens` per call, one WRITE ended by
    finish().  Returns (pcm float32, per-feed wall seconds, decoder stats).  mel_out (list): receives every new mel
    block the decoder hands to the HiFT (= the live Flow output, in order).
    flow_context_sec (LIV-015): when set, overrides only dec.capacity (= round(flow_context_sec * 25)) without
    changing the HiFT BoundedCausalHiFT context."""
    from inference.acoustic_window import SlidingSpeechDecoder
    dec = SlidingSpeechDecoder(host, context_sec=context_sec, ode_steps=ode_steps, anchor_sec=anchor_sec)
    if flow_context_sec is not None:
        dec.capacity = max(1, int(round(float(flow_context_sec) * 25)))
    if mel_out is not None:
        feed0 = dec.hift.feed

        def feed(new_mel, *a, **k):
            if new_mel.size(-1):
                mel_out.append(new_mel.detach().clone())
            return feed0(new_mel, *a, **k)
        dec.hift.feed = feed
    out, ts = [], []
    emit = out.append
    for s in range(0, len(tokens), block_tokens):
        t0 = time.perf_counter()
        dec.feed(tokens[s:s + block_tokens], ref, emit)
        ts.append(time.perf_counter() - t0)
    t0 = time.perf_counter()
    dec.finish(emit)
    ts.append(time.perf_counter() - t0)
    pcm = torch.cat([o.reshape(1, -1) for o in out], dim=-1) if out else torch.zeros(1, 0)
    st = dict(blocks=dec.blocks, slides=dec.slides, hift_crops=dec.hift.crops, flow_capacity=dec.capacity)
    if flow_context_sec is not None:
        st['flow_context_sec'] = float(flow_context_sec)
    return pcm.numpy().reshape(-1), ts, st


def _voice_ref(spk, p_tok, p_feat):
    from inference.acoustic_window import VoiceReference
    return VoiceReference(0, 0, spk, p_tok, p_feat)


# ============================================================================== flow
def stream_schedule(n_tokens, prompt_len, hop=25, max_hop=100, scale=2, la=3):
    """The (n_input_tokens, offset, finalize) calls of SI._stream_decode_speech_impl for n_tokens tokens."""
    calls, offset, pad = [], 0, int(-prompt_len % hop)
    while True:
        this_hop = hop + pad if offset == 0 else hop
        if n_tokens - offset < this_hop + la:
            break
        calls.append((offset + this_hop + la, offset, False))
        offset += this_hop
        hop = min(max_hop, hop * scale)
    calls.append((n_tokens, offset, True))
    return calls


def flow_inputs(meta, rng, n_tokens, prompt_len):
    vocab = int(meta.get('speech_vocab', meta['vocab_size']))
    tok = torch.from_numpy(rng.integers(0, vocab, (1, n_tokens)).astype(np.int64))
    pt = torch.from_numpy(rng.integers(0, vocab, (1, prompt_len)).astype(np.int64))
    pf = torch.from_numpy(smooth_mel(prompt_len * meta['token_mel_ratio'], rng).T[None].copy())
    emb = torch.from_numpy(rng.standard_normal((1, meta['spk_embed_dim'])).astype(np.float32))
    return tok, pt, pf, emb


def flow_accuracy(ref_flow, ov_flow, opt, rng):
    from model.model_si import SI
    meta = ov_flow.meta
    ode = int(opt.get('ode_steps', 5))
    SI._set_ode_steps(ref_flow, ode)
    SI._set_ode_steps(ov_flow, ode)
    n, P = int(opt.get('n_tokens', 200)), int(opt.get('prompt_len', 50))
    tok, pt, pf, emb = flow_inputs(meta, rng, n, P)
    ratio = meta['token_mel_ratio']
    per, tref = [], []
    for n_in, offset, fin in stream_schedule(n, P, la=meta['pre_lookahead_len']):
        args = (tok[:, :n_in], torch.tensor([n_in]), pt, torch.tensor([P]), pf, torch.tensor([pf.size(1)]), emb)
        a = time.perf_counter()
        want = SI._flow_infer(ref_flow, *args, streaming=not fin, finalize=fin)
        tref.append(time.perf_counter() - a)
        got = SI._flow_infer(ov_flow, *args, streaming=not fin, finalize=fin)
        m = mel_metrics(got[:, :, offset * ratio:].numpy(), want[:, :, offset * ratio:].numpy())
        m.update(T=int(want.shape[2] + pf.size(1)), finalize=fin)
        per.append(m)
    args = (tok, torch.tensor([n]), pt, torch.tensor([P]), pf, torch.tensor([pf.size(1)]), emb)
    full = mel_metrics(SI._flow_infer(ov_flow, *args, streaming=False, finalize=True).numpy(),
                       SI._flow_infer(ref_flow, *args, streaming=False, finalize=True).numpy())
    c = [p['cos'] for p in per]
    cc = [p['cos_centered'] for p in per]
    return dict(ode_steps=ode, n_tokens=n, prompt_len=P, calls=len(per), cos_min=round(min(c), 6),
                cos_centered_min=round(min(cc), 6), l1_mean=round(float(np.mean([p['l1'] for p in per])), 5),
                l1_rel_max=round(max(p['l1_rel'] for p in per), 5), max_abs=round(max(p['max_abs'] for p in per), 4),
                offline_full={k: (round(v, 6) if isinstance(v, float) else v) for k, v in full.items()},
                per_call=[{k: (round(v, 5) if isinstance(v, float) else v) for k, v in p.items()} for p in per],
                torch_ref_call_ms=stats(tref))


def live_windows(n_calls, prompt_len, cap=250, hops=(25, 50, 100), la=3):
    """Token-window shapes of the live SlidingSpeechDecoder: (prompt, left context <= cap, count)."""
    out, left, i = [], 0, 0
    for _ in range(n_calls):
        count = hops[min(i, len(hops) - 1)]
        out.append((prompt_len, left, count, la))
        left = min(cap, left + count)
        i += 1
    return out


def flow_speed(ov_flow, opt, rng):
    from model.model_si import SI
    meta = ov_flow.meta
    ode = int(opt.get('ode_steps', 5))
    SI._set_ode_steps(ov_flow, ode)
    P = int(opt.get('prompt_len', 50))
    wins = live_windows(int(opt.get('flow_calls', 30)), P, cap=int(opt.get('context_tokens', 250)),
                        la=meta['pre_lookahead_len'])
    vocab = int(meta['vocab_size'])
    ratio = meta['token_mel_ratio']
    pf = torch.from_numpy(smooth_mel(P * ratio, rng).T[None].copy())
    emb = torch.from_numpy(rng.standard_normal((1, meta['spk_embed_dim'])).astype(np.float32))
    est = ov_flow.estimator
    ts, Ts, audio = [], [], 0.0
    first = None
    for i, (p, left, count, la) in enumerate(wins):
        n_in = left + count + la
        tok = torch.from_numpy(rng.integers(0, vocab, (1, n_in)).astype(np.int64))
        pt = torch.from_numpy(rng.integers(0, vocab, (1, p)).astype(np.int64))
        a = time.perf_counter()
        SI._flow_infer(ov_flow, tok, torch.tensor([n_in]), pt, torch.tensor([p]), pf, torch.tensor([pf.size(1)]),
                       emb, streaming=True, finalize=False)
        dt = time.perf_counter() - a
        if i == 0:
            first = dt
            continue
        ts.append(dt)
        Ts.append(ratio * (p + left + count))
        audio += count / 25.0
    by_T = {}
    for T, t in zip(Ts, ts):
        by_T.setdefault(est.bucket_for(T) if not est.dyn else T, []).append(t)
    return dict(ode_steps=ode, flow_call_ms=stats(ts), first_call_ms=round(first * 1000, 2),
                by_bucket={str(k): stats(v) for k, v in sorted(by_T.items(), key=lambda kv: str(kv[0]))},
                mel_T_max=int(max(Ts)) if Ts else None, audio_sec=round(audio, 2),
                ms_per_audio_sec=round(sum(ts) * 1000 / max(audio, 1e-9), 1),
                estimator_calls=est.stats['calls'], estimator_infer_ms_mean=round(
                    est.stats['sec'] * 1000 / max(1, est.stats['calls']), 2),
                flow_pre_ms_mean=round(ov_flow.pre.sec * 1000 / max(1, ov_flow.pre.calls), 2),
                lazy_compiles=est.stats['lazy_compiles'])


def run_flow(opt, ref_flow=None, rng=None, core=None):
    from runtime.buckets import parse_buckets
    from runtime.ov_flow import OVFlow
    rng = rng if rng is not None else np.random.default_rng(0)
    t0 = time.perf_counter()
    buckets, lazy = parse_buckets(opt.get('buckets'))
    ov_flow = OVFlow(opt['ir_dir'], opt['device'], pre_device=opt.get('pre_device') or 'CPU', buckets=buckets,
                     config=opt.get('config'), core=core, precision=opt.get('precision'), lazy=lazy)
    if opt.get('on_compiled'):
        opt['on_compiled']()
    res = dict(component='flow', compile_sec=dict(ov_flow.compile_sec, wall=round(time.perf_counter() - t0, 2)),
               meta={k: ov_flow.meta.get(k) for k in ('dim', 'depth', 'heads', 'static_chunk_size', 'buckets',
                                                       'weights', 'inference_cfg_rate', 'token_mel_ratio')},
               buckets=ov_flow.estimator.buckets or 'dyn', precision=opt.get('precision'))
    if not opt.get('skip_speed'):
        res['speed'] = flow_speed(ov_flow, opt, rng)
        print('[speed] flow', json.dumps(res['speed']))
    if not opt.get('skip_acc') and ref_flow is not None:
        res['accuracy'] = flow_accuracy(ref_flow, ov_flow, opt, np.random.default_rng(1))
        print('[acc] flow', json.dumps({k: v for k, v in res['accuracy'].items() if k != 'per_call'}))
    res['bucket_report'] = ov_flow.estimator.bucket_report()
    return res


# ============================================================================== hift
def hift_blocks(total, first=50, rest=96):
    out, s = [], 0
    while s < total:
        n = min(first if not out else rest, total - s)
        out.append(n)
        s += n
    return out


def hift_stream(hift, mel, blocks, context_sec=10.):
    from inference.hift_stream import BoundedCausalHiFT
    b = BoundedCausalHiFT(hift, context_sec=context_sec, rolling=True)
    out, ts, s = [], [], 0
    for i, n in enumerate(blocks):
        t0 = time.perf_counter()
        out.append(b.feed(mel[:, :, s:s + n], finalize=i == len(blocks) - 1))
        ts.append(time.perf_counter() - t0)
        s += n
    return torch.cat(out, -1).numpy().reshape(-1), ts, b.crops


def hift_accuracy(ref_hift, ov_hift, opt, rng, mel=None):
    frames = int(opt.get('hift_frames', 1500))
    if mel is None:
        mel = torch.from_numpy(smooth_mel(frames, rng)[None])
    blocks = hift_blocks(mel.shape[2], 50, int(opt.get('block_frames', 96)))
    w_ref, t_ref, crops = hift_stream(ref_hift, mel, blocks)
    w_ov, _, _ = hift_stream(ov_hift, mel, blocks)
    a, _ = ref_hift.inference(mel[:, :, :min(mel.shape[2], 500)], finalize=True)
    b, _ = ov_hift.inference(mel[:, :, :min(mel.shape[2], 500)], finalize=True)
    res = dict(stream=dict(wav_metrics(w_ov, w_ref), crops=crops, blocks=len(blocks), mel_frames=int(mel.shape[2]),
                           health=wav_health(w_ov)),
               offline_10s=dict(wav_metrics(b.numpy(), a.numpy()), health=wav_health(b.numpy())),
               torch_ref_feed_ms=stats(t_ref))
    if opt.get('save_wav'):
        save_wav(os.path.join(opt['save_wav'], 'hift_ref_stream.wav'), w_ref)
        save_wav(os.path.join(opt['save_wav'], 'hift_ov_stream.wav'), w_ov)
        res['wavs'] = ['hift_ref_stream.wav', 'hift_ov_stream.wav']
    return res


def hift_speed(ov_hift, opt, rng):
    frames = int(opt.get('hift_speed_frames', 3000))
    mel = torch.from_numpy(smooth_mel(frames, rng)[None])
    blocks = hift_blocks(frames, 50, int(opt.get('block_frames', 96)))
    c0, s0, h0 = ov_hift.stats['calls'], ov_hift.stats['sec'], ov_hift.stats['host_sec']
    _, ts, crops = hift_stream(ov_hift, mel, blocks)
    n = max(1, ov_hift.stats['calls'] - c0)
    audio = frames / 50.0
    return dict(feed_ms=stats(ts[1:-1]), first_feed_ms=round(ts[0] * 1000, 2), block_frames=int(opt.get(
        'block_frames', 96)), ov_infer_ms_mean=round((ov_hift.stats['sec'] - s0) * 1000 / n, 2),
        host_ms_mean=round((ov_hift.stats['host_sec'] - h0) * 1000 / n, 2), crops=crops, audio_sec=audio,
        ms_per_audio_sec=round(sum(ts) * 1000 / audio, 1), lazy_compiles=ov_hift.stats['lazy_compiles'],
        buckets=ov_hift.buckets or 'dyn')


def run_hift(opt, hift, ref_hift=None, rng=None, core=None):
    """hift: the torch CausalHiFTGenerator serving the host parts (also the reference when ref_hift is None)."""
    from runtime.buckets import parse_buckets
    from runtime.ov_hift import OVHiFT
    rng = rng if rng is not None else np.random.default_rng(0)
    t0 = time.perf_counter()
    buckets, lazy = parse_buckets(opt.get('buckets'))
    ov_h = OVHiFT(opt['ir_dir'], hift, opt['device'], buckets=buckets, config=opt.get('config'), core=core,
                  precision=opt.get('precision'), on_nan=opt.get('on_nan') or 'count',
                  dump_feeds=opt.get('dump_feeds'), dump_tag='hift', lazy=lazy)
    if opt.get('on_compiled'):
        opt['on_compiled']()
    res = dict(component='hift', compile_sec=dict({str(k): v for k, v in ov_h.compile_sec.items()},
                                                  wall=round(time.perf_counter() - t0, 2)),
               meta={k: ov_h.meta.get(k) for k in ('n_fft', 'hop_len', 'up', 'buckets', 'weights')},
               buckets=ov_h.buckets or 'dyn', static_ir={str(k): v for k, v in ov_h.static_ir.items()},
               precision=opt.get('precision'))
    if not opt.get('skip_speed'):
        res['speed'] = hift_speed(ov_h, opt, rng)
        print('[speed] hift', json.dumps(res['speed']))
    if not opt.get('skip_acc'):
        res['accuracy'] = hift_accuracy(ref_hift or hift, ov_h, opt, np.random.default_rng(1))
        print('[acc] hift', json.dumps(res['accuracy']))
    res['hift_stats'] = {k: v for k, v in ov_h.stats.items() if k != 'by_bucket'}
    res['bucket_report'] = ov_h.bucket_report()
    return res


# ============================================================================== frontend
# 0.4 s = upstream's shortest CAM++ clip (RollingSourceReference.for_write: end - start >= 6400 samples), 2 s =
# its default prompt_sec, 10 s = the offline / compute_window size (LIV-010).
FRONTEND_CLIP_SECS = (0.4, 2.0, 5.0, 10.0)


def clips_from(wavs, secs=FRONTEND_CLIP_SECS):
    out = []
    for i, w in enumerate(wavs):
        for s in secs:
            n = int(s * SR16)
            if w.size >= n:
                out.append((f'w{i}_{s:g}s', w[:n]))
    return out


def run_frontend(opt, wavs, ref=None, core=None):
    """ref: dict(campplus=callable(wav16)->emb, prompter=SourcePrompt-like, vad=SileroFrameVad-like) (any subset).
    opt: campplus (onnx path), tokenizer (onnx path), vad (bool or onnx path), skip_acc / skip_speed."""
    from runtime.ov_frontend import OVCampPlus, OVSileroVad, OVSourcePrompt
    ref = ref or {}
    res = dict(component='frontend', compile_sec={})
    cam = tokz = vad = None
    if opt.get('campplus'):
        cam = OVCampPlus(opt['campplus'], core=core)
        res['compile_sec']['campplus'] = cam.sess.compile_sec
        res['campplus_seg_pool_fixed'] = cam.seg_pool_fixed
    if opt.get('tokenizer'):
        tokz = OVSourcePrompt(opt['tokenizer'], core=core)
        res['compile_sec']['tokenizer'] = tokz.sess.compile_sec
    if opt.get('vad'):
        try:
            vad = OVSileroVad(onnx_path=opt['vad'] if isinstance(opt['vad'], str) else None, core=core)
            res['compile_sec']['vad'] = vad.sess.compile_sec
        except FileNotFoundError as e:
            res['vad_skipped'] = str(e)
    clips = clips_from(wavs)
    res['clips'] = [c[0] for c in clips]
    if not opt.get('skip_acc'):
        acc = {}
        if cam is not None and ref.get('campplus') is not None:
            cs = []
            for _, w in clips:
                a, b = cam(w), ref['campplus'](w)
                cs.append(float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)))
            acc['campplus'] = dict(cos_min=round(min(cs), 6), cos_mean=round(float(np.mean(cs)), 6), n=len(cs),
                                   per_clip={c[0]: round(v, 6) for c, v in zip(clips, cs)})
        if tokz is not None and ref.get('prompter') is not None:
            agree, lens_eq, feat_diff = [], [], []
            for _, w in clips:
                a, b = tokz.tokens(w), ref['prompter'].tokens(w)
                n = min(a.size, b.size)
                agree.append(float((a[:n] == b[:n]).mean()) if n else 1.0)
                lens_eq.append(a.size == b.size)
                w24 = load_wav_resample(w)
                feat_diff.append(float((tokz.feat(w24) - ref['prompter'].feat(w24)).abs().max()))
            acc['tokenizer'] = dict(agree_min=round(min(agree), 4), agree_mean=round(float(np.mean(agree)), 4),
                                    len_equal=bool(all(lens_eq)), prompt_feat_max_abs=round(max(feat_diff), 6),
                                    n=len(agree))
        if vad is not None and ref.get('vad') is not None:
            d, agree = [], []
            for _, w in clips[:3]:
                vad.reset()
                ref['vad'].reset()
                for s in range(0, w.size - 511, 512):
                    a, b = vad.score(w[s:s + 512]), ref['vad'].score(w[s:s + 512])
                    d.append(abs(a - b))
                    agree.append((a >= 0.5) == (b >= 0.5))
            acc['vad'] = dict(score_max_abs=round(max(d), 5), decision_agree=round(float(np.mean(agree)), 4),
                              frames=len(d))
        res['accuracy'] = acc
        print('[acc] frontend', json.dumps(acc))
    if not opt.get('skip_speed'):
        sp, reps = {}, int(opt.get('reps', 10))
        for name, fn in (('campplus', cam), ('tokenizer', tokz.tokens if tokz is not None else None)):
            if fn is None:
                continue
            for secs in (0.4, 2.0, 10.0):
                w = next((c[1] for c in clips if c[0].endswith(f'_{secs:g}s')), None)
                if w is None:
                    continue
                fn(w)
                ts = []
                for _ in range(reps):
                    a = time.perf_counter()
                    fn(w)
                    ts.append(time.perf_counter() - a)
                sp[f'{name}_{secs:g}s_ms'] = stats(ts)
                if ref.get(name if name == 'campplus' else 'prompter') is not None:
                    rf = ref['campplus'] if name == 'campplus' else ref['prompter'].tokens
                    ts = []
                    for _ in range(reps):
                        a = time.perf_counter()
                        rf(w)
                        ts.append(time.perf_counter() - a)
                    sp[f'{name}_{secs:g}s_ms_ref'] = stats(ts)
        if vad is not None and clips:
            vad.reset()
            w = clips[0][1]
            ts = []
            for s in range(0, w.size - 511, 512):
                a = time.perf_counter()
                vad.score(w[s:s + 512])
                ts.append(time.perf_counter() - a)
            sp['vad_frame_ms'] = stats(ts)
        res['speed'] = sp
        print('[speed] frontend', json.dumps(sp))
    return res


def load_wav_resample(w16):
    import torchaudio
    return torchaudio.functional.resample(torch.from_numpy(np.ascontiguousarray(w16)), SR16, SR24).numpy()


# ============================================================================== vocode (real tokens -> wav)
def read_token_rows(tokens_jsonl, items_jsonl=None, ids=None):
    rows = [json.loads(line) for line in open(tokens_jsonl, encoding='utf-8') if line.strip()]
    audio = {}
    if items_jsonl:
        for line in open(items_jsonl, encoding='utf-8'):
            if line.strip():
                r = json.loads(line)
                audio[r['id']] = r.get('audio')
    out = []
    for r in rows:
        rid = r.get('id')
        if ids and rid not in ids:
            continue
        toks = r.get('speech_tokens')
        if not toks:
            continue
        out.append(dict(id=rid, tokens=[int(t) for t in toks], audio=r.get('audio') or audio.get(rid),
                        text=r.get('text')))
    return out


def share_flow_noise(ref_flow, ov_flow, share=True):
    """The CFM noise table: upstream CausalConditionalCFM draws it in __init__ after set_all_random_seed(0); the OV
    flow loads the copy saved at export (rand_noise.npy).  Report how far they differ and (share=True) put the
    reference's exact table into the OV flow so both ODEs start from the same z (SlidingSpeechDecoder slices this
    same attribute per window)."""
    a = ref_flow.decoder.rand_noise.detach().float().cpu()
    b = ov_flow.decoder.rand_noise.detach().float().cpu()
    info = dict(ref_shape=list(a.shape), ov_shape=list(b.shape))
    if a.shape[:-1] == b.shape[:-1]:
        n = min(a.shape[-1], b.shape[-1])
        info['table_max_abs_diff'] = float((a[..., :n] - b[..., :n]).abs().max()) if n else None
    if share:
        ov_flow.decoder.rand_noise = a.clone()
    info['shared'] = bool(share)
    return info


def offline_decode(host, tokens, spk=None, p_tok=None, p_feat=None, ode_steps=5):
    """= upstream SI.decode_speech (same calls, same order) but also returns the Flow mel and the HiFT source."""
    flow, hift = host.speech_decoder
    with torch.inference_mode():
        host._set_ode_steps(flow, ode_steps)
        ratio = int(getattr(flow, 'token_mel_ratio', 2))
        prompt, feat, emb = host._prep_decode_inputs(spk, p_tok, p_feat, torch.device('cpu'), ratio)
        tok = torch.as_tensor(tokens, dtype=torch.long).reshape(1, -1)
        mel = host._flow_infer(flow, tok, torch.tensor([tok.size(1)]), prompt, torch.tensor([prompt.size(1)]),
                               feat, torch.tensor([feat.size(1)]), emb, streaming=False, finalize=True)
        wav, source = host._hift_infer(hift, mel, cache_source=None, finalize=True)
    return wav.reshape(-1).numpy(), mel, source


def wav_health(w):
    """Non-finite / silent check (LIV-010 A: GPU HiFT gave all-zero / NaN wavs that looked like a 'result')."""
    w = np.asarray(w, np.float64).reshape(-1)
    fin = np.isfinite(w)
    v = np.where(fin, w, 0.0)
    return dict(n=int(w.size), nonfinite=int((~fin).sum()), all_zero=bool(w.size and not np.any(v)),
                rms=round(float(np.sqrt(np.mean(v * v))) if w.size else 0.0, 5),
                peak=round(float(np.abs(v).max()) if w.size else 0.0, 4),
                ok=bool(w.size and fin.all() and np.any(v)))


def logmel_l1_db(got, want, sr=SR24, n_fft=1024, hop=256, n_mels=80):
    """Mean |difference| of 80-bin log-mel power (dB) -- phase-insensitive like LSD, but on the perceptual scale."""
    import torchaudio
    g = torch.as_tensor(np.nan_to_num(np.asarray(got, np.float32).reshape(-1)))
    w = torch.as_tensor(np.asarray(want, np.float32).reshape(-1))
    n = min(g.numel(), w.numel())
    if n < n_fft:
        return None
    ms = torchaudio.transforms.MelSpectrogram(sr, n_fft=n_fft, hop_length=hop, n_mels=n_mels, power=2.0)
    a = 10 * torch.log10(ms(g[:n]) + 1e-10)
    b = 10 * torch.log10(ms(w[:n]) + 1e-10)
    return round(float((a - b).abs().mean()), 3)


def env_corr(got, want, frame=480):
    """Correlation of the per-frame RMS envelopes (20 ms frames) -- phase-insensitive, the LIV-011 primary check
    together with LSD / log-mel and the ASR round trip (main session on A's LIV-010 CPU wavs: 0.998-0.999)."""
    g = np.nan_to_num(np.asarray(got, np.float64).reshape(-1))
    w = np.asarray(want, np.float64).reshape(-1)
    n = min(g.size, w.size) // frame * frame
    if n < 2 * frame:
        return None
    eg = np.sqrt((g[:n].reshape(-1, frame) ** 2).mean(1))
    ew = np.sqrt((w[:n].reshape(-1, frame) ** 2).mean(1))
    if not eg.std() or not ew.std():
        return None
    return round(float(np.corrcoef(eg, ew)[0, 1]), 4)


def wav_corr(got, want):
    g = np.nan_to_num(np.asarray(got, np.float64).reshape(-1))
    w = np.asarray(want, np.float64).reshape(-1)
    n = min(g.size, w.size)
    if n < 2 or not g[:n].std() or not w[:n].std():
        return None
    return round(float(np.corrcoef(g[:n], w[:n])[0, 1]), 4)


def f0_compare(hift, mel_got, mel_want):
    """F0 the HiFT would derive from each mel (upstream f0_predictor in float64, finalize) -> voiced decision
    agreement and pitch error in cents on frames voiced in both.  The NSF source phase is the running sum of F0, so
    even a few cents of F0 difference de-phases the waveform after a few seconds: sample-wise SNR / correlation of
    two otherwise equal renderings collapse towards 0 dB / 0 while LSD, log-mel and this F0 check stay tight."""
    with torch.inference_mode():
        hift.f0_predictor.to(torch.float64)
        a = hift.f0_predictor(mel_got.to(torch.float64), finalize=True).reshape(-1).numpy()
        b = hift.f0_predictor(mel_want.to(torch.float64), finalize=True).reshape(-1).numpy()
    n = min(a.size, b.size)
    a, b = a[:n], b[:n]
    thr = float(getattr(hift.m_source.l_sin_gen, 'voiced_threshold', 0.0))
    va, vb = a > thr, b > thr
    both = va & vb & (a > 0) & (b > 0)
    out = dict(frames=int(n), voiced_agree=round(float((va == vb).mean()), 4) if n else None,
               voiced_frac_ref=round(float(vb.mean()), 4) if n else None)
    if both.any():
        c = 1200 * np.log2(a[both] / b[both])
        out.update(cents_rmse=round(float(np.sqrt(np.mean(c * c))), 2),
                   cents_p95=round(float(np.percentile(np.abs(c), 95)), 2))
    return out


def aligned_metrics(got, want, mel_got=None, mel_want=None, hift=None):
    """Comparison of two renderings that does not depend on the NSF source phase (see f0_compare)."""
    m = dict(lsd_db=lsd_db(np.nan_to_num(got), want), logmel_l1_db=logmel_l1_db(got, want),
             env_corr=env_corr(got, want),
             raw_snr_db=snr_db(np.nan_to_num(got), want), raw_corr=wav_corr(got, want), health=wav_health(got))
    if mel_got is not None and mel_want is not None and mel_got.shape == mel_want.shape:
        m['mel'] = {k: (round(v, 6) if isinstance(v, float) else v)
                    for k, v in mel_metrics(mel_got.numpy(), mel_want.numpy()).items()}
        if hift is not None:
            m['f0'] = f0_compare(hift, mel_got, mel_want)
    return m


def item_lang(item_id):
    """Target language of an item id like zh2en_01 -> 'en' (None when the id has no xx2yy prefix)."""
    head = str(item_id).split('_')[0]
    if '2' in head:
        tgt = head.split('2', 1)[1]
        if tgt.isalpha():
            return tgt
    return None


def run_vocode(opt, flow, hift, rows, frontend=None, ov=None):
    """For every row: OV Flow+HiFT vs torch flow+HiFT (LIV-011).
    PRIMARY acceptance = phase-insensitive: offline/live lsd_db, logmel_l1_db, env_corr, F0, health, plus the
    MiniMax ASR round trip of the written wavs (tools/asr_roundtrip.py, main session).  A's LIV-010 CPU wavs: mel
    LSD 1.1-2.0 dB, envelope corr 0.998-0.999, ASR identical on 5/6 clips although waveform corr was 0.46-0.68.
    Strict (optional) checks with aligned conditions:
      * the same speaker vector / source prompt (OV front-end by default) for both sides (always);
      * opt share_noise=True: the reference's CFM noise table is put into the OV flow (conditions.noise always
        reports how far the exported rand_noise.npy differs);
      * the same HiFT host parts (OVHiFT wraps the very torch generator -> identical F0 predictor, sine / noise
        tables, STFT); the HiFT source of the reference render is reused where a waveform SNR is wanted.
    Metrics per item (offline = upstream SI.decode_speech path, ode_steps 5; live = SlidingSpeechDecoder +
    BoundedCausalHiFT, 48 tokens per feed):
      flow_mel          OV Flow mel vs torch Flow mel (cos / centered cos / L1)             -- Flow error only
      hift_on_ref_mel   OV HiFT vs torch HiFT on the torch mel + torch source: wav SNR/LSD  -- HiFT error only
      shared_source     OV HiFT(OV mel, torch source) vs the torch render: wav SNR/LSD      -- Flow+HiFT, no phase drift
      offline / live    the end-to-end renders: LSD, log-mel L1, F0 (voiced agreement, cents), health; the raw
                        sample-wise snr_db / raw_corr are kept but are phase-sensitive (see f0_compare) and are NOT
                        the acceptance metric.
    opt: ode_steps, save_wav (dir), no_live, share_noise (default False), ov_only (intelligibility path: no torch
    reference at all, only the OV wavs), asr_manifest (jsonl of the written wavs for tools/asr_roundtrip.py),
    golden_wav_dir, prompt_sec.
    Writes <save_wav>/<id>_{ref,ov}.wav (offline) and <id>_{ref,ov}_live.wav."""
    Host = decoder_host_cls()
    ov_flow, ov_hift = ov
    ov_only = bool(opt.get('ov_only'))
    no_offline = bool(opt.get('no_offline'))
    flow_ctx = opt.get('flow_context_sec')
    ref_host, ov_host = Host(flow, hift), Host(ov_flow, ov_hift)
    ode = int(opt.get('ode_steps', 5))
    out_dir = opt.get('save_wav')
    conditions = dict(ode_steps=ode, ov_only=ov_only, no_offline=no_offline, flow_context_sec=flow_ctx,
                      hift_host_shared=getattr(ov_hift, '_hift', None) is hift,
                      hift_device=getattr(ov_hift, 'device', None), flow_device=getattr(
                          getattr(ov_flow, 'estimator', None), 'device', None))
    if flow is not None and not ov_only:
        conditions['noise'] = share_flow_noise(flow, ov_flow, share=bool(opt.get('share_noise', False)))
    manifest = []
    res = []
    for r in rows:
        item = dict(id=r['id'], n_tokens=len(r['tokens']), speech_sec=round(len(r['tokens']) / 25.0, 2))
        spk = p_tok = p_feat = None
        if r.get('audio') and frontend:
            w16 = load_wav(r['audio'], SR16)
            w24 = load_wav(r['audio'], SR24)
            if frontend.get('campplus') is not None:
                spk = frontend['campplus'](w16)
            if frontend.get('prompter') is not None:
                p_tok, p_feat = frontend['prompter'](w16, max_sec=float(opt.get('prompt_sec', 10.0)),
                                                     position='head', wav24=w24)
            item.update(prompt_tokens=0 if p_tok is None else int(len(p_tok)), speaker=spk is not None)
        w_ov = w_ref = None
        if not no_offline:
            a = time.perf_counter()
            w_ov, mel_ov, _ = offline_decode(ov_host, r['tokens'], spk, p_tok, p_feat, ode)
            t_ov = time.perf_counter() - a
            if ov_only:
                item['offline'] = dict(health=wav_health(w_ov), ov_sec=round(t_ov, 2))
            else:
                a = time.perf_counter()
                w_ref, mel_ref, s_ref = offline_decode(ref_host, r['tokens'], spk, p_tok, p_feat, ode)
                t_ref = time.perf_counter() - a
                item['offline'] = dict(aligned_metrics(w_ov, w_ref, mel_ov, mel_ref, hift),
                                       ref_sec=round(t_ref, 2), ov_sec=round(t_ov, 2))
                with torch.inference_mode():
                    h_ref = ov_hift.decode(x=mel_ref, s=s_ref, finalize=True).reshape(-1).numpy()
                    ss = ov_hift.decode(x=mel_ov, s=s_ref, finalize=True).reshape(-1).numpy()
                item['hift_on_ref_mel'] = dict(wav_metrics(np.nan_to_num(h_ref), w_ref), health=wav_health(h_ref))
                item['shared_source'] = dict(wav_metrics(np.nan_to_num(ss), w_ref), health=wav_health(ss))
        if not opt.get('no_live'):
            vref = _voice_ref(spk, p_tok, p_feat) if (spk is not None or p_tok is not None) else None
            if vref is not None and p_tok is not None and len(p_tok) > 50:      # live: 2 s source prompt (tail)
                vref = _voice_ref(spk, p_tok[-50:], p_feat[:, -100:])
            m_ov = []
            l_ov, ts, st = live_decode(ov_host, r['tokens'], vref, ode_steps=ode, mel_out=m_ov,
                                       flow_context_sec=flow_ctx)
            if ov_only:
                item['live'] = dict(health=wav_health(l_ov), feed_ms=stats(ts), **st)
            else:
                m_ref = []
                l_ref, _, _ = live_decode(ref_host, r['tokens'], vref, ode_steps=ode, mel_out=m_ref)
                cat = lambda ms: torch.cat(ms, -1) if ms else None        # noqa: E731
                item['live'] = dict(aligned_metrics(l_ov, l_ref, cat(m_ov), cat(m_ref), hift), feed_ms=stats(ts),
                                    **st)
        if out_dir:
            kinds = []
            if not no_offline:
                kinds += [('ov', w_ov)] + ([] if ov_only else [('ref', w_ref)])
            if 'live' in item:
                kinds += [('ov_live', l_ov)] + ([] if ov_only else [('ref_live', l_ref)])
            for kind, w in kinds:
                path = os.path.join(out_dir, f"{r['id']}_{kind}.wav")
                save_wav(path, np.nan_to_num(w))
                manifest.append(dict(id=r['id'], kind=kind, wav=os.path.abspath(path), lang=item_lang(r['id']),
                                     text=r.get('text'), ok=wav_health(w)['ok']))
        if opt.get('golden_wav_dir') and not ov_only and not no_offline:
            g = os.path.join(opt['golden_wav_dir'], f"{r['id']}.wav")
            if os.path.isfile(g):
                gw = load_wav(g, SR24)
                item['ref_vs_golden_wav'] = dict(wav_metrics(w_ref, gw), lsd_db=lsd_db(w_ref, gw),
                                                 logmel_l1_db=logmel_l1_db(w_ref, gw))
        print('[vocode]', json.dumps(item))
        res.append(item)
    if opt.get('asr_manifest') and manifest:
        os.makedirs(os.path.dirname(os.path.abspath(opt['asr_manifest'])), exist_ok=True)
        with open(opt['asr_manifest'], 'w', encoding='utf-8') as f:
            for m in manifest:
                f.write(json.dumps(m, ensure_ascii=False) + '\n')
    return dict(component='vocode', conditions=conditions, summary=summarize_vocode(res, ov_only), items=res,
                asr_manifest=opt.get('asr_manifest') if manifest else None)


def summarize_vocode(res, ov_only=False):
    def pick(path, fn):
        vals = []
        for x in res:
            v = x
            for k in path:
                v = v.get(k) if isinstance(v, dict) else None
            if v is not None:
                vals.append(v)
        return fn(vals) if vals else None
    s = dict(items=len(res), ov_wav_bad=sum(1 for x in res for k in ('offline', 'live')
                                           if k in x and not x[k]['health']['ok']))
    if ov_only:
        return s
    s.update(
        primary=['offline_lsd_max', 'offline_logmel_l1_db_max', 'offline_env_corr_min', 'offline_f0_voiced_agree_min',
                 'ov_wav_bad', 'ASR round trip (main session)'],
        offline_env_corr_min=pick(('offline', 'env_corr'), min),
        live_env_corr_min=pick(('live', 'env_corr'), min),
        offline_mel_cos_centered_min=pick(('offline', 'mel', 'cos_centered'), min),
        offline_f0_voiced_agree_min=pick(('offline', 'f0', 'voiced_agree'), min),
        offline_f0_cents_rmse_max=pick(('offline', 'f0', 'cents_rmse'), max),
        offline_lsd_max=pick(('offline', 'lsd_db'), max),
        offline_logmel_l1_db_max=pick(('offline', 'logmel_l1_db'), max),
        hift_on_ref_mel_snr_min=pick(('hift_on_ref_mel', 'snr_db'), min),
        shared_source_snr_min=pick(('shared_source', 'snr_db'), min),
        shared_source_lsd_max=pick(('shared_source', 'lsd_db'), max),
        live_mel_cos_centered_min=pick(('live', 'mel', 'cos_centered'), min),
        live_lsd_max=pick(('live', 'lsd_db'), max),
        live_logmel_l1_db_max=pick(('live', 'logmel_l1_db'), max),
        live_f0_voiced_agree_min=pick(('live', 'f0', 'voiced_agree'), min),
        raw_offline_snr_min=pick(('offline', 'raw_snr_db'), min),
        raw_live_snr_min=pick(('live', 'raw_snr_db'), min),
        note='raw_* = sample-wise, phase-sensitive (NSF source phase drift), not an acceptance metric')
    return s
