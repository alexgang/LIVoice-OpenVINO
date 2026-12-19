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


def live_decode(host, tokens, ref, block_tokens=48, ode_steps=5, context_sec=10., anchor_sec=0.):
    """Upstream SlidingSpeechDecoder (live path, BoundedCausalHiFT) fed `block_tokens` per call, one WRITE ended by
    finish().  Returns (pcm float32, per-feed wall seconds, decoder stats)."""
    from inference.acoustic_window import SlidingSpeechDecoder
    dec = SlidingSpeechDecoder(host, context_sec=context_sec, ode_steps=ode_steps, anchor_sec=anchor_sec)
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
    return pcm.numpy().reshape(-1), ts, dict(blocks=dec.blocks, slides=dec.slides, hift_crops=dec.hift.crops)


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
    from runtime.ov_flow import OVFlow
    rng = rng if rng is not None else np.random.default_rng(0)
    t0 = time.perf_counter()
    buckets = opt.get('buckets')
    if buckets and buckets != 'dyn':
        buckets = [int(b) for b in buckets]
    ov_flow = OVFlow(opt['ir_dir'], opt['device'], pre_device=opt.get('pre_device') or 'CPU', buckets=buckets,
                     config=opt.get('config'), core=core, precision=opt.get('precision'))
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
    res = dict(stream=dict(wav_metrics(w_ov, w_ref), crops=crops, blocks=len(blocks), mel_frames=int(mel.shape[2])),
               offline_10s=wav_metrics(b.numpy(), a.numpy()), torch_ref_feed_ms=stats(t_ref))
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
    from runtime.ov_hift import OVHiFT
    rng = rng if rng is not None else np.random.default_rng(0)
    t0 = time.perf_counter()
    buckets = opt.get('buckets')
    if buckets and buckets != 'dyn':
        buckets = [int(b) for b in buckets]
    ov_h = OVHiFT(opt['ir_dir'], hift, opt['device'], buckets=buckets, config=opt.get('config'), core=core,
                  precision=opt.get('precision'))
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


def run_vocode(opt, flow, hift, rows, frontend=None, ov=None):
    """For every row: OV Flow+HiFT vs torch flow+HiFT (same tokens, same speaker vector / source prompt).
      offline  = upstream SI.decode_speech (what infer_offline / LIV-002 golden wavs use), ode_steps 5;
      live     = upstream SlidingSpeechDecoder + BoundedCausalHiFT, 48 tokens per feed (one 1920 ms block).
    frontend: dict(campplus=callable, prompter=SourcePrompt-like) (OV front-end by default), ov: (OVFlow, OVHiFT).
    Writes <save_wav>/<id>_{ref,ov}.wav (offline) and <id>_{ref,ov}_live.wav."""
    Host = decoder_host_cls()
    ov_flow, ov_hift = ov
    ref_host, ov_host = Host(flow, hift), Host(ov_flow, ov_hift)
    ode = int(opt.get('ode_steps', 5))
    out_dir = opt.get('save_wav')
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
        a = time.perf_counter()
        w_ref = ref_host.decode_speech(r['tokens'], spk_emb=spk, prompt_speech_tokens=p_tok, prompt_feat=p_feat,
                                       ode_steps=ode).numpy().reshape(-1)
        t_ref = time.perf_counter() - a
        a = time.perf_counter()
        w_ov = ov_host.decode_speech(r['tokens'], spk_emb=spk, prompt_speech_tokens=p_tok, prompt_feat=p_feat,
                                     ode_steps=ode).numpy().reshape(-1)
        t_ov = time.perf_counter() - a
        item['offline'] = dict(wav_metrics(w_ov, w_ref), ref_sec=round(t_ref, 2), ov_sec=round(t_ov, 2))
        if not opt.get('no_live'):
            vref = _voice_ref(spk, p_tok, p_feat) if (spk is not None or p_tok is not None) else None
            if vref is not None and p_tok is not None and len(p_tok) > 50:      # live: 2 s source prompt (tail)
                vref = _voice_ref(spk, p_tok[-50:], p_feat[:, -100:])
            l_ref, _, _ = live_decode(ref_host, r['tokens'], vref, ode_steps=ode)
            l_ov, ts, st = live_decode(ov_host, r['tokens'], vref, ode_steps=ode)
            item['live'] = dict(wav_metrics(l_ov, l_ref), feed_ms=stats(ts), **st)
        if out_dir:
            save_wav(os.path.join(out_dir, f"{r['id']}_ref.wav"), w_ref)
            save_wav(os.path.join(out_dir, f"{r['id']}_ov.wav"), w_ov)
            if 'live' in item:
                save_wav(os.path.join(out_dir, f"{r['id']}_ref_live.wav"), l_ref)
                save_wav(os.path.join(out_dir, f"{r['id']}_ov_live.wav"), l_ov)
        if opt.get('golden_wav_dir'):
            g = os.path.join(opt['golden_wav_dir'], f"{r['id']}.wav")
            if os.path.isfile(g):
                item['ref_vs_golden_wav'] = wav_metrics(w_ref, load_wav(g, SR24))
        print('[vocode]', json.dumps(item))
        res.append(item)
    off = [x['offline']['snr_db'] for x in res if x['offline']['snr_db'] is not None]
    summ = dict(items=len(res), offline_snr_min=min(off) if off else None,
                offline_lsd_max=max((x['offline']['lsd_db'] or 0) for x in res) if res else None)
    lv = [x['live']['snr_db'] for x in res if 'live' in x and x['live']['snr_db'] is not None]
    if lv:
        summ.update(live_snr_min=min(lv), live_lsd_max=max(x['live']['lsd_db'] or 0 for x in res if 'live' in x))
    return dict(component='vocode', summary=summ, items=res)
