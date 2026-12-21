"""LIV-015 unit tests (CPU-only):
1. runtime.buckets.parse_buckets variants
2. OVFlow / OVHiFT lazy bucket compilation parity + bucket_report
3. bench.memwatch judge / apply automatic timing_valid
4. OVTalkerDecodeGraph profile=True parity + breakdown stats
5. AsyncHiFT parse_affinity + affinity_applied
6. bench.concurrency chain CLI flags (lazy buckets, flow_context_sec, profile_prefill, hift_affinity, torch_threads,
   hift_compiled_properties, MemWatch)
7. bench.g1_thinker scale_steps_for_chunk (1920 vs 2560)
8. bench.talker_longclip core helpers (parse_groups, load_group_conds, run_talker_arm with wraps, token_compare)
"""
import json
import sys

import numpy as np
import pytest
import torch

from test_talker_tiny import D, M, TinyTalker
from tiny_cosy import tiny_flow, tiny_hift

from export.export_flow import export_flow
from export.export_hift import export_hift
from export.export_talker import export_talker


# ------------------------------------------------------------------ shared tiny IR fixtures
@pytest.fixture(scope='module')
def tk_ir(tmp_path_factory):
    d = tmp_path_factory.mktemp('tk15')
    export_talker(TinyTalker(), str(d), lens=(1, 4), max_len=M, bridge_len=0, weights='fp16',
                  log=lambda *_: None, dyn_len=5)
    return str(d)


@pytest.fixture(scope='module')
def cosy_irs(tmp_path_factory):
    d = tmp_path_factory.mktemp('cosy15')
    export_flow(tiny_flow(), str(d / 'f'), 'fp16', buckets=(64, 128, 256), log=lambda *_: None)
    export_hift(tiny_hift(), str(d / 'h'), 'fp16', buckets=(64, 128), log=lambda *_: None)
    return str(d / 'f'), str(d / 'h')


# ------------------------------------------------------------------ 1. parse_buckets
@pytest.mark.parametrize('raw,expected', [
    (None, (None, False)),
    ([], (None, False)),
    ('dyn', ('dyn', False)),
    (['dyn'], ('dyn', False)),
    ('lazy', (None, True)),
    (['lazy'], (None, True)),
    ('lazy:600,800', ([600, 800], True)),
    (['lazy', 600, 800], ([600, 800], True)),
    (['lazy', '600', '800'], ([600, 800], True)),
    ('800', ([800], False)),
    ([800], ([800], False)),
    ([400, 800], ([400, 800], False)),
    (['400', '800'], ([400, 800], False)),
])
def test_parse_buckets(raw, expected):
    from runtime.buckets import parse_buckets
    assert parse_buckets(raw) == expected


# ------------------------------------------------------------------ 2. OVFlow / OVHiFT lazy parity
def test_flow_hift_lazy_parity(cosy_irs):
    import openvino as ov
    from bench.vocoder_parity import smooth_mel
    from runtime.ov_flow import OVFlow
    from runtime.ov_hift import OVHiFT

    flow_ir, hift_ir = cosy_irs
    core = ov.Core()
    rng = np.random.default_rng(7)

    # Flow lazy vs eager
    f_lazy = OVFlow(flow_ir, 'CPU', buckets='lazy', core=core)
    f_eager = OVFlow(flow_ir, 'CPU', buckets=(64, 128, 256), core=core)
    assert f_lazy.estimator.compiled == {}
    assert len(f_eager.estimator.compiled) == 3

    vocab = int(f_lazy.meta['vocab_size'])
    tok = torch.from_numpy(rng.integers(0, vocab, (1, 20)).astype(np.int64))
    pt = torch.from_numpy(rng.integers(0, vocab, (1, 10)).astype(np.int64))
    pf = torch.from_numpy(smooth_mel(20, rng).T[None].copy())
    emb = torch.from_numpy(rng.standard_normal((1, int(f_lazy.meta['spk_embed_dim']))).astype(np.float32))
    out_l = f_lazy.inference(tok, torch.tensor([20]), pt, torch.tensor([10]), pf, torch.tensor([20]), emb,
                             streaming=False, finalize=True)
    out_e = f_eager.inference(tok, torch.tensor([20]), pt, torch.tensor([10]), pf, torch.tensor([20]), emb,
                              streaming=False, finalize=True)
    assert len(f_lazy.estimator.compiled) == 1
    assert f_lazy.estimator.stats['on_demand_compiles'] == 1
    rep_f = f_lazy.estimator.bucket_report()
    assert rep_f['mode'] == 'lazy' and rep_f['on_demand_compiles'] == 1 and len(rep_f['compiled']) == 1
    assert 'calls_by_bucket' in rep_f and 'candidates' in rep_f
    torch.testing.assert_close(out_l, out_e, atol=1e-4, rtol=1e-4)

    # HiFT lazy vs eager
    mel = torch.from_numpy(smooth_mel(40, rng)[None])
    h_lazy = OVHiFT(hift_ir, tiny_hift(), 'CPU', buckets='lazy', core=core)
    h_eager = OVHiFT(hift_ir, tiny_hift(), 'CPU', buckets=(64, 128), core=core)
    assert h_lazy.compiled == {}
    assert len(h_eager.compiled) == 2
    w_l, _ = h_lazy.inference(mel, finalize=True)
    w_e, _ = h_eager.inference(mel, finalize=True)
    assert len(h_lazy.compiled) == 1
    assert h_lazy.stats['on_demand_compiles'] == 1
    rep_h = h_lazy.bucket_report()
    assert rep_h['mode'] == 'lazy' and rep_h['on_demand_compiles'] == 1 and rep_h['compiled'] == ['64']
    torch.testing.assert_close(w_l, w_e, atol=1e-4, rtol=1e-4)


# ------------------------------------------------------------------ 3. MemWatch judge / apply
def test_memwatch_judge():
    from bench.memwatch import MemWatch, apply, judge

    ok, why = judge('true', 1500.0)
    assert ok is False and '1500.0' in why and '2048' in why

    ok, why = judge('true', 4096.0)
    assert ok is True and '4096.0' in why

    ok, _ = judge('false', 4096.0)
    assert ok is False

    ok, _ = judge('unknown', 4096.0)
    assert ok is None

    # apply() with mocked low memory in timed window
    vals = iter([4096.0, 4096.0, 1200.0, 1200.0, 4096.0])
    w = MemWatch(period=10.0, reader=lambda: next(vals, 4096.0))
    w.begin('run')
    w.begin('timed')
    w.end('timed')
    res = {}
    assert apply(res, w, 'true') is False
    assert res['timing_valid'] is False
    assert res['timing_valid_arg'] == 'true'
    assert res['min_sys_avail_mb'] == 1200.0
    assert '1200.0' in res['timing_valid_reason']

    # apply() with adequate memory
    w2 = MemWatch(period=10.0, reader=lambda: 8192.0)
    w2.begin('run')
    w2.begin('timed')
    w2.end('timed')
    res2 = {}
    assert apply(res2, w2, 'true') is True
    assert res2['timing_valid'] is True and res2['min_sys_avail_mb'] == 8192.0


# ------------------------------------------------------------------ 4. OVTalkerDecodeGraph profile=True
@pytest.mark.parametrize('lens', [(1, 4), ('dyn',)], ids=['static', 'dyn'])
def test_talker_profile_parity(tk_ir, lens):
    from runtime.ov_talker import OVTalkerDecodeGraph, compile_talker

    comp = compile_talker(tk_ir, 'CPU', lens=lens)
    g0 = OVTalkerDecodeGraph(compiled=comp, ring=True, pin_sos=True, wrap_prefill='split2', profile=False)
    g1 = OVTalkerDecodeGraph(compiled=comp, ring=True, pin_sos=True, wrap_prefill='split2', profile=True)
    torch.manual_seed(5)
    for n in [4, 1, 1, 6, 7, 1, 5]:
        x = torch.randn(1, n, D)
        y0 = g0.step(x) if n == 1 else g0.prefill(x)
        y1 = g1.step(x) if n == 1 else g1.prefill(x)
        torch.testing.assert_close(y1, y0, atol=1e-5, rtol=1e-5)
    pr = g1.stats['profile']
    assert g1.stats['wrap_windowed'] >= 1
    assert pr['calls'] > 0
    for k in ('hide_sec', 'feeds_sec', 'set_sec', 'infer_sec', 'out_sec'):
        assert pr[k] > 0.0, k


# ------------------------------------------------------------------ 5. AsyncHiFT affinity
def test_async_hift_affinity():
    from runtime.async_hift import AsyncHiFT, parse_affinity

    assert parse_affinity(None) is None
    assert parse_affinity('') is None
    assert parse_affinity('0,2') == 0b101
    assert parse_affinity('4-7') == 0xF0
    assert parse_affinity('0-1,3') == 0b1011
    assert parse_affinity([0, 1]) == 0b11
    assert parse_affinity(5) == 5
    for bad in ('-1', '5-2', 0, -3, True):
        with pytest.raises(ValueError):
            parse_affinity(bad)

    class Dummy:
        scale, total_samples, total_frames = 480, 0, 0

        def feed(self, mel, finalize=False, flush_tail=False):
            n = int(mel.size(-1))
            self.total_frames += n
            out = mel.new_zeros((1, n * self.scale))
            if finalize or flush_tail:
                self.total_samples = self.total_frames * self.scale
            return out

    ah = AsyncHiFT(Dummy(), affinity='0')
    ah.feed(torch.zeros(1, 80, 2), flush_tail=True)
    ah.drain()
    ah.close()
    assert ah.affinity_applied is True
    assert ah.stats['blocks'] == 1


# ------------------------------------------------------------------ 6. bench.concurrency LIV-015 flags
def test_concurrency_liv015_chain_flags(tk_ir, cosy_irs, tmp_path, monkeypatch):
    from bench import concurrency as cc
    import export.upstream_load as ul

    flow_ir, hift_ir = cosy_irs
    out = tmp_path / 'liv015_conc.json'
    monkeypatch.setattr(ul, 'load_flow_hift', lambda model_dir, keep=None: (None, tiny_hift(), None, None))
    monkeypatch.setattr(sys, 'argv', [
        'bench.concurrency',
        '--chain',
        '--talker_ir', tk_ir, '--talker_device', 'CPU', '--talker_lens', 'dyn', '--talker_cond_len', '3',
        '--flow_ir', flow_ir, '--flow_device', 'CPU', '--flow_buckets', 'lazy',
        '--hift_ir', hift_ir, '--hift_device', 'CPU', '--hift_buckets', 'lazy',
        '--model_dir', 'UNUSED',
        '--hift_async', '--hift_affinity', '0',
        '--flow_context_sec', '7.9',
        '--profile_prefill',
        '--torch_threads', '2',
        '--write_tokens', '20',
        '--chain_preroll', '2',
        '--warmup', '0.2', '--seconds', '0.6',
        '--timing_valid', 'true',
        '--allow_chunk_mismatch',
        '--out', str(out),
    ])
    old_threads = torch.get_num_threads()
    try:
        rc = cc.main()
    finally:
        torch.set_num_threads(old_threads)
    assert rc in (0, None)
    j = json.loads(out.read_text(encoding='utf-8'))
    assert j['buckets']['flow']['mode'] == 'lazy' and len(j['buckets']['flow']['compiled']) >= 1
    assert j['buckets']['hift']['mode'] == 'lazy' and len(j['buckets']['hift']['compiled']) >= 1
    assert 'buckets_after_warmup' in j
    assert 'timing_valid_reason' in j and j['min_sys_avail_mb'] is not None
    assert j['torch_threads'] == 2
    assert 'hift_compiled_properties' in j and len(j['hift_compiled_properties']) >= 1
    sp_solo = j['solo']['speech']
    assert sp_solo['_chain']['flow_capacity'] == 198
    assert sp_solo['_chain']['hift_affinity_applied'] is True
    assert sp_solo['prefill_infer_ms']['n'] >= 1
    for k in ('prefill_mask_ms', 'prefill_in_ms', 'prefill_out_ms'):
        assert k in sp_solo, k


# ------------------------------------------------------------------ 7. g1_thinker chunk scaling
def test_g1_thinker_chunk_scaling():
    from bench.g1_thinker import G1_LIMIT_MS, scale_steps_for_chunk

    steps = [dict(L=25, n1=12), dict(L=26, n1=18)]
    same, synth, note = scale_steps_for_chunk(steps, 1920, 1920)
    assert same == steps and synth is False and note is None

    scaled, synth, note = scale_steps_for_chunk(steps, 1920, 2560)
    assert synth is True and 'SYNTHETIC' in note
    assert scaled == [dict(L=33, n1=16), dict(L=34, n1=24)]
    assert round(G1_LIMIT_MS * 2560.0 / 1920.0, 1) == 1866.7


# ------------------------------------------------------------------ 8. talker_longclip core helpers
def test_talker_longclip_core(tk_ir, tmp_path):
    from bench import talker_longclip as tl
    from runtime.ov_talker import OVTalkerDecodeGraph, compile_talker

    # Build a synthetic Talker matching TinyTalker dimensions with stream_generate API
    class FakeTalker(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner
            self.speech_embedding = torch.nn.Embedding(64, D)
            self.eos_token = 62
            self.fill_token = 63
            self.speech_token_size = 61

        def sos_embed(self, dtype=None, device=None):
            return self.speech_embedding.weight[61].reshape(1, 1, -1).to(dtype=dtype, device=device)

        def task_embed(self, dtype=None, device=None):
            return self.speech_embedding.weight[60].reshape(1, 1, -1).to(dtype=dtype, device=device)

        def stream_generate(self, state, cond_chunk=None, finalize=False, max_speech_tokens=5, **kw):
            pieces = []
            if cond_chunk is not None:
                pieces.append(cond_chunk)
            if finalize:
                pieces.append(self.task_embed(dtype=state.dtype, device=state.device))
            if state.pending is not None:
                pieces.insert(0, state.pending)
                state.pending = None
            lm_in = torch.cat(pieces, dim=1)
            state.n_seg += 1
            n_out = 0
            for i in range(max_speech_tokens):
                if state.graph is not None:
                    _ = state.graph.step(lm_in) if lm_in.size(1) == 1 else state.graph.prefill(lm_in)
                tok = (state.n_seg * 7 + i) % 50
                if i == max_speech_tokens - 1 and not finalize:
                    state.n_fill += 1
                    state.last_stop_reason = 'fill'
                    state.seg_lens.append(n_out)
                    return
                state.decoded.append(tok)
                n_out += 1
                yield tok
                lm_in = self.speech_embedding.weight[tok].reshape(1, 1, -1)
            state.last_stop_reason = 'eos' if finalize else 'segment_cap'
            state.seg_lens.append(n_out)

    # Save synthetic golden modules_*.npz
    gdir = tmp_path / 'golden'
    gdir.mkdir()
    rng = np.random.default_rng(3)
    for item_id in ('zh2en_01', 'zh2en_02'):
        arrs = {f'talker.fusion/{i:04d}/out': rng.standard_normal((1, 4, D)).astype(np.float32) for i in range(4)}
        np.savez(gdir / f'modules_{item_id}.npz', **arrs)

    groups = tl.parse_groups(str(gdir))
    assert groups == [('zh2en', ['zh2en_01', 'zh2en_02'])]
    conds, meta = tl.load_group_conds(str(gdir), ['zh2en_01', 'zh2en_02'])
    assert meta['n_writes'] == 8 and meta['total_cond_tokens'] == 32 and len(conds) == 8

    tk = FakeTalker(TinyTalker())
    comp = compile_talker(tk_ir, 'CPU', lens=('dyn',))
    g = OVTalkerDecodeGraph(compiled=comp, ring=True, pin_sos=True, wrap_prefill='split2', on_nan='raise')
    r_ov = tl.run_talker_arm(tk, conds, graph=g, sampling='greedy', max_speech_tokens=5)
    r_ref = tl.run_talker_arm(tk, conds, graph=None, sampling='greedy', max_speech_tokens=5)
    assert r_ov['wraps'] >= 2
    assert r_ov['first_wrap_token_idx'] is not None
    cmp = tl.token_compare(r_ov['tokens'], r_ref['tokens'], r_ov['seg_lens'], r_ref['seg_lens'],
                           wrap_idx=r_ov['first_wrap_token_idx'])
    assert cmp['token_agree'] == 1.0 and cmp['token_agree_pre_wrap'] == 1.0 and cmp['token_agree_post_wrap'] == 1.0
    assert cmp['seg_len_mae'] == 0.0


# ------------------------------------------------------------------ 9. vocode no_offline + flow_context_sec
def test_vocode_no_offline_and_flow_context_sec(cosy_irs, tmp_path):
    import openvino as ov
    from bench import vocoder_parity as vp
    from runtime.ov_flow import OVFlow
    from runtime.ov_hift import OVHiFT

    flow_ir, hift_ir = cosy_irs
    core = ov.Core()
    ref_flow = tiny_flow()
    ref_hift = tiny_hift()
    ov_flow = OVFlow(flow_ir, 'CPU', buckets='lazy', core=core)
    ov_hift = OVHiFT(hift_ir, ref_hift, 'CPU', buckets='lazy', core=core)

    wav_dir = tmp_path / 'wav'
    manifest = tmp_path / 'asr_manifest.jsonl'
    rows = [dict(id='zh2en_01', tokens=[i % 20 for i in range(60)], audio=None, text=None)]
    res = vp.run_vocode(
        dict(no_offline=True, flow_context_sec=7.9, ode_steps=2,
             save_wav=str(wav_dir), asr_manifest=str(manifest)),
        ref_flow, ref_hift, rows, frontend=None, ov=(ov_flow, ov_hift),
    )
    assert res['conditions']['no_offline'] is True
    assert res['conditions']['flow_context_sec'] == 7.9
    assert res['summary']['ov_wav_bad'] == 0
    item = res['items'][0]
    assert 'offline' not in item
    assert item['live']['flow_capacity'] == 198
    assert item['live']['flow_context_sec'] == 7.9
    assert (wav_dir / 'zh2en_01_ov_live.wav').is_file()
    assert (wav_dir / 'zh2en_01_ref_live.wav').is_file()
    assert not (wav_dir / 'zh2en_01_ov.wav').exists()
    assert manifest.is_file() and len(manifest.read_text(encoding='utf-8').strip().splitlines()) == 2

