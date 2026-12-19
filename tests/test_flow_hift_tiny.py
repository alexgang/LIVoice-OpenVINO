"""LIV-009 tiny-config parity: CosyVoice3 Flow (flow_pre + bucketed DiT estimator, host ODE/CFG) and causal HiFT
(conv body on OV, F0/source/STFT on the host) vs the upstream torch modules, through upstream's own decode code
(SI._flow_infer, SI.decode_speech, _stream_decode_speech_impl, SlidingSpeechDecoder, BoundedCausalHiFT)."""
import json
import subprocess
import sys

import numpy as np
import pytest
import torch

from tiny_cosy import tiny_flow, tiny_hift

from bench import vocoder_parity as vp
from export.export_flow import export_flow
from export.export_hift import export_hift
from runtime.ov_flow import OVFlow, OVFlowEstimator, chunk_bias
from runtime.ov_hift import OVHiFT


@pytest.fixture(scope='module')
def flow():
    return tiny_flow()


@pytest.fixture(scope='module')
def hift():
    return tiny_hift()


@pytest.fixture(scope='module')
def flow_ir(flow, tmp_path_factory):
    d = tmp_path_factory.mktemp('flow')
    meta = export_flow(flow, str(d), 'fp16', buckets=(64, 128), log=lambda *_: None)
    assert meta['static_chunk_size'] == 8 and meta['pre_lookahead_len'] == 3 and meta['rot_dim'] == 16
    return str(d)


@pytest.fixture(scope='module')
def hift_ir(hift, tmp_path_factory):
    d = tmp_path_factory.mktemp('hift')
    meta = export_hift(hift, str(d), 'fp16', buckets=(64, 128), log=lambda *_: None)
    assert meta['up'] == 120 and meta['samples_per_frame'] == 480
    return str(d)


@pytest.fixture(scope='module')
def ov_flow(flow_ir):
    return OVFlow(flow_ir, 'CPU', buckets=(64, 128))


def test_chunk_bias_matches_upstream():
    from cosyvoice.utils.mask import add_optional_chunk_mask
    x = torch.zeros(1, 20, 4)
    m = torch.ones(1, 1, 20, dtype=torch.bool)
    want = add_optional_chunk_mask(x, m, False, False, 0, 8, -1)[0].numpy()
    got = chunk_bias(20, 24, 8, True)[0, 0]
    assert (np.isfinite(got[:20, :20]) == want).all() and not np.isfinite(got[:20, 20:]).any()
    full = chunk_bias(20, 24, 8, False)[0, 0]
    assert np.isfinite(full[:, :20]).all() and not np.isfinite(full[:, 20:]).any()


@pytest.mark.parametrize('fin,stream', [(True, False), (False, True), (True, True)])
def test_flow_inference_matches(flow, ov_flow, fin, stream):
    from model.model_si import SI
    torch.manual_seed(3)
    SI._set_ode_steps(flow, 5)
    SI._set_ode_steps(ov_flow, 5)
    tok, pt, pf, emb = torch.randint(0, 100, (1, 30)), torch.randint(0, 100, (1, 7)), torch.randn(1, 14, 80), \
        torch.randn(1, 192)
    args = (tok, torch.tensor([30]), pt, torch.tensor([7]), pf, torch.tensor([14]), emb)
    a = SI._flow_infer(flow, *args, streaming=stream, finalize=fin)
    b = SI._flow_infer(ov_flow, *args, streaming=stream, finalize=fin)
    assert a.shape == b.shape == (1, 80, 60 if fin else 54)
    torch.testing.assert_close(b, a, atol=5e-3, rtol=5e-3)


def test_estimator_dropin_and_lazy_bucket(flow, flow_ir):
    """OVFlowEstimator plugged into the upstream torch CFM (estimator path of ConditionalCFM.forward_estimator);
    a length above the largest bucket compiles a new one."""
    from model.model_si import SI
    est = OVFlowEstimator(flow_ir, 'CPU', buckets=(64,), bucket_step=32)
    ref = tiny_flow()
    tok, pt, pf, emb = torch.randint(0, 100, (1, 40)), torch.randint(0, 100, (1, 5)), torch.randn(1, 10, 80), \
        torch.randn(1, 192)
    args = (tok, torch.tensor([40]), pt, torch.tensor([5]), pf, torch.tensor([10]), emb)
    SI._set_ode_steps(ref, 5)
    want = SI._flow_infer(ref, *args, streaming=True, finalize=False)
    ref.decoder.estimator = est
    got = SI._flow_infer(ref, *args, streaming=True, finalize=False)
    torch.testing.assert_close(got, want, atol=5e-3, rtol=5e-3)
    assert est.stats['lazy_compiles'] == 1 and est.buckets == [64, 96]


def test_dyn_buckets(flow, flow_ir):
    from model.model_si import SI
    ov = OVFlow(flow_ir, 'CPU', buckets='dyn')
    SI._set_ode_steps(flow, 3)
    SI._set_ode_steps(ov, 3)
    tok, pt, pf, emb = torch.randint(0, 100, (1, 12)), torch.zeros(1, 0, dtype=torch.long), torch.zeros(1, 0, 80), \
        torch.randn(1, 192)
    args = (tok, torch.tensor([12]), pt, torch.tensor([0]), pf, torch.tensor([0]), emb)
    torch.testing.assert_close(SI._flow_infer(ov, *args, streaming=False, finalize=True),
                               SI._flow_infer(flow, *args, streaming=False, finalize=True), atol=5e-3, rtol=5e-3)


def test_hift_matches(hift, hift_ir):
    o = OVHiFT(hift_ir, hift, 'CPU', buckets=(64, 128))
    torch.manual_seed(0)
    mel = torch.from_numpy(vp.smooth_mel(90, np.random.default_rng(0))[None])
    for fin in (True, False):
        a, _ = hift.inference(mel, finalize=fin)
        b, _ = o.inference(mel, finalize=fin)
        assert a.shape == b.shape
        assert vp.snr_db(b.numpy(), a.numpy()) > 50
    blocks = vp.hift_blocks(400, 50, 60)                          # 8 s > 2 s context -> rolling crops
    from inference.hift_stream import BoundedCausalHiFT
    mel = torch.from_numpy(vp.smooth_mel(400, np.random.default_rng(1))[None])

    def run(h):
        b = BoundedCausalHiFT(h, context_sec=2., rolling=True)
        out, s = [], 0
        for i, n in enumerate(blocks):
            out.append(b.feed(mel[:, :, s:s + n], finalize=i == len(blocks) - 1))
            s += n
        return torch.cat(out, -1).numpy(), b.crops

    (wa, ca), (wb, cb) = run(hift), run(o)
    assert wa.size == wb.size == 400 * 480 and ca == cb > 0
    assert vp.snr_db(wb, wa) > 50, vp.snr_db(wb, wa)


def test_decode_paths_end_to_end(flow, hift, ov_flow, hift_ir, tmp_path):
    """Upstream SI.decode_speech / decode_speech_segment / SlidingSpeechDecoder with (OVFlow, OVHiFT) vs torch."""
    Host = vp.decoder_host_cls()
    o_h = OVHiFT(hift_ir, hift, 'CPU', buckets=(64, 128, 256))
    ref, ov = Host(flow, hift), Host(ov_flow, o_h)
    rng = np.random.default_rng(4)
    toks = [int(t) for t in rng.integers(0, 100, 90)]
    p_tok = rng.integers(0, 100, 10)
    p_feat = torch.from_numpy(vp.smooth_mel(20, rng).T[None].copy())
    spk = rng.standard_normal(192).astype(np.float32)
    a = ref.decode_speech(toks, spk_emb=spk, prompt_speech_tokens=p_tok, prompt_feat=p_feat, ode_steps=5)
    b = ov.decode_speech(toks, spk_emb=spk, prompt_speech_tokens=p_tok, prompt_feat=p_feat, ode_steps=5)
    assert vp.snr_db(b.numpy(), a.numpy()) > 25
    sa = ref.decode_speech_segment(toks, spk_emb=spk, prompt_speech_tokens=p_tok, prompt_feat=p_feat, ode_steps=5)
    sb = ov.decode_speech_segment(toks, spk_emb=spk, prompt_speech_tokens=p_tok, prompt_feat=p_feat, ode_steps=5)
    assert sb.n_samples == sa.n_samples == 90 * 2 * 480
    assert vp.mel_metrics(sb.mel.numpy(), sa.mel.numpy())['cos_centered'] > 0.999
    vref = vp._voice_ref(spk, p_tok, p_feat)
    la, _, _ = vp.live_decode(ref, toks, vref, block_tokens=48, context_sec=2.)
    lb, ts, st = vp.live_decode(ov, toks, vref, block_tokens=48, context_sec=2.)
    assert la.size == lb.size == 90 * 960 and st['blocks'] >= 2
    assert vp.snr_db(lb, la) > 25


def test_bench_flow_hift_vocode(flow, hift, flow_ir, hift_ir, ov_flow, tmp_path):
    """bench functions behind component_parity flow / hift / vocode (tiny in-process references)."""
    res = vp.run_flow(dict(ir_dir=flow_ir, device='CPU', buckets=[64, 128], n_tokens=60, prompt_len=6,
                           flow_calls=6, context_tokens=30), flow, np.random.default_rng(0))
    acc = res['accuracy']
    assert acc['cos_centered_min'] > 0.999 and acc['calls'] >= 2 and acc['offline_full']['cos_centered'] > 0.999
    assert res['speed']['flow_call_ms']['n'] == 5 and res['speed']['ms_per_audio_sec'] > 0
    res = vp.run_hift(dict(ir_dir=hift_ir, device='CPU', buckets=[128, 256], hift_frames=300,
                           hift_speed_frames=300, block_frames=60, save_wav=str(tmp_path)), hift,
                      rng=np.random.default_rng(0))
    assert res['accuracy']['stream']['snr_db'] > 40 and res['speed']['feed_ms']['n'] > 0
    assert (tmp_path / 'hift_ov_stream.wav').exists()
    # vocode: tokens jsonl (LIV-002 results.jsonl format) + items jsonl with a source wav
    wav = tmp_path / 'src.wav'
    vp.save_wav(str(wav), 0.3 * np.sin(np.arange(16000 * 3) * 0.05), 16000)
    (tmp_path / 'res.jsonl').write_text(json.dumps(dict(id='a', speech_tokens=list(range(5, 75)))) + '\n' +
                                        json.dumps(dict(id='b', speech_tokens=[])) + '\n', encoding='utf-8')
    (tmp_path / 'items.jsonl').write_text(json.dumps(dict(id='a', audio=str(wav))) + '\n', encoding='utf-8')
    rows = vp.read_token_rows(str(tmp_path / 'res.jsonl'), str(tmp_path / 'items.jsonl'))
    assert [r['id'] for r in rows] == ['a'] and rows[0]['audio'] == str(wav)
    o_h = OVHiFT(hift_ir, hift, 'CPU', buckets=(64, 128, 256))
    fake_spk = lambda w: np.ones(192, np.float32)                                          # noqa: E731
    out = vp.run_vocode(dict(ode_steps=5, save_wav=str(tmp_path / 'wav')), flow, hift, rows,
                        dict(campplus=fake_spk), (ov_flow, o_h))
    it = out['items'][0]
    assert it['offline']['snr_db'] > 25 and it['live']['snr_db'] > 25, it
    assert (tmp_path / 'wav' / 'a_ov_live.wav').exists() and (tmp_path / 'wav' / 'a_ref.wav').exists()


def test_cli_flow_speed_only(flow_ir, tmp_path):
    from test_thinker_tiny import ROOT_M
    out = tmp_path / 'f.json'
    r = subprocess.run([sys.executable, '-m', 'bench.component_parity', 'flow', '--ir_dir', flow_ir, '--device',
                        'CPU', '--skip_acc', '--buckets', '64', '128', '--prompt_len', '4', '--flow_calls', '4',
                        '--context_tokens', '20', '--out', str(out)], cwd=ROOT_M, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    j = json.loads(out.read_text(encoding='utf-8'))
    assert j['speed']['flow_call_ms']['n'] == 3 and j['buckets'] == [64, 128]
