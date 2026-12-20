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
    man = tmp_path / 'asr.jsonl'
    out = vp.run_vocode(dict(ode_steps=5, save_wav=str(tmp_path / 'wav'), asr_manifest=str(man), share_noise=True),
                        flow, hift, rows,
                        dict(campplus=fake_spk), (ov_flow, o_h))
    it = out['items'][0]
    # LIV-011: aligned metrics (same noise table, same HiFT host parts / source)
    assert out['conditions']['noise']['shared'] and out['conditions']['hift_host_shared']
    assert it['offline']['mel']['cos_centered'] > 0.999 and it['live']['mel']['cos_centered'] > 0.999, it
    assert it['hift_on_ref_mel']['snr_db'] > 40 and it['shared_source']['snr_db'] > 25, it
    assert it['offline']['raw_snr_db'] > 25 and it['live']['raw_snr_db'] > 25, it
    assert it['offline']['f0']['voiced_agree'] > 0.95 and it['offline']['health']['ok']
    assert it['offline']['env_corr'] > 0.99 and out['summary']['offline_env_corr_min'] > 0.99
    assert out['summary']['ov_wav_bad'] == 0 and out['summary']['offline_lsd_max'] < 2
    rows_m = [json.loads(x) for x in man.read_text(encoding='utf-8').splitlines()]
    assert {r['kind'] for r in rows_m} == {'ov', 'ref', 'ov_live', 'ref_live'} and all(r['ok'] for r in rows_m)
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


# ------------------------------------------------------------------ LIV-010: HiFT static buckets on GPU
def _gpu():
    import openvino as ov
    return next((d for d in ov.Core().available_devices if d.startswith('GPU')), None)


def test_upsample_conv_matches_module(hift):
    from export.hift_step import upsample_conv
    torch.manual_seed(5)
    x = torch.randn(1, 32, 23)
    for m in hift.ups:
        with torch.no_grad():
            torch.testing.assert_close(upsample_conv(m, x), m(x), atol=0, rtol=0)
        x = torch.randn(1, m.out_channels, 23)


def test_hift_ir_has_no_interpolate_and_static_irs(hift_ir):
    import openvino as ov
    core = ov.Core()
    meta = json.load(open(f'{hift_ir}/hift_meta.json', encoding='utf-8'))
    assert meta['static_irs'] == {'64': 'hift_T64.xml', '128': 'hift_T128.xml'}
    for name in ['hift.xml'] + list(meta['static_irs'].values()):
        m = core.read_model(f'{hift_ir}/{name}')
        assert 'Interpolate' not in {o.get_type_name() for o in m.get_ops()}, name
        if name != 'hift.xml':
            assert m.inputs[0].get_partial_shape().is_static


def test_hift_static_irs_used_and_lazy_reshape(hift, hift_ir):
    o = OVHiFT(hift_ir, hift, 'CPU', buckets=(64, 128), bucket_step=32)
    assert o.static_ir == {64: True, 128: True}
    mel = torch.from_numpy(vp.smooth_mel(150, np.random.default_rng(2))[None])
    a, _ = hift.inference(mel, finalize=True)
    b, _ = o.inference(mel, finalize=True)                       # 150 > 128 -> lazy bucket 160 by reshape
    assert o.stats['lazy_compiles'] == 1 and o.static_ir[160] is False
    assert vp.snr_db(b.numpy(), a.numpy()) > 50


@pytest.mark.parametrize('buckets', [(64, 128), 'dyn'])
def test_hift_gpu_static_and_dyn(hift, hift_ir, buckets):
    """The LIV-009 A-machine failure (static-shape GPU build of Interpolate->Convolution) reproduced on Iris Xe;
    after the rewrite both the static per-bucket IRs and the dynamic graph build and match torch on GPU."""
    dev = _gpu()
    if not dev:
        pytest.skip('no OpenVINO GPU on this machine')
    o = OVHiFT(hift_ir, hift, dev, buckets=buckets, precision='f32')
    mel = torch.from_numpy(vp.smooth_mel(90, np.random.default_rng(0))[None])
    for fin in (True, False):
        a, _ = hift.inference(mel, finalize=fin)
        b, _ = o.inference(mel, finalize=fin)
        assert vp.snr_db(b.numpy(), a.numpy()) > 40


def test_npu_compile_watchdog(tmp_path, monkeypatch):
    """LIV-010: flow on NPU gives up after --npu_compile_timeout (json written, rc 3) instead of hanging 25 min;
    other devices / components get no watchdog."""
    import argparse
    import os
    import time as _t
    from bench import component_parity as cp
    codes = []
    monkeypatch.setattr(os, '_exit', lambda c: codes.append(c))
    out = tmp_path / 'npu.json'
    a = argparse.Namespace(device='NPU', component='flow', npu_compile_timeout=0.2, out=str(out))
    wd = cp._npu_compile_watchdog(a, {'args': 'x'})
    _t.sleep(0.6)
    assert codes == [3] and json.loads(out.read_text(encoding='utf-8'))['npu_compile_timeout']['gave_up']
    wd = cp._npu_compile_watchdog(argparse.Namespace(device='NPU', component='flow', npu_compile_timeout=0.2,
                                                     out=str(tmp_path / 'b.json')), {})
    wd.cancel()                                          # compiled in time
    _t.sleep(0.4)
    assert codes == [3] and not (tmp_path / 'b.json').exists()
    for dev, comp, to in (('GPU.0', 'flow', 1), ('NPU', 'talker', 1), ('NPU', 'flow', 0)):
        assert cp._npu_compile_watchdog(argparse.Namespace(device=dev, component=comp, npu_compile_timeout=to,
                                                           out='x'), {}) is None


def test_cli_hift_dyn_and_default_device(hift_ir, tmp_path, monkeypatch):
    """hift bench defaults to CPU since LIV-011 (DEFAULT_PLACEMENT; GPU HiFT broken on A), --buckets dyn reported,
    static_ir map."""
    import argparse
    from bench import component_parity as cp
    seen = {}
    monkeypatch.setattr(cp, '_run_decoder_component',
                        lambda a, opt, out, rng, core: seen.update(dev=a.device, cb=opt['on_compiled']) or {})
    for argv, dev in ((['hift', '--ir_dir', hift_ir, '--model_dir', 'M', '--out', str(tmp_path / 'h.json')], 'CPU'),
                      (['hift', '--ir_dir', hift_ir, '--model_dir', 'M', '--device', 'GPU.0', '--out',
                        str(tmp_path / 'g.json')], 'GPU.0'),
                      (['frontend', '--model_dir', 'M', '--out', str(tmp_path / 'f.json')], 'CPU')):
        monkeypatch.setattr(sys, 'argv', ['cp'] + argv)
        assert cp.main() == 0 and seen['dev'] == dev and seen['cb'] is None
    res = vp.run_hift(dict(ir_dir=hift_ir, device='CPU', buckets='dyn', skip_acc=True, hift_speed_frames=200,
                           block_frames=60), tiny_hift(), rng=np.random.default_rng(0))
    assert res['buckets'] == 'dyn' and res['static_ir'] == {'dyn': False}
    res = vp.run_hift(dict(ir_dir=hift_ir, device='CPU', buckets=[64, 128], skip_acc=True, hift_speed_frames=200,
                           block_frames=60), tiny_hift(), rng=np.random.default_rng(0))
    assert res['static_ir']['64'] and res['static_ir']['128']
