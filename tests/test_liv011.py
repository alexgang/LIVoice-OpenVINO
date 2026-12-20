"""LIV-011: aligned vocode comparison (shared noise / source), intelligibility path, HiFT NaN guard + feed dump,
gather upsample export, ov_bisect fault localisation, upstream-order speech chain worker, Talker prefill diagnosis."""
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
from runtime.ov_flow import OVFlow
from runtime.ov_hift import OVHiFT


@pytest.fixture(scope='module')
def flow():
    return tiny_flow()


@pytest.fixture(scope='module')
def hift():
    return tiny_hift()


@pytest.fixture(scope='module')
def flow_ir(flow, tmp_path_factory):
    d = tmp_path_factory.mktemp('flow11')
    export_flow(flow, str(d), 'fp16', buckets=(64, 128, 256), log=lambda *_: None)
    return str(d)


@pytest.fixture(scope='module')
def hift_ir(hift, tmp_path_factory):
    d = tmp_path_factory.mktemp('hift11')
    export_hift(hift, str(d), 'fp16', buckets=(64, 128), log=lambda *_: None)
    return str(d)


@pytest.fixture(scope='module')
def talker_ir(tmp_path_factory):
    from export.export_talker import export_talker
    from test_talker_tiny import TinyTalker
    d = tmp_path_factory.mktemp('tk11')
    export_talker(TinyTalker(), str(d), lens=(1, 4), max_len=24, bridge_len=0, weights='fp16', log=lambda *_: None,
                  dyn_len=4)
    return str(d)


# ------------------------------------------------------------------ (1) vocode comparison
def test_shared_noise_and_aligned_metrics(flow, hift, flow_ir, hift_ir):
    ov_flow = OVFlow(flow_ir, 'CPU', buckets=(64, 128, 256))
    ov_flow.decoder.rand_noise = ov_flow.decoder.rand_noise + 0.5        # simulate a mismatching exported table
    info = vp.share_flow_noise(flow, ov_flow, share=False)
    assert info['table_max_abs_diff'] == pytest.approx(0.5, abs=1e-5) and not info['shared']
    Host = vp.decoder_host_cls()
    o_h = OVHiFT(hift_ir, hift, 'CPU', buckets=(64, 128, 256))
    toks = [int(t) for t in np.random.default_rng(1).integers(0, 100, 80)]
    _, m_bad, _ = vp.offline_decode(Host(ov_flow, o_h), toks)
    _, m_ref, s_ref = vp.offline_decode(Host(flow, hift), toks)
    bad = vp.mel_metrics(m_bad.numpy(), m_ref.numpy())['cos_centered']
    info = vp.share_flow_noise(flow, ov_flow, share=True)
    assert info['shared'] and float((ov_flow.decoder.rand_noise - flow.decoder.rand_noise).abs().max()) == 0
    w_ov, m_ov, _ = vp.offline_decode(Host(ov_flow, o_h), toks)
    good = vp.mel_metrics(m_ov.numpy(), m_ref.numpy())['cos_centered']
    assert good > 0.999 and good > bad
    w_ref = Host(flow, hift).decode_speech(toks, ode_steps=5).numpy().reshape(-1)     # offline_decode == upstream
    np.testing.assert_allclose(vp.offline_decode(Host(flow, hift), toks)[0], w_ref, atol=1e-6)
    m = vp.aligned_metrics(w_ov, w_ref, m_ov, m_ref, hift)
    assert m['health']['ok'] and m['lsd_db'] < 2 and m['f0']['voiced_agree'] > 0.95 and m['logmel_l1_db'] < 3
    assert m['env_corr'] > 0.99 and vp.env_corr(w_ov, -w_ov) == 1.0
    same = vp.f0_compare(hift, m_ref, m_ref)
    assert same['voiced_agree'] == 1.0 and same.get('cents_rmse', 0) == 0
    nan = w_ov.copy()
    nan[:10] = np.nan
    h = vp.wav_health(nan)
    assert h['nonfinite'] == 10 and not h['ok'] and vp.wav_health(np.zeros(100))['all_zero']


def test_vocode_ov_only_manifest(flow, hift, flow_ir, hift_ir, tmp_path):
    ov_flow = OVFlow(flow_ir, 'CPU', buckets=(64, 128, 256))
    o_h = OVHiFT(hift_ir, hift, 'CPU', buckets=(64, 128, 256))
    rows = [dict(id='zh2en_01', tokens=list(range(5, 65)), audio=None, text='hello world')]
    man = tmp_path / 'm.jsonl'
    out = vp.run_vocode(dict(ode_steps=5, save_wav=str(tmp_path / 'w'), ov_only=True, asr_manifest=str(man)),
                        None, hift, rows, None, (ov_flow, o_h))
    it = out['items'][0]
    assert it['offline']['health']['ok'] and it['live']['health']['ok'] and 'hift_on_ref_mel' not in it
    rows_m = [json.loads(x) for x in man.read_text(encoding='utf-8').splitlines()]
    assert [r['kind'] for r in rows_m] == ['ov', 'ov_live'] and rows_m[0]['lang'] == 'en'
    assert out['summary'] == dict(items=1, ov_wav_bad=0)
    assert vp.item_lang('en2zh_03') == 'zh' and vp.item_lang('foo') is None


def test_asr_roundtrip_dry_run_and_scoring(tmp_path):
    from tools import asr_roundtrip as ar
    assert ar.error_rate('今天天气', '今天天气好', 'zh') == 0.2
    assert ar.error_rate('hello there world', 'hello world', 'en') == 0.5
    rows = [dict(id='a', kind=k, lang='en', text='a b c d') for k in ('ref', 'ov', 'ref_live', 'ov_live')]
    texts = {('a', 'ref'): 'a b c d', ('a', 'ov'): 'a b c', ('a', 'ref_live'): 'a b x d', ('a', 'ov_live'): 'a b x d'}
    s = ar.score(rows, texts)['a']
    assert s['ov']['vs_ref_render'] == 0.25 and s['ov_live']['vs_ref_render'] == 0.0 and s['ref']['vs_text'] == 0
    man = tmp_path / 'm.jsonl'
    man.write_text('\n'.join(json.dumps(dict(r, wav='x.wav')) for r in rows), encoding='utf-8')
    assert ar.main(['--manifest', str(man), '--out', str(tmp_path / 'o.json'), '--dry_run', '--kinds', 'ov']) == 0
    j = json.loads((tmp_path / 'o.json').read_text(encoding='utf-8'))
    assert j['dry_run'] and j['n'] == 1


# ------------------------------------------------------------------ (2) HiFT GPU guard / tools
class _NaNReq:
    def __init__(self, req, exc=False):
        self.req, self.exc = req, exc

    def infer(self, feeds):
        if self.exc:
            raise RuntimeError('could not create a primitive descriptor for the concat primitive.')
        self.req.infer(feeds)

    def get_tensor(self, name):
        t = self.req.get_tensor(name)
        return type('T', (), dict(data=np.full(t.data.shape, np.nan, np.float32)))()


def test_hift_on_nan_modes_and_dump(hift, hift_ir, tmp_path):
    mel = torch.from_numpy(vp.smooth_mel(60, np.random.default_rng(0))[None])
    want, _ = hift.inference(mel, finalize=True)
    o = OVHiFT(hift_ir, hift, 'CPU', buckets=(64,), dump_feeds=str(tmp_path / 'f'), dump_tag='t')
    o.requests[64] = _NaNReq(o.requests[64])
    got, _ = o.inference(mel, finalize=True)
    assert o.stats['nonfinite_calls'] == 1 and not np.isfinite(got.numpy()).all()
    z = np.load(tmp_path / 'f' / 't_0_T64.npz')
    assert set(z.files) == {'x', 's_stft'} and z['x'].shape == (1, 80, 64)
    o = OVHiFT(hift_ir, hift, 'CPU', buckets=(64,), on_nan='raise')
    o.requests[64] = _NaNReq(o.requests[64])
    with pytest.raises(FloatingPointError):
        o.inference(mel, finalize=True)
    for exc in (False, True):
        o = OVHiFT(hift_ir, hift, 'CPU', buckets=(64,), on_nan='fallback')
        o.requests[64] = _NaNReq(o.requests[64], exc=exc)
        got, _ = o.inference(mel, finalize=True)
        got2, _ = o.inference(mel, finalize=True)
        assert o.stats['fallbacks'] == 1 and vp.snr_db(got.numpy(), want.numpy()) > 50
        assert vp.snr_db(got2.numpy(), want.numpy()) > 50
    with pytest.raises(ValueError):
        OVHiFT(hift_ir, hift, 'CPU', on_nan='bogus')


def test_gather_upsample_export(hift, tmp_path):
    import openvino as ov
    from export.hift_step import upsample_conv
    torch.manual_seed(5)
    x = torch.randn(1, 32, 23)
    for m in hift.ups:
        with torch.no_grad():
            torch.testing.assert_close(upsample_conv(m, x, 'gather'), m(x), atol=0, rtol=0)
        x = torch.randn(1, m.out_channels, 23)
    meta = export_hift(hift, str(tmp_path), 'fp16', buckets=(64,), log=lambda *_: None, upsample='gather')
    assert meta['upsample'] == 'gather'
    ops = {o.get_type_name() for o in ov.Core().read_model(str(tmp_path / 'hift_T64.xml')).get_ops()}
    assert 'Interpolate' not in ops and 'Gather' in ops
    mel = torch.from_numpy(vp.smooth_mel(60, np.random.default_rng(0))[None])
    for b in ((64,), 'dyn'):
        o = OVHiFT(str(tmp_path), hift, 'CPU', buckets=b)
        assert vp.snr_db(o.inference(mel, True)[0].numpy(), hift.inference(mel, True)[0].numpy()) > 50


def _toy_model(path):
    import openvino as ov
    import openvino.opset13 as ops
    x = ops.parameter([1, 4, 16], np.float32, name='x')
    a = ops.relu(x)
    a.set_friendly_name('relu')
    b = ops.multiply(a, ops.constant(np.full((1, 4, 1), 2.0, np.float32)))
    b.set_friendly_name('mul')
    c = ops.add(b, ops.constant(np.float32(1.0)))
    c.set_friendly_name('add')
    d = ops.sigmoid(c)
    d.set_friendly_name('sig')
    e = ops.multiply(d, x)
    e.set_friendly_name('out')
    ov.save_model(ov.Model([e], [x], 'toy'), str(path))


def test_ov_bisect_finds_injected_fault(tmp_path):
    import openvino as ov
    from tools import ov_bisect as ob
    xml = tmp_path / 'toy.xml'
    _toy_model(xml)
    core = ov.Core()

    class Faulty(ob.Bisector):                     # "device" = CPU, but every output downstream of 'add' is NaN
        def _infer(self, model, device, cfg):
            outs = super()._infer(model, device, cfg)
            if cfg is not self.cfg:
                return outs
            for i, r in enumerate(model.get_results()):
                seen, stack = set(), [r]
                while stack:
                    n = stack.pop()
                    seen.add(n.get_friendly_name())
                    stack += [n.input(k).get_source_output().get_node() for k in range(n.get_input_size())]
                if 'add' in seen:
                    outs[i] = np.full_like(outs[i], np.nan)
            return outs

    feeds = ob.make_inputs(core.read_model(str(xml)), 'randn')
    b = Faulty(core, str(xml), 'CPU', {'INFERENCE_PRECISION_HINT': 'f32'}, 'CPU', {'INFERENCE_PRECISION_HINT': 'f32'},
               feeds, 0.05, log=lambda *_: None)
    assert b.names == ['relu', 'mul', 'add', 'sig', 'out']
    assert b.final_output()['bad']
    al = b.mode_all()
    assert al['first_bad']['name'] == 'add' and al['n_bad'] == 3
    bi = b.bisect()
    assert bi['first_bad']['name'] == 'add' and bi['last_good']['name'] == 'mul' and bi['first_bad']['type'] == 'Add'
    assert 'isolated' in bi and bi['compiles'] <= 5
    # CLI, no fault: CPU vs CPU on a HiFT static IR
    hd = tmp_path / 'h'
    export_hift(tiny_hift(), str(hd), 'fp16', buckets=(64,), log=lambda *_: None)
    out = tmp_path / 'b.json'
    assert ob.main(['--xml', str(hd / 'hift_T64.xml'), '--device', 'CPU', '--precision', 'f32', '--mode', 'all',
                    '--out', str(out)]) == 0
    j = json.loads(out.read_text(encoding='utf-8'))
    assert not j['final']['bad'] and j['all']['first_bad'] is None and j['inputs']['s_stft'] == [1, 18, 64 * 120 + 1]


def test_hift_gpu_repro_cli_cpu(hift_ir, tmp_path):
    """tools/hift_gpu_repro.py: one variant per call; a failing compile is recorded, not raised."""
    from tools import hift_gpu_repro as hr
    rec = hr.run_variant(hift_ir, tiny_hift(), 'CPU', None, 'f32', {}, torch.from_numpy(
        vp.smooth_mel(60, np.random.default_rng(0))[None]), str(tmp_path), 'v')
    assert rec['ok'] and rec['stage'] == 'done' and rec['buckets'] == 'meta' and rec['snr_db'] > 50
    assert (tmp_path / 'v_0_T64.npz').exists()
    rec = hr.run_variant(hift_ir, tiny_hift(), 'CPU', 'dyn', 'f32', {'NOT_A_REAL_OPTION': 1}, None, None, 'x')
    assert not rec['ok'] and rec['stage'] == 'compile' and rec['error']


def test_parse_kv_and_default_placement():
    from runtime.devices import DEFAULT_PLACEMENT, parse_kv
    assert parse_kv(['A=YES', 'B=no', 'C=4', 'D=8.0', 'E=LOW']) == dict(A=True, B=False, C=4, D=8.0, E='LOW')
    assert DEFAULT_PLACEMENT['hift'] == 'CPU' and DEFAULT_PLACEMENT['talker'] == 'GPU.0'
    with pytest.raises(ValueError):
        parse_kv(['nokey'])


# ------------------------------------------------------------------ (3) concurrency: chain, prefill diagnosis
def test_talker_worker_prefill_wrap_diag(talker_ir):
    import openvino as ov
    from bench import concurrency as cc
    w = cc.TalkerWorker(talker_ir, 'CPU', {'INFERENCE_PRECISION_HINT': 'f32'}, ov.Core(), ['dyn'], prefill_every=4,
                        cond_len=5)
    for _ in range(40):
        w.one()
    out = w.take()
    p = out['_prefill']
    assert p['fresh'] >= 1 and p['wrap'] >= 1 and p['pieces_mean_wrap'] > p['pieces_mean_fresh']
    assert out['prefill_wrap_ms']['n'] == p['wrap'] and out['prefill_fresh_ms']['n'] == p['fresh']
    w = cc.TalkerWorker(talker_ir, 'CPU', {'INFERENCE_PRECISION_HINT': 'f32'}, ov.Core(), ['dyn'], prefill_every=4,
                        cond_len=5, reset_at_wrap=True)
    for _ in range(40):
        w.one()
    p = w.take()['_prefill']
    assert p['wrap'] == 0 and p['resets'] >= 1


def test_talker_prefill_diag_run(talker_ir):
    from bench import talker_prefill_diag as tp
    from runtime.ov_talker import compile_talker
    comp = compile_talker(talker_ir, 'CPU', lens=['dyn'], config={'INFERENCE_PRECISION_HINT': 'f32'})
    r = tp.run(talker_ir, comp, cond_len=5, positions=[1, 8, 20, 22, 30], gaps_ms=(0, 5), reps=2, gap_steps=3)
    bp = r['by_position']
    assert not bp['1']['wraps'] and bp['22']['wraps'] and bp['30']['wraps']
    assert bp['1']['pieces'] == 2 and bp['22']['pieces'] >= 4            # 5 = 4 + 1 fresh; wrap -> single steps
    assert set(r['by_gap']) == {'0', '5'} and r['verdict']['wrap_factor'] is not None


def test_speech_chain_worker(talker_ir, flow_ir, hift_ir, hift):
    import openvino as ov
    from bench import concurrency as cc
    core = ov.Core()
    f32 = {'INFERENCE_PRECISION_HINT': 'f32'}
    tk = cc.TalkerWorker(talker_ir, 'CPU', f32, core, ['dyn'], cond_len=3, reset_at_wrap=True)
    fl = OVFlow(flow_ir, 'CPU', buckets=(64, 128, 256), core=core)
    oh = OVHiFT(hift_ir, hift, 'CPU', buckets=(64, 128, 256), core=core)
    w = cc.SpeechChainWorker(tk, fl, oh, write_tokens=30, prompt_tokens=10)
    w.device = 'CPU'
    for _ in range(3):
        w.one()
    out = w.take()
    assert out['write_ms']['n'] == 3 and out['step_ms']['n'] == 90 and out['prefill_ms']['n'] == 3
    assert out['flow_ms']['n'] >= 3 and out['hift_ms']['n'] >= 3
    c = out['_chain']
    assert c['writes'] == 3 and c['flow_hift_blocks'] >= 3 and c['audio_sec'] == pytest.approx(90 / 25, abs=0.01)
    assert out['_prefill']['resets'] >= 1 and out['_prefill']['wrap'] == 0
    b = cc.chunk_budget(dict(speech=dict(write_ms=dict(p95=1500.0))), [w], 1920, 48)
    assert b['stages']['speech']['cost_ms'] == 1500.0 and b['all_stages_fit']


def test_concurrency_cli_priority_and_configs(talker_ir, tmp_path):
    from test_thinker_tiny import ROOT_M, tiny_model
    from export.export_thinker import export_thinker
    th = tmp_path / 'th'
    export_thinker(tiny_model(), torch.nn.Linear(64, 97, bias=False), str(th), lens=(1, 10), max_len=32,
                   log=lambda *_: None)
    out = tmp_path / 'c.json'
    r = subprocess.run([sys.executable, '-m', 'bench.concurrency', '--thinker_ir', str(th), '--thinker_device', 'CPU',
                        '--talker_ir', talker_ir, '--talker_device', 'CPU', '--talker_lens', 'dyn', '--gpu_priority',
                        '--talker_config', 'INFERENCE_NUM_THREADS=2', '--talker_cond_len', '5',
                        '--talker_prefill_every', '4', '--talker_reset_at_wrap', '--seconds', '0.8', '--warmup',
                        '0.2', '--n1', '2', '--out', str(out)], cwd=ROOT_M, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    j = json.loads(out.read_text(encoding='utf-8'))
    assert j['priority']['talker']['priority'] == 'HIGH'
    assert j['compile_configs']['talker']['INFERENCE_NUM_THREADS'] == '2'
    assert j['solo']['talker']['_prefill']['reset_at_wrap'] is True and j['args']['hift_device'] == 'CPU'
