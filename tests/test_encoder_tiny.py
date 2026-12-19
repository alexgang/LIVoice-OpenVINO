"""LIV-007 tiny-config parity: stateful static-chunk Voxtral encoder IR (OV CPU) vs upstream
VoxtralAudioBackend.encode_audio_chunk + audio_proj.  Covers remainders (<8 mel), end-padded pieces, pieces
longer than one chunk, ring wrap-around of the sliding window, reset, per-cache streams, INT8 export."""
import numpy as np
import pytest
import torch

from model.base_model import MMAudioProjector, VoxtralAudioBackend, VoxtralStreamCache
from model.voxtral_compat import (VoxtralEncoder, VoxtralEncoderConfig, VoxtralMultiModalProjector,
                                  VoxtralProjectorConfig)

from export.export_encoder import export_encoder
from runtime.ov_encoder import OVVoxtralEncoder, compile_encoder

F32 = {'INFERENCE_PRECISION_HINT': 'f32'}
CHUNK_MS = 160                     # 16 mel -> 8 encoder frames -> 2 output frames
# mel lengths per call: full chunks, remainders, short (padded) pieces, > 1 chunk; total >> window
SCHEDULE = [16, 16, 13, 19, 8, 40, 3, 16, 5, 16, 16, 30, 16, 16, 24, 16]


def tiny_backend(seed=0):
    torch.manual_seed(seed)
    cfg = VoxtralEncoderConfig(hidden_size=32, intermediate_size=48, num_hidden_layers=2, num_attention_heads=4,
                               head_dim=8, num_mel_bins=16, sliding_window=24)
    enc = VoxtralEncoder(cfg)
    ada = VoxtralMultiModalProjector(VoxtralProjectorConfig(audio_hidden_size=32, text_hidden_size=40,
                                                            downsample_factor=4))
    with torch.no_grad():
        for n, p in enc.named_parameters():
            if 'norm' in n:
                p.normal_(1.0, 0.3)
    be = VoxtralAudioBackend(enc, ada, 4).eval()
    proj = MMAudioProjector(40, 24).eval()
    return be, proj


def ref_encode(be, proj, mel, cache):
    feats, cache = be.encode_audio_chunk(mel, cache)
    if feats.size(1):
        feats = proj(feats)
    return feats, cache


@pytest.fixture(scope='module')
def tiny():
    return tiny_backend()


def _export(tiny, tmp_path_factory, weights):
    be, proj = tiny
    d = tmp_path_factory.mktemp('enc')
    meta = export_encoder(be.encoder, be.adapter, proj, str(d), chunk_ms=CHUNK_MS, weights=weights,
                          log=lambda *_: None)
    assert meta['ring_slots'] == 23 and meta['enc_frames'] == 8 and meta['out_dim'] == 24
    return str(d), weights


@pytest.fixture(scope='module')
def ir_fp16(tiny, tmp_path_factory):
    return _export(tiny, tmp_path_factory, 'fp16')


@pytest.fixture(scope='module')
def ir_int8(tiny, tmp_path_factory):
    return _export(tiny, tmp_path_factory, 'int8_asym')


@pytest.fixture(params=['fp16', 'int8_asym'])
def ir(request):
    return request.getfixturevalue('ir_fp16' if request.param == 'fp16' else 'ir_int8')


def test_graph_is_stateful(ir):
    import openvino as ov
    m = ov.Core().read_model(f'{ir[0]}/encoder.xml')
    assert {sorted(p.get_names())[0] for p in m.inputs} == {'mel', 'cos', 'sin', 'mask', 'slots', 'idx1', 'idx2'}
    assert [sorted(p.get_names())[0] for p in m.outputs] == ['emb']
    assert len(m.get_sinks()) == 2 + 2 * 2


@pytest.mark.parametrize('bounded', [True, False], ids=['bounded', 'live'])
def test_ov_matches_upstream(tiny, ir, bounded):
    be, proj = tiny
    d, w = ir
    enc = OVVoxtralEncoder(d, device='CPU', config=F32)
    tol = 2e-3 if w == 'fp16' else 5e-2
    torch.manual_seed(1)
    cache = VoxtralStreamCache(bounded_cache=bounded)
    if not bounded:                  # live_session: config-aware DynamicCache keeps the window itself
        from transformers.cache_utils import DynamicCache
        cache.past_key_values = DynamicCache(config=be.encoder.config)
    n_out = 0
    with torch.no_grad():
        for t in SCHEDULE:
            mel = torch.randn(1, 16, t)
            want, cache = ref_encode(be, proj, mel, cache)
            got = enc(mel)
            assert got.shape[:2] == want.shape[:2]     # upstream returns 0 frames unprojected
            n_out += got.shape[1]
            if got.shape[1]:
                cos = torch.nn.functional.cosine_similarity(got[0], want[0], dim=-1).min().item()
                if w == 'fp16':
                    torch.testing.assert_close(got, want, atol=tol, rtol=tol)
                else:
                    assert cos > 0.99, cos
    assert enc.pos * 2 >= sum(SCHEDULE) - 8 and enc.pos > 3 * 23          # wrapped several times
    assert enc.stats['padded'] > 0
    # reset == fresh stream
    enc.reset()
    mel = torch.randn(1, 16, 32)
    want, _ = ref_encode(be, proj, mel, VoxtralStreamCache())
    torch.testing.assert_close(enc(mel), want, atol=tol * 5, rtol=tol * 5)


def test_encode_audio_chunk_contract(tiny, ir_fp16):
    """Drop-in for SI.encode_audio_chunk: independent streams per cache object, cache bookkeeping, reset()."""
    be, proj = tiny
    d, w = ir_fp16
    comp = compile_encoder(d, 'CPU', config=F32)
    enc = OVVoxtralEncoder(compiled=comp)
    torch.manual_seed(2)
    mels = [torch.randn(1, 16, t) for t in (13, 16, 21, 16)]
    ca, cb, cr = None, None, None
    with torch.no_grad():
        for m in mels:
            fa, ca = enc.encode_audio_chunk(m, ca)
            fb, cb = enc.encode_audio_chunk(torch.randn(1, 16, 16), cb)        # interleaved other stream
            fr, cr = ref_encode(be, proj, m, cr)
            torch.testing.assert_close(fa, fr, atol=2e-3, rtol=2e-3)
            assert ca.n_mel_seen == cr.n_mel_seen and ca.n_frames_out == cr.n_frames_out
            assert (ca.mel_remainder is None) == (cr.mel_remainder is None)
        ca.reset()                                                              # upstream reset keeps our attr
        cr = None
        m = torch.randn(1, 16, 24)
        fa, ca = enc.encode_audio_chunk(m, ca)
        fr, cr = ref_encode(be, proj, m, cr)
        torch.testing.assert_close(fa, fr, atol=2e-3, rtol=2e-3)
        e, _ = enc.encode_audio_chunk(torch.zeros(1, 16, 0), ca)
        assert e.shape == (1, 0, 24)


def test_component_parity_encoder(tiny, ir_int8, tmp_path):
    """bench.component_parity encoder: in-process tiny reference (accuracy + speed) and the CLI speed-only path."""
    import json
    import subprocess
    import sys
    from bench import component_parity as cp
    from test_thinker_tiny import ROOT_M
    be, proj = tiny
    d, w = ir_int8
    res = cp.run_encoder(dict(ir_dir=d, device='CPU', seconds=6.0, chunks=6, config=F32, thinker_ms=100.0),
                         ref=(be, proj), rng=np.random.default_rng(0))
    assert res['accuracy']['cos_min'] > 0.99 and res['accuracy']['ring_wrapped'], res['accuracy']
    assert res['speed']['chunk_ms']['n'] == 6 and res['speed']['budget']['chunk_ms'] == CHUNK_MS
    out = tmp_path / 'enc.json'
    r = subprocess.run([sys.executable, '-m', 'bench.component_parity', 'encoder', '--ir_dir', d, '--device', 'CPU',
                        '--skip_acc', '--chunks', '5', '--seconds', '3', '--thinker_ms', '50', '--out', str(out)],
                       cwd=ROOT_M, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    j = json.loads(out.read_text(encoding='utf-8'))
    assert j['speed']['chunk_ms']['n'] == 5 and 'accuracy' not in j
