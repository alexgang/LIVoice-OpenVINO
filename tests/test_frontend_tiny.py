"""LIV-009 front end: OV CPU reading ONNX directly.  The real campplus.onnx / speech_tokenizer_v3.onnx / silero onnx
are not on this machine, so tiny synthetic ONNX models with the same input/output signatures are exported with
torch.onnx (needs the `onnx` package; skipped otherwise) and the OV adapters are compared with the same torch
modules driven by upstream's host code (CampplusSpeaker fbank, SourcePrompt methods, OnnxWrapper-style VAD state).
The real-model comparison vs onnxruntime runs on A (bench.component_parity frontend)."""
import numpy as np
import pytest
import torch

pytest.importorskip('onnx')

from bench import vocoder_parity as vp  # noqa: E402
from runtime.ov_frontend import OVCampPlus, OVSileroVad, OVSourcePrompt  # noqa: E402


class TinyCampPlus(torch.nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.l = torch.nn.Linear(80, 192)

    def forward(self, feat):                         # [1, T, 80] -> [1, 192]
        return self.l(torch.tanh(feat * 0.1)).mean(dim=1)


class TinyTokenizer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(1)
        self.c = torch.nn.Conv1d(128, 64, 4, stride=4)

    def forward(self, feats, feats_length):          # [1,128,T], [1] int32 -> [1, T//4] int64
        y = self.c(feats).argmax(dim=1)
        return y + (feats_length.to(torch.int64) * 0)[:, None]


class TinyVad(torch.nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(2)
        self.l = torch.nn.Linear(576, 128)
        self.o = torch.nn.Linear(128, 1)

    def forward(self, x, state, sr):                 # [1,576], [2,1,128], int64 -> [1,1], [2,1,128]
        h = torch.tanh(self.l(x * 5.0) + 0.5 * state[0] + 0.1 * state[1]) * (sr > 0).to(torch.float32)
        return torch.sigmoid(self.o(h)), torch.stack([h, state[0]], 0)


def _export(m, args, path, in_names, out_names, dyn):
    torch.onnx.export(m, args, str(path), input_names=in_names, output_names=out_names, dynamic_axes=dyn,
                      opset_version=17, dynamo=False)


@pytest.fixture(scope='module')
def onnx_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp('fe')
    _export(TinyCampPlus().eval(), (torch.randn(1, 50, 80),), d / 'campplus.onnx', ['feat'], ['emb'],
            {'feat': {1: 'T'}})
    _export(TinyTokenizer().eval(), (torch.randn(1, 128, 40), torch.tensor([40], dtype=torch.int32)),
            d / 'speech_tokenizer_v3.onnx', ['feats', 'feats_length'], ['tokens'], {'feats': {2: 'T'}})
    _export(TinyVad().eval(), (torch.randn(1, 576), torch.zeros(2, 1, 128), torch.tensor(16000)), d / 'vad.onnx',
            ['input', 'state', 'sr'], ['output', 'stateN'], None)
    return d


def _wav(sec, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(sec * 16000)) / 16000
    return (0.3 * np.sin(2 * np.pi * 220 * t) + 0.05 * rng.standard_normal(t.size)).astype(np.float32)


def test_campplus(onnx_dir):
    import torchaudio.compliance.kaldi as kaldi
    cam = OVCampPlus(str(onnx_dir / 'campplus.onnx'))
    ref = TinyCampPlus().eval()
    assert cam(np.zeros(1000, np.float32)) is None                      # < 0.1 s -> None (upstream)
    for sec in (0.5, 2.0, 5.0):
        w = _wav(sec)
        feat = kaldi.fbank(torch.from_numpy(w).unsqueeze(0), num_mel_bins=80, dither=0, sample_frequency=16000)
        want = ref((feat - feat.mean(dim=0, keepdim=True)).unsqueeze(0)).detach().numpy().reshape(-1)
        np.testing.assert_allclose(cam(w), want, atol=1e-4, rtol=1e-4)


def test_source_prompt(onnx_dir):
    sp = OVSourcePrompt(str(onnx_dir / 'speech_tokenizer_v3.onnx'))
    from inference.source_prompt import SourcePrompt
    assert isinstance(sp, SourcePrompt)                                 # upstream methods, OV session
    ref = TinyTokenizer().eval()
    w = _wav(3.0, 1)
    feat = sp._whisper_log_mel(w)
    want = ref(feat, torch.tensor([feat.shape[2]], dtype=torch.int32)).numpy().reshape(-1)
    got = sp.tokens(w)
    assert got.dtype == np.int64 and (got == want).all()
    tok, mel = sp(w, max_sec=2.0, position='tail')
    assert mel.shape == (1, 2 * tok.size, 80) and tok.size == 50


def test_silero_ov_state_logic(onnx_dir):
    vad = OVSileroVad(onnx_path=str(onnx_dir / 'vad.onnx'))
    ref = TinyVad().eval()
    w = _wav(1.0, 2)
    state, ctx = torch.zeros(2, 1, 128), torch.zeros(1, 64)
    for s in range(0, w.size - 511, 512):
        x = torch.cat([ctx, torch.from_numpy(w[s:s + 512])[None]], 1)
        out, state = ref(x, state, torch.tensor(16000))
        ctx = x[:, -64:]
        assert abs(vad.score(w[s:s + 512]) - float(out)) < 1e-5
    vad.reset()
    assert vad.state.sum() == 0 and vad.context.sum() == 0


def test_bench_frontend(onnx_dir):
    ref_cam = TinyCampPlus().eval()

    class RefPrompter:                                   # torch stand-in for the onnxruntime SourcePrompt
        def __init__(self):
            self.sp = OVSourcePrompt(str(onnx_dir / 'speech_tokenizer_v3.onnx'))
            self.m = TinyTokenizer().eval()

        def tokens(self, w):
            f = self.sp._whisper_log_mel(w)
            return self.m(f, torch.tensor([f.shape[2]], dtype=torch.int32)).numpy().reshape(-1)

        def feat(self, w24):
            return self.sp.feat(w24)

    import torchaudio.compliance.kaldi as kaldi

    def cam_ref(w):
        f = kaldi.fbank(torch.from_numpy(w).unsqueeze(0), num_mel_bins=80, dither=0, sample_frequency=16000)
        return ref_cam((f - f.mean(dim=0, keepdim=True)).unsqueeze(0)).detach().numpy().reshape(-1)

    res = vp.run_frontend(dict(campplus=str(onnx_dir / 'campplus.onnx'),
                               tokenizer=str(onnx_dir / 'speech_tokenizer_v3.onnx'), vad=str(onnx_dir / 'vad.onnx'),
                               reps=2), [_wav(10.5)], dict(campplus=cam_ref, prompter=RefPrompter()))
    acc = res['accuracy']
    assert acc['campplus']['cos_min'] > 0.9999 and acc['tokenizer']['agree_min'] == 1.0
    assert acc['tokenizer']['prompt_feat_max_abs'] == 0.0
    assert 'campplus_10s_ms' in res['speed'] and 'tokenizer_2s_ms_ref' in res['speed'] and 'vad_frame_ms' in res['speed']


# ------------------------------------------------------------------ LIV-010: CAM++ segment pooling on short clips
class TinyCamSeg(torch.nn.Module):
    """CAM++-shaped: stride-2 TDNN then a CAM layer's segment pooling (avg_pool1d(100, 100, ceil_mode=True),
    expanded back and cropped), so < 2 s of fbank gives < 100 pooled frames -- the A-machine failure."""

    def __init__(self, seg_len=100):
        super().__init__()
        torch.manual_seed(3)
        self.seg_len = seg_len
        self.tdnn = torch.nn.Conv1d(80, 16, 3, stride=2, padding=1)
        self.out = torch.nn.Linear(16, 192)

    def forward(self, feat):                                   # [1, T, 80] -> [1, 192]
        x = torch.relu(self.tdnn(feat.transpose(1, 2) * 0.1))
        seg = torch.nn.functional.avg_pool1d(x, self.seg_len, self.seg_len, ceil_mode=True)
        shape = seg.shape
        seg = seg.unsqueeze(-1).expand(*shape, self.seg_len).reshape(*shape[:-1], -1)[..., :x.shape[-1]]
        y = x * torch.sigmoid(seg - x.mean(-1, keepdim=True))
        return self.out(y.mean(-1))


@pytest.fixture(scope='module')
def camseg_onnx(tmp_path_factory):
    d = tmp_path_factory.mktemp('camseg')
    _export(TinyCamSeg().eval(), (torch.randn(1, 500, 80),), d / 'campplus.onnx', ['feat'], ['emb'],
            {'feat': {1: 'T'}})
    return d / 'campplus.onnx'


def _cam_want(m, w):
    import torchaudio.compliance.kaldi as kaldi
    f = kaldi.fbank(torch.from_numpy(w).unsqueeze(0), num_mel_bins=80, dither=0, sample_frequency=16000)
    with torch.no_grad():
        return m((f - f.mean(dim=0, keepdim=True)).unsqueeze(0)).numpy().reshape(-1)


def test_campplus_short_clip_seg_pool(camseg_onnx):
    """Raw OV fails on 2 s like A (kernel 100 > 99 frames); the rewritten graph matches the torch (= onnxruntime)
    ceil-mode semantics on upstream's real clip range 0.4 s .. 2 s and on longer clips (partial last segment)."""
    ref = TinyCamSeg().eval()
    raw = OVCampPlus(str(camseg_onnx), seg_pool_fix=False)
    assert raw.seg_pool_fixed == 0
    with pytest.raises(RuntimeError, match='[Kk]ernel'):
        raw(_wav(2.0))
    np.testing.assert_allclose(raw(_wav(10.0)), _cam_want(ref, _wav(10.0)), atol=1e-4, rtol=1e-4)
    cam = OVCampPlus(str(camseg_onnx))
    assert cam.seg_pool_fixed == 1
    for sec in (0.12, 0.4, 1.0, 2.0, 2.5, 4.3, 10.0):
        w = _wav(sec, 7)
        a, b = cam(w), _cam_want(ref, w)
        np.testing.assert_allclose(a, b, atol=1e-4, rtol=1e-4, err_msg=f'{sec}s')
        assert float(a @ b / np.linalg.norm(a) / np.linalg.norm(b)) > 0.99999


def test_bench_frontend_short_clips(camseg_onnx):
    res = vp.run_frontend(dict(campplus=str(camseg_onnx), reps=2), [_wav(10.5)],
                          dict(campplus=lambda w: _cam_want(TinyCamSeg().eval(), w)))
    assert res['clips'] == ['w0_0.4s', 'w0_2s', 'w0_5s', 'w0_10s'] and res['campplus_seg_pool_fixed'] == 1
    assert res['accuracy']['campplus']['cos_min'] > 0.99999 and set(res['accuracy']['campplus']['per_clip']) == \
        set(res['clips'])
    assert {'campplus_0.4s_ms', 'campplus_2s_ms', 'campplus_10s_ms', 'campplus_2s_ms_ref'} <= set(res['speed'])
