"""Front-end models on OpenVINO CPU, reading upstream's ONNX files directly (no re-export) (LIV-009).

  OVCampPlus        = inference/infer_s2st.py::CampplusSpeaker (speech_decoder/campplus.onnx): wav16 -> 192-d
                      x-vector, None for < 0.1 s.  Same kaldi fbank + mean normalisation on the host.
                      LIV-010: the CAM layers' segment pooling (avg_pool1d(k=100, s=100, ceil_mode=True)) is
                      rewritten on load (fix_seg_avgpool) -- OV rejects kernel > data (< 2 s of fbank after the
                      stride-2 TDNN), onnxruntime / torch average the partial window.  Upstream does send such
                      clips: RollingSourceReference.for_write embeds clips of 0.4 s (6400 samples) .. prompt_sec (2 s),
                      CampplusSpeaker accepts >= 0.1 s.
  OVSourcePrompt    = inference/source_prompt.py::SourcePrompt (speech_tokenizer_v3.onnx) -- it IS a SourcePrompt
                      (subclass): tokens(wav16), feat(wav24), __call__(wav16, max_sec, position, wav24) are
                      upstream's own methods; only the onnxruntime session is replaced by an OV CPU compile.
  OVSpeechTokenizer = alias of OVSourcePrompt (plan name; `.tokens(wav16)`).
  OVSileroVad       = inference/silero_vad.py::SileroFrameVad (score / is_speech / reset), but on the ONNX
                      model shipped inside the silero-vad pip package (upstream uses the package's TorchScript
                      model on torch); host logic follows the package's OnnxWrapper (64-sample context + state).
All default to CPU (plan: voice-print / front-end on CPU, like EXT).
"""
import os
import time

import numpy as np
import torch

SR = 16000


def _cpu_config(threads=None):
    cfg = {'PERFORMANCE_HINT': 'LATENCY', 'INFERENCE_PRECISION_HINT': 'f32'}
    if threads:
        cfg['INFERENCE_NUM_THREADS'] = int(threads)
    return cfg


class _Input:
    def __init__(self, name):
        self.name = name


def fix_seg_avgpool(model):
    """Rewrite every 1-D AvgPool with kernel == stride, zero pads and ceil rounding (ONNX AveragePool ceil_mode=1,
    as exported from torch avg_pool1d(x, k, k, ceil_mode=True)) into AvgPool(pads_end=k-1, floor, exclude_pad).

    Same output length (ceil(T/k)) and the same windows; the last (partial) window is averaged over its valid
    elements only, which is the torch / onnxruntime ceil-mode semantics (the overhang is not padding).  Unlike the
    original node it is also valid for T < k (one window = mean over all T), where OV's shape inference fails
    ("Kernel after dilation has size (dim: 100) larger than the data shape after padding (dim: 99)").
    Returns the number of rewritten nodes."""
    import openvino.opset14 as ops
    n = 0
    for node in list(model.get_ops()):
        if node.get_type_name() != 'AvgPool':
            continue
        at = node.get_attributes()
        k, st = list(at['kernel']), list(at['strides'])
        if (len(k) != 1 or k != st or any(at['pads_begin']) or any(at['pads_end'])
                or not str(at.get('rounding_type', '')).lower().startswith('ceil') or k[0] <= 1):
            continue
        new = ops.avg_pool(node.input_value(0), st, [0], [k[0] - 1], k, True, 'floor', 'explicit',
                           name=node.get_friendly_name() + '/seg_fix')
        node.output(0).replace(new.output(0))
        n += 1
    if n:
        model.validate_nodes_and_infer_types()
    return n


class OVSession:
    """Minimal onnxruntime.InferenceSession look-alike over an OV compiled model (run / get_inputs)."""

    def __init__(self, path, device='CPU', config=None, core=None, threads=None, transform=None):
        import openvino as ov
        core = core or ov.Core()
        t0 = time.perf_counter()
        self.model = core.read_model(path)
        self.transformed = transform(self.model) if transform else None
        self.compiled = core.compile_model(self.model, device,
                                           config if config is not None else
                                           (_cpu_config(threads) if device == 'CPU' else {}))
        self.compile_sec = round(time.perf_counter() - t0, 2)
        self.req = self.compiled.create_infer_request()
        self.in_names = [p.get_any_name() for p in self.compiled.inputs]
        self.out_ports = list(self.compiled.outputs)
        self.sec, self.calls = 0.0, 0

    def get_inputs(self):
        return [_Input(n) for n in self.in_names]

    def run(self, output_names, feeds):
        t0 = time.perf_counter()
        self.req.infer({k: np.asarray(v) for k, v in feeds.items()})
        self.sec += time.perf_counter() - t0
        self.calls += 1
        outs = [np.array(self.req.get_tensor(p).data) for p in self.out_ports]
        if output_names:
            names = [p.get_any_name() for p in self.out_ports]
            outs = [outs[names.index(n)] for n in output_names]
        return outs


class OVCampPlus:
    def __init__(self, onnx_path, device='CPU', config=None, core=None, threads=4, seg_pool_fix=True):
        self.sess = OVSession(onnx_path, device, config, core, threads,
                              transform=fix_seg_avgpool if seg_pool_fix else None)
        self.seg_pool_fixed = self.sess.transformed or 0
        self.input_name = self.sess.get_inputs()[0].name

    def __call__(self, wav16):
        """= CampplusSpeaker.__call__ (upstream code, session swapped)."""
        import torchaudio.compliance.kaldi as kaldi
        if wav16.size < SR // 10:
            return None
        feat = kaldi.fbank(torch.from_numpy(wav16).unsqueeze(0), num_mel_bins=80, dither=0, sample_frequency=SR)
        feat = feat - feat.mean(dim=0, keepdim=True)
        emb = self.sess.run(None, {self.input_name: feat.unsqueeze(0).numpy()})[0]
        return np.asarray(emb, dtype=np.float32).reshape(-1)


def _mel_filters(sr, n_fft, n_mels):
    """librosa.filters.mel(sr, n_fft, n_mels) (slaney scale + norm) -- librosa if installed (upstream), else the
    torchaudio equivalent."""
    try:
        import librosa
        return torch.from_numpy(librosa.filters.mel(sr=sr, n_fft=n_fft, n_mels=n_mels))
    except ImportError:
        import torchaudio
        fb = torchaudio.functional.melscale_fbanks(n_fft // 2 + 1, 0.0, sr / 2.0, n_mels, sr, norm='slaney',
                                                   mel_scale='slaney')
        return fb.T.contiguous().float()


def _source_prompt_cls():
    from inference.source_prompt import MEL_BANDS, MEL_FFT, SR16, SR24, SourcePrompt

    class OVSourcePrompt(SourcePrompt):
        def __init__(self, tokenizer_onnx, threads=4, device='CPU', config=None, core=None):   # noqa: D401
            self.sess = OVSession(tokenizer_onnx, device, config, core, threads)
            self.inputs = [i.name for i in self.sess.get_inputs()]
            self.whisper_filters = _mel_filters(SR16, 400, 128).float()
            self.prompt_filters = _mel_filters(SR24, MEL_FFT, MEL_BANDS)
            self.prompt_window = torch.hann_window(MEL_FFT, dtype=torch.float32)

    return OVSourcePrompt


def OVSourcePrompt(tokenizer_onnx, threads=4, device='CPU', config=None, core=None):   # noqa: N802
    return _source_prompt_cls()(tokenizer_onnx, threads, device, config, core)


OVSpeechTokenizer = OVSourcePrompt


def silero_onnx_path():
    """The ONNX model shipped in the silero-vad pip package (same package upstream loads the JIT model from)."""
    import importlib.util
    spec = importlib.util.find_spec('silero_vad')
    if spec is None or not spec.submodule_search_locations:
        return None
    base = list(spec.submodule_search_locations)[0]
    for name in ('silero_vad.onnx', 'silero_vad_16k_op15.onnx'):
        p = os.path.join(base, 'data', name)
        if os.path.isfile(p):
            return p
    return None


class OVSileroVad:
    """SileroFrameVad on OV CPU (512-sample frames at 16 kHz).  State handling = silero_vad OnnxWrapper:
    input = [64-sample context | frame], recurrent `state` [2,1,128] fed back, context = last 64 input samples."""
    FRAME, CONTEXT = 512, 64

    def __init__(self, threshold=0.5, onnx_path=None, device='CPU', core=None):
        path = onnx_path or silero_onnx_path()
        if path is None:
            raise FileNotFoundError('silero_vad.onnx not found (pip silero-vad) and no onnx_path given')
        self.sess = OVSession(path, device, None, core, threads=1)
        names = self.sess.in_names
        self.n_in = next(n for n in names if n not in ('state', 'sr'))
        self.threshold = threshold
        self.reset()

    def reset(self):
        self.state = np.zeros((2, 1, 128), np.float32)
        self.context = np.zeros((1, self.CONTEXT), np.float32)

    def score(self, frame):
        x = np.ascontiguousarray(frame, dtype=np.float32).reshape(1, -1)
        if x.shape[1] != self.FRAME:
            raise ValueError(f'silero frame must be {self.FRAME} samples at 16 kHz')
        x = np.concatenate([self.context, x], axis=1)
        out, state = self.sess.run(None, {self.n_in: x, 'state': self.state, 'sr': np.array(SR, dtype=np.int64)})
        self.state = np.asarray(state, np.float32)
        self.context = x[:, -self.CONTEXT:]
        return float(np.asarray(out).reshape(-1)[0])

    def is_speech(self, frame):
        return self.score(frame) >= self.threshold
