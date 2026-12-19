"""Load the merged LIVoice-Simul checkpoint with upstream code on CPU and drop what a component export
does not need (LIV-007).  Peak RAM is still one full load (fp32 ~17 GB, bf16 ~9 GB)."""
import gc
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
UPSTREAM = os.path.join(ROOT, 'third_party', 'LIVoice-Simul')


def upstream_path():
    for p in (ROOT, UPSTREAM):
        if p not in sys.path:
            sys.path.insert(0, p)


def load_si(model_dir, dtype='float32', keep=('audio', 'talker')):
    """Returns the upstream SI model (eval, CPU).  keep: subset of {'thinker','audio','talker'}; the Thinker's
    decoder layers are replaced by an empty ModuleList when 'thinker' is not kept (embed table stays)."""
    import torch
    upstream_path()
    from inference.infer_common import load_model
    model, _, _ = load_model(model_dir, dtype=dtype)
    if 'thinker' not in keep:
        model.thinker.layers = torch.nn.ModuleList()
    if 'talker' not in keep:
        model.talker.decoder.layers = torch.nn.ModuleList()
    gc.collect()
    return model.eval()


def cosy_path():
    """sys.path for the vendored CosyVoice/Matcha code (as SI.attach_speech_decoder does).  cosyvoice.flow.flow
    imports cosyvoice.utils.onnx -> onnxruntime at module level although Flow/HiFT inference never uses it; when
    onnxruntime is absent (local tests) a stub module is installed so the import works."""
    upstream_path()
    vend = os.path.join(UPSTREAM, 'model', 'third_party')
    if vend not in sys.path:
        sys.path.insert(0, vend)
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        if 'cosyvoice.utils.onnx' not in sys.modules:      # import it once against a temporary stub, then drop
            import types                                   # the stub (torch._dynamo probes find_spec later)
            sys.modules['onnxruntime'] = types.ModuleType('onnxruntime')
            try:
                import cosyvoice.utils.onnx  # noqa: F401
            finally:
                sys.modules.pop('onnxruntime', None)


def peak_rss_mb():
    """Process peak working set (Windows peak_wset; elsewhere ru_maxrss), MiB."""
    try:
        import psutil
        mi = psutil.Process().memory_info()
        v = getattr(mi, 'peak_wset', None)
        if v is None:
            import resource
            v = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        return round(v / 2**20, 1)
    except Exception:                                    # noqa: BLE001
        return None


def load_flow_hift(model_dir, keep=('flow', 'hift'), decoder_dir=None):
    """Load ONLY the CosyVoice3 flow/HiFT of the merged checkpoint (never the 4B Thinker / Talker): the upstream
    loader (model_si.load_cosy_flow_hift) on <model_dir>/speech_decoder (resolve_speech_decoder).  Note: that
    upstream loader itself checks the pinned decoder files (scripts/checkpoint_sha256.txt) -- upstream behaviour,
    nothing is reported.  Returns (flow or None, hift or None, decoder_dir, yaml)."""
    cosy_path()
    from model.model_si import load_cosy_flow_hift
    from model.speech_decoder import resolve_speech_decoder
    dec_dir, yaml = resolve_speech_decoder(model_dir, decoder_dir, None)
    flow, hift = load_cosy_flow_hift(dec_dir, config_yaml=yaml, device='cpu')
    if 'flow' not in keep:
        flow = None
    if 'hift' not in keep:
        hift = None
    gc.collect()
    return flow, hift, dec_dir, yaml
