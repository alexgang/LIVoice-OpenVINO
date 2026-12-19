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
