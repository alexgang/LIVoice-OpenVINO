"""Export the CosyVoice3 causal HiFT conv body to OpenVINO (LIV-009).

CLI (A machine, .venv_export):
    python -m export.export_hift --model_dir models/LIVoice-Simul-4B --out ir/hift_fp16 [--weights fp16|int8_asym]

Writes
    hift.xml/.bin    x [1,80,T], s_stft [1,n_fft+2,T*up+1] -> y [1,n_fft+2,T*up+1]  (T dynamic: --buckets dyn and
                     lazy buckets above the largest one)
    hift_T<b>.xml    one STATIC IR per bucket b, converted from an example input of exactly that shape (LIV-010:
                     the runtime compiles these as they are, no reshape; --no_static skips them)
    hift_meta.json   n_mel, n_fft, hop_len, up, conv_pre_look_right, audio_limit, sampling_rate, buckets, static_irs
F0 predictor, the sine/noise source and STFT/iSTFT stay on the host (runtime/ov_hift.py, export/hift_step.py).
LIV-013 --snake (HiFT f16 on the A GPU gives NaN at the resblock Snake Sin, fused with its neighbours in f16):
    orig  the upstream Snake x + 1/(a+eps) * sin(a x)^2 as traced (default, = LIV-010/011 IRs)
    f32   same graph; every Snake chain (Multiply -> Sin -> Power -> Multiply -> Add) is tagged with the
          fp16-compression-disabled rt_info (serialised as DisablePrecisionConversion) -> with
          INFERENCE_PRECISION_HINT f16 the GPU plugin runs that eltwise chain in f32 (Reorders around it), the
          convolutions stay f16.  Needs --weights fp16 (the tag is written by the fp16 compression on save).
    cos   rewrite x + (1 - cos(2 a x)) / (2 (a+eps)) (same function, sin^2 y = (1 - cos 2y) / 2): no Sin -> Power
          pattern for the f16 fusion to break on.
    The variant is recorded in hift_meta.json (snake, snake_tagged = tagged chains).
Only the speech decoder is loaded (never the 4B model); the flow is dropped right after loading.
"""
import argparse
import gc
import json
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from export.export_thinker import _compress  # noqa: E402
from export.hift_step import HiFTBodyOV  # noqa: E402

DEFAULT_BUCKETS = (256, 384, 512, 640, 768, 896)


SNAKE_MODES = ('orig', 'f32', 'cos')
_EPS_KEY = 'precise_0'          # DisableFP16Compression rt_info key (serialised as DisablePrecisionConversion)


def _snake_cos_forward(self, x):
    """Snake as x + (1 - cos(2 a x)) / (2 (a + eps)) (== x + sin(a x)^2 / (a + eps))."""
    alpha = self.alpha.unsqueeze(0).unsqueeze(-1)
    if self.alpha_logscale:
        alpha = torch.exp(alpha)
    return x + (1.0 - torch.cos(2.0 * alpha * x)) / (2.0 * (alpha + self.no_div_by_zero))


class snake_patch:
    """Context manager: Snake modules of `module` use _snake_cos_forward while tracing (instance attribute, removed
    on exit -> the caller's modules are unchanged afterwards)."""

    def __init__(self, module, mode):
        self.mods = [m for m in module.modules() if type(m).__name__ == 'Snake'] if mode == 'cos' else []

    def __enter__(self):
        import types
        for m in self.mods:
            m.forward = types.MethodType(_snake_cos_forward, m)
        return self

    def __exit__(self, *exc):
        for m in self.mods:
            del m.forward
        return False


def tag_snake_f32(model):
    """Tag every Snake chain of a converted model to stay f32 (see module doc).  Returns the number of chains.
    Chain = the Multiply feeding a Sin, the Sin, then its single-consumer successors up to and including the first
    Add (Power, Multiply, Add)."""
    n = 0
    for op in model.get_ordered_ops():
        if op.get_type_name() != 'Sin':
            continue
        chain = [op]
        src = op.input_value(0).get_node()
        if src.get_type_name() == 'Multiply':
            chain.insert(0, src)
        cur = op
        for _ in range(4):
            cons = list(cur.output(0).get_target_inputs())
            if len(cons) != 1:
                break
            nxt = cons[0].get_node()
            if nxt.get_type_name() not in ('Power', 'Multiply', 'Add', 'Divide'):
                break
            chain.append(nxt)
            cur = nxt
            if nxt.get_type_name() == 'Add':
                break
        for node in chain:
            node.get_rt_info()[_EPS_KEY] = ''
        n += 1
    return n


def export_hift(hift, out_dir, weights='fp16', buckets=DEFAULT_BUCKETS, log=print, static=True,
                upsample='broadcast', snake='orig'):
    """hift: upstream CausalHiFTGenerator (not modified; its f0 predictor / source module keep serving the host)."""
    import openvino as ov
    if snake not in SNAKE_MODES:
        raise ValueError(f'snake must be one of {SNAKE_MODES}')
    os.makedirs(out_dir, exist_ok=True)
    w = None if weights in (None, 'fp16') else weights
    if snake == 'f32' and w:
        raise ValueError('--snake f32 needs --weights fp16 (the f32 tag is written by the fp16 compression)')
    t0 = time.perf_counter()
    # Traced as is: weight_norm parametrizations become constant subgraphs that OV folds (removing them would
    # mutate the shared dynamically-created parametrized classes of the caller's modules, even on a deepcopy).
    body = HiFTBodyOV(hift.float().eval(), upsample=upsample).eval()     # forward never touches f0_predictor / m_source
    meta = dict(component='hift', n_mel=body.n_mel, n_fft=body.n_fft, hop_len=int(hift.istft_params['hop_len']),
                up=body.up, upsample_rates=[int(u) for u in hift.upsample_rates],
                conv_pre_look_right=int(hift.conv_pre_look_right), audio_limit=float(hift.audio_limit),
                sampling_rate=int(hift.sampling_rate), samples_per_frame=body.up * int(hift.istft_params['hop_len']),
                buckets=[int(b) for b in buckets], weights=dict(mode=weights or 'fp16', in_memory=True),
                upsample=upsample, snake=snake,
                inputs=body.input_names(), outputs=body.output_names())
    tagged = []

    def convert(T, static):
        ex = body.example_inputs(T)
        kw = dict(input=[ov.PartialShape(list(s)) for s in body.input_shapes(T)]) if static else {}
        with torch.no_grad(), snake_patch(body, snake):
            m = ov.convert_model(body, example_input=ex, **kw)
        if snake == 'f32':
            tagged.append(tag_snake_f32(m))
        for p, n in zip(m.inputs, body.input_names()):
            p.get_tensor().set_names({n})
        for p, n in zip(m.outputs, body.output_names()):
            p.get_tensor().set_names({n})
        if not static:
            m.reshape({'x': ov.PartialShape([1, body.n_mel, -1]),
                       's_stft': ov.PartialShape([1, body.n_fft + 2, -1])})
        return _compress(m, w) if w else m

    def save(m, name):
        ov.save_model(m, os.path.join(out_dir, name + '.xml'), compress_to_fp16=not w)
        return round(os.path.getsize(os.path.join(out_dir, name + '.bin')) / 2**20, 1)

    meta['ir_mib'] = {'hift': save(convert(40, False), 'hift')}
    gc.collect()
    meta['static_irs'] = {}
    if static:
        for b in meta['buckets']:
            name = f'hift_T{b}'
            meta['ir_mib'][name] = save(convert(b, True), name)
            meta['static_irs'][str(b)] = name + '.xml'
            gc.collect()
    if snake == 'f32':
        meta['snake_tagged'] = tagged
    log(f'hift: {time.perf_counter() - t0:.1f}s, {meta["ir_mib"]} MiB')
    del body
    gc.collect()
    with open(os.path.join(out_dir, 'hift_meta.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=1)
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model_dir', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--decoder_dir', default=None, help='default <model_dir>/speech_decoder')
    ap.add_argument('--weights', default='fp16', choices=['fp16', 'int8_asym', 'int8_sym'])
    ap.add_argument('--buckets', type=int, nargs='+', default=list(DEFAULT_BUCKETS))
    ap.add_argument('--no_static', action='store_true', help='skip the per-bucket static IRs (hift_T<b>.xml)')
    ap.add_argument('--upsample', default='broadcast', choices=['broadcast', 'gather'],
                    help='nearest repeat of CausalConv1dUpsample as Broadcast+Reshape (LIV-010) or Gather (LIV-011)')
    ap.add_argument('--snake', default='orig', choices=list(SNAKE_MODES),
                    help='Snake activation export (LIV-013): orig | f32 (chain tagged f32, convs f16) | cos (rewrite)')
    a = ap.parse_args()
    from export.upstream_load import load_flow_hift, peak_rss_mb
    t0 = time.perf_counter()
    _, hift, dec_dir, yaml = load_flow_hift(a.model_dir, keep=('hift',), decoder_dir=a.decoder_dir)
    print(f'loaded hift from {dec_dir} ({yaml}) in {time.perf_counter() - t0:.1f}s, peak {peak_rss_mb()} MiB')
    meta = export_hift(hift, a.out, a.weights, a.buckets, static=not a.no_static, upsample=a.upsample,
                       snake=a.snake)
    del hift
    gc.collect()
    meta.update(export_sec=round(time.perf_counter() - t0, 1), peak_rss_mb=peak_rss_mb(), decoder_yaml=yaml)
    with open(os.path.join(a.out, 'hift_meta.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=1)
    print(json.dumps({k: v for k, v in meta.items() if k not in ('inputs', 'outputs')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
