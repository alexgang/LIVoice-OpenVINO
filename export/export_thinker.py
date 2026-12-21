"""Export the LIVoice Thinker (Qwen3.5 text tower) to static-length stateless OpenVINO IRs (LIV-003).

CLI (A machine, .venv_export):
    python -m export.export_thinker --model_dir models/LIVoice-Simul-4B --out ir/thinker/fp16 \
        --lens 1 10 --max_len 2048 [--state_f16]
Then quantize: python -m export.quantize thinker ir/thinker/fp16 ir/thinker/int4

Writes thinker_meta.json, thinker_L{L}.xml/.bin, lm_head.xml/.bin. Weights are stored FP16
(compress_to_fp16); recurrent states stay FP32. --state_f16 makes KV/conv inputs+outputs FP16.
"""
import argparse
import json
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
UPSTREAM = os.path.join(ROOT, 'third_party', 'LIVoice-Simul')
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from export.thinker_step import ThinkerStepOV, LmHeadOV  # noqa: E402


def build_meta(text_model, max_len, lens):
    cfg = text_model.config
    step = ThinkerStepOV(text_model, max_len)
    lin0 = text_model.layers[step.lin_idx[0]].linear_attn if step.lin_idx else None
    rot = text_model.rotary_emb
    return dict(
        max_len=int(max_len), lens=[int(x) for x in lens],
        hidden_size=cfg.hidden_size, num_layers=len(text_model.layers),
        full_idx=step.full_idx, lin_idx=step.lin_idx,
        num_attention_heads=cfg.num_attention_heads, num_key_value_heads=cfg.num_key_value_heads,
        head_dim=cfg.head_dim, rotary_dim=int(rot.inv_freq.numel() * 2),
        inv_freq=[float(v) for v in rot.inv_freq.float().tolist()],
        attention_scaling=float(getattr(rot, 'attention_scaling', 1.0)),
        conv_kernel=lin0.conv_kernel_size if lin0 else 4, conv_dim=lin0.conv_dim if lin0 else 0,
        lin_v_heads=lin0.num_v_heads if lin0 else 0, lin_k_dim=lin0.head_k_dim if lin0 else 0,
        lin_v_dim=lin0.head_v_dim if lin0 else 0, vocab_size=int(getattr(cfg, 'vocab_size', 0)),
    )


def _boundary_f32(ov_model):
    """bf16/f16-traced graphs: present every floating input/output as f32 (numpy/NPU friendly)."""
    import openvino as ov
    from openvino.preprocess import PrePostProcessor
    low = (ov.Type.bf16, ov.Type.f16)
    ins = [p.get_any_name() for p in ov_model.inputs if p.get_element_type() in low]
    outs = [p.get_any_name() for p in ov_model.outputs if p.get_element_type() in low]
    if not ins and not outs:
        return ov_model
    ppp = PrePostProcessor(ov_model)
    for n in ins:
        ppp.input(n).tensor().set_element_type(ov.Type.f32)
    for n in outs:
        ppp.output(n).tensor().set_element_type(ov.Type.f32)
    return ppp.build()


def _set_state_f16(ov_model, step):
    """Make KV / conv tensors FP16 at the graph boundary (recurrent states stay FP32)."""
    import openvino as ov
    from openvino.preprocess import PrePostProcessor
    ppp = PrePostProcessor(ov_model)
    names_in = [n for n in step.input_names() if n.startswith(('past_k.', 'past_v.', 'conv.'))]
    names_out = [n for n in step.output_names() if n.startswith(('new_k.', 'new_v.', 'conv_out.'))]
    for n in names_in:
        ppp.input(n).tensor().set_element_type(ov.Type.f16)
    for n in names_out:
        ppp.output(n).tensor().set_element_type(ov.Type.f16)
    return ppp.build()


def export_thinker(text_model, lm_head, out_dir, lens=(1, 10), max_len=2048, state_f16=False, log=print,
                   keep_dtype=False, attn_impl='split', delta_impl='matmul', weights=None, head_weights='int8_asym',
                   stateful=False):
    """weights=None: save FP16 IRs (quantize later with export.quantize).  weights='int4_sym' etc.: compress
    in memory with NNCF right after conversion and save only the compressed IR (LIV-004: no 15 GB FP16
    intermediate on disk).  Same NNCF call as export.quantize (group -1, ratio 1).
    stateful=True (LIV-005): KV written in-graph (kv_mode='inplace') and every state (KV, conv, recurrent) turned
    into ReadValue/Assign, so states stay on the device; inputs are only x/cos/sin/mask/valid/conv_idx/slots."""
    if stateful and state_f16:
        raise ValueError('--state_f16 does not apply to stateful graphs')
    import openvino as ov
    os.makedirs(out_dir, exist_ok=True)
    text_model = (text_model if keep_dtype else text_model.float()).eval()
    step = ThinkerStepOV(text_model, max_len, attn_impl=attn_impl, delta_impl=delta_impl,
                         kv_mode='inplace' if stateful else 'host').eval()
    meta = build_meta(text_model, max_len, lens)
    meta['state_f16'] = bool(state_f16)
    meta['attn_impl'], meta['delta_impl'] = attn_impl, delta_impl
    meta['kv_mode'] = 'stateful' if stateful else 'host'
    meta['kv_slots'] = step.kv_slots()
    meta['input_names'], meta['output_names'] = step.input_names(), step.output_names()
    if stateful:
        meta['state_pairs'] = step.state_pairs()
    in_names, out_names = step.input_names(), step.output_names()
    for L in lens:
        t0 = time.perf_counter()
        ex = step.example_inputs(L, dtype=next(text_model.parameters()).dtype)
        with torch.no_grad():
            m = ov.convert_model(step, example_input=ex)
        for p, n in zip(m.inputs, in_names):
            p.get_tensor().set_names({n})
        for p, n in zip(m.outputs, out_names):
            p.get_tensor().set_names({n})
        m.reshape({n: ov.PartialShape(list(t.shape)) for n, t in zip(in_names, ex)})
        m = _boundary_f32(m)
        if state_f16:
            m = _set_state_f16(m, step)
        if stateful:
            from openvino._offline_transformations import apply_make_stateful_transformation
            apply_make_stateful_transformation(m, step.state_pairs())
        if weights:
            m = _compress(m, weights)
        ov.save_model(m, os.path.join(out_dir, f'thinker_L{L}.xml'), compress_to_fp16=not weights)
        log(f'thinker_L{L}: {len(in_names)} inputs / {len(out_names)} outputs, {time.perf_counter() - t0:.1f}s')
    if lm_head is not None:
        head = LmHeadOV((lm_head if keep_dtype else lm_head.float()).eval())
        with torch.no_grad():
            m = ov.convert_model(head, example_input=(torch.zeros(1, meta['hidden_size'],
                                                                  dtype=next(head.parameters()).dtype),))
        m.inputs[0].get_tensor().set_names({'hidden'})
        m.outputs[0].get_tensor().set_names({'logits'})
        m.reshape({'hidden': ov.PartialShape([1, meta['hidden_size']])})
        m = _boundary_f32(m)
        hw = head_weights if weights else None
        if hw and hw != 'fp16':
            m = _compress(m, hw)
        ov.save_model(m, os.path.join(out_dir, 'lm_head.xml'), compress_to_fp16=not (hw and hw != 'fp16'))
        log('lm_head exported')
    if weights:
        meta['weights'] = dict(mode=weights, group=-1, head=head_weights, in_memory=True)
    with open(os.path.join(out_dir, 'thinker_meta.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=1)
    return meta


def _compress(ov_model, mode, group_size=-1):
    import nncf
    from export.quantize import _mode
    kw = dict(mode=_mode(mode))
    if mode.startswith('int4'):
        kw.update(group_size=int(group_size), ratio=1.0)
    return nncf.compress_weights(ov_model, **kw)


def load_upstream_thinker(model_dir, dtype='float32'):
    """Load the merged checkpoint on CPU fp32 via upstream code; returns (text_model, lm_head)."""
    if UPSTREAM not in sys.path:
        sys.path.insert(0, UPSTREAM)
    from inference.infer_common import load_model
    model, _, _ = load_model(model_dir, dtype=dtype)
    return model.thinker, model.lm_head


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model_dir', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--lens', type=int, nargs='+', default=[1, 10])
    ap.add_argument('--max_len', type=int, default=2048)
    ap.add_argument('--state_f16', action='store_true')
    ap.add_argument('--dtype', default='float32', choices=['float32', 'bfloat16'],
                    help='bfloat16 halves export RAM (~9 GB weights instead of ~17 GB)')
    ap.add_argument('--attn', default='split', choices=['split', 'concat'],
                    help="split (LIV-004 default): no KV concat / GQA repeat; concat = LIV-003 graphs")
    ap.add_argument('--delta', default='matmul', choices=['matmul', 'mul'],
                    help="matmul (LIV-004 default) or mul (LIV-003 graphs) for the gated delta rule")
    ap.add_argument('--weights', default=None, choices=['int4_sym', 'int8_asym', 'int8_sym'],
                    help='compress in memory and save only the compressed IR (no FP16 intermediate)')
    ap.add_argument('--head', default='int8_asym', choices=['int8_asym', 'int8_sym', 'int4_sym', 'fp16'])
    ap.add_argument('--stateful', action='store_true',
                    help='LIV-005: KV/conv/recurrent states as ReadValue/Assign (stay on device)')
    a = ap.parse_args()
    t0 = time.perf_counter()
    th, head = load_upstream_thinker(a.model_dir, a.dtype)
    print(f'loaded in {time.perf_counter() - t0:.1f}s; layers={len(th.layers)}')
    meta = export_thinker(th, head, a.out, a.lens, a.max_len, a.state_f16, keep_dtype=a.dtype != 'float32',
                          attn_impl=a.attn, delta_impl=a.delta, weights=a.weights, head_weights=a.head,
                          stateful=a.stateful)
    print(json.dumps({k: v for k, v in meta.items() if k != 'inv_freq'}, ensure_ascii=False))


if __name__ == '__main__':
    main()
