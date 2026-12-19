"""Export the CosyVoice3 Flow (DiT flow matching) to OpenVINO (LIV-009).

CLI (A machine, .venv_export):
    python -m export.export_flow --model_dir models/LIVoice-Simul-4B --out ir/flow_fp16 [--weights fp16|int8_asym|int8_sym]

Writes (see export/flow_step.py for what is in which graph and why it is exact)
    flow_pre.xml/.bin   tokens [1,M] int64, valid [1,M], embedding [1,192] -> mu [1,80,ratio*(M-la)], spks [1,80]
                        (M dynamic; default runtime device CPU)
    flow_dit.xml/.bin   one estimator call on the CFG batch: x/mu/cond [2,80,T], t [2], spks [2,80],
                        cos/sin [1,T,rot], bias [1,1,T,T] -> dphi [2,80,T]   (T dynamic; the runtime compiles static
                        buckets by reshape, or the dynamic graph with --buckets dyn)
    rand_noise.npy      the CFM's fixed noise table (CausalConditionalCFM.rand_noise, seed 0, [1,80,15000])
    flow_meta.json      dims / ODE constants read from the upstream modules
Only the speech decoder is loaded (flow.pt + hift.pt, ~1.5 GB fp32), torch modules are freed before the NNCF /
save step; peak RSS is reported.
"""
import argparse
import gc
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from export.export_thinker import _compress  # noqa: E402
from export.flow_step import DiTStepOV, FlowPreOV  # noqa: E402

DEFAULT_BUCKETS = (200, 400, 600, 800, 1000, 1200)


def _named(m, in_names, out_names):
    for p, n in zip(m.inputs, in_names):
        p.get_tensor().set_names({n})
    for p, n in zip(m.outputs, out_names):
        p.get_tensor().set_names({n})
    return m


def flow_meta(flow):
    dec = flow.decoder
    dit = dec.estimator
    step = DiTStepOV(dit)
    rot = dit.rotary_embed
    return dict(component='flow', token_mel_ratio=int(flow.token_mel_ratio),
                pre_lookahead_len=int(flow.pre_lookahead_len), output_size=int(flow.output_size),
                vocab_size=int(flow.input_embedding.num_embeddings),
                spk_embed_dim=int(flow.spk_embed_affine_layer.in_features),
                spk_dim=int(flow.spk_embed_affine_layer.out_features),
                mel_dim=step.mel_dim, dim=int(dit.dim), depth=int(dit.depth), heads=step.heads,
                dim_head=step.dim_head, rot_dim=step.rot_dim,
                inv_freq=[float(v) for v in rot.inv_freq.float()],
                interpolation_factor=float(getattr(rot, 'interpolation_factor', 1.0)),
                static_chunk_size=int(dit.static_chunk_size),
                num_decoding_left_chunks=int(getattr(dit, 'num_decoding_left_chunks', -1)),
                inference_cfg_rate=float(dec.inference_cfg_rate), t_scheduler=str(dec.t_scheduler),
                sigma_min=float(getattr(dec, 'sigma_min', 1e-6)),
                noise_frames=int(dec.rand_noise.shape[-1]),
                pre_inputs=FlowPreOV.input_names(), pre_outputs=FlowPreOV.output_names(),
                dit_inputs=DiTStepOV.input_names(), dit_outputs=DiTStepOV.output_names())


def export_flow(flow, out_dir, weights='fp16', buckets=DEFAULT_BUCKETS, log=print):
    """flow: upstream CausalMaskedDiffWithDiT (eval, CPU).  The caller may drop its reference afterwards;
    this function frees nothing it does not own."""
    import openvino as ov
    os.makedirs(out_dir, exist_ok=True)
    flow = flow.float().eval()
    w = None if weights in (None, 'fp16') else weights
    meta = flow_meta(flow)
    meta.update(weights=dict(mode=weights or 'fp16', in_memory=True), buckets=[int(b) for b in buckets])
    np.save(os.path.join(out_dir, 'rand_noise.npy'), flow.decoder.rand_noise.float().numpy())
    sizes = {}
    t0 = time.perf_counter()
    pre = FlowPreOV(flow).eval()
    ex = pre.example_inputs(24)
    with torch.no_grad():
        m = _named(ov.convert_model(pre, example_input=ex), pre.input_names(), pre.output_names())
    m.reshape({'tokens': ov.PartialShape([1, -1]), 'valid': ov.PartialShape([1, -1]),
               'embedding': ov.PartialShape([1, meta['spk_embed_dim']])})
    ov.save_model(m, os.path.join(out_dir, 'flow_pre.xml'), compress_to_fp16=True)   # tiny graph: fp16 weights
    sizes['flow_pre'] = round(os.path.getsize(os.path.join(out_dir, 'flow_pre.bin')) / 2**20, 1)
    log(f'flow_pre: {time.perf_counter() - t0:.1f}s, {sizes["flow_pre"]} MiB')
    del m, pre
    t0 = time.perf_counter()
    step = DiTStepOV(flow.decoder.estimator).eval()
    T = 2 * meta['static_chunk_size'] if meta['static_chunk_size'] > 0 else 100
    ex = step.example_inputs(T)
    with torch.no_grad():
        m = _named(ov.convert_model(step, example_input=ex), step.input_names(), step.output_names())
    n, r = meta['mel_dim'], meta['rot_dim']
    m.reshape({'x': ov.PartialShape([2, n, -1]), 'mu': ov.PartialShape([2, n, -1]), 't': ov.PartialShape([2]),
               'spks': ov.PartialShape([2, meta['spk_dim']]), 'cond': ov.PartialShape([2, n, -1]),
               'cos': ov.PartialShape([1, -1, r]), 'sin': ov.PartialShape([1, -1, r]),
               'bias': ov.PartialShape([1, 1, -1, -1])})
    del step, ex
    gc.collect()
    if w:
        m = _compress(m, w)
    ov.save_model(m, os.path.join(out_dir, 'flow_dit.xml'), compress_to_fp16=not w)
    sizes['flow_dit'] = round(os.path.getsize(os.path.join(out_dir, 'flow_dit.bin')) / 2**20, 1)
    log(f'flow_dit: {time.perf_counter() - t0:.1f}s, {sizes["flow_dit"]} MiB')
    del m
    gc.collect()
    meta['ir_mib'] = sizes
    with open(os.path.join(out_dir, 'flow_meta.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=1)
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model_dir', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--decoder_dir', default=None, help='default <model_dir>/speech_decoder')
    ap.add_argument('--weights', default='fp16', choices=['fp16', 'int8_asym', 'int8_sym'])
    ap.add_argument('--buckets', type=int, nargs='+', default=list(DEFAULT_BUCKETS),
                    help='default static mel-length buckets recorded in flow_meta.json (runtime may override)')
    a = ap.parse_args()
    from export.upstream_load import load_flow_hift, peak_rss_mb
    t0 = time.perf_counter()
    flow, _, dec_dir, yaml = load_flow_hift(a.model_dir, keep=('flow',), decoder_dir=a.decoder_dir)
    print(f'loaded flow from {dec_dir} ({yaml}) in {time.perf_counter() - t0:.1f}s, peak {peak_rss_mb()} MiB')
    meta = export_flow(flow, a.out, a.weights, a.buckets)
    del flow
    gc.collect()
    meta.update(export_sec=round(time.perf_counter() - t0, 1), peak_rss_mb=peak_rss_mb(), decoder_yaml=yaml)
    with open(os.path.join(a.out, 'flow_meta.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=1)
    print(json.dumps({k: v for k, v in meta.items() if k not in ('inv_freq', 'pre_inputs', 'pre_outputs',
                                                                    'dit_inputs', 'dit_outputs')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
