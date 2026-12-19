"""Export the Voxtral streaming audio encoder (+ adapter + SI.audio_proj) as ONE static, stateful chunk graph (LIV-007).

CLI (A machine, .venv_export):
    python -m export.export_encoder --model_dir models/LIVoice-Simul-4B --out ir/encoder_c1920 \
        [--chunk_ms 1920] [--weights int8_asym|int8_sym|fp16] [--dtype float32|bfloat16] [--no_proj]

Writes encoder.xml/.bin + encoder_meta.json.  Shapes are read from the upstream modules / config (num_mel_bins,
hidden, heads, head_dim, sliding_window, conv kernel/stride, downsample, projector dims).  Weights are compressed
in memory with NNCF (INT8_ASYM weight-only by default, no calibration, no FP16 intermediate on disk).
Conv tails and the KV ring are ReadValue/Assign states (runtime/ov_encoder.py keeps only positions on the host).
"""
import argparse
import json
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from export.encoder_step import EncoderStepOV  # noqa: E402
from export.export_thinker import _boundary_f32, _compress  # noqa: E402

MS_PER_MEL = 10                      # 16 kHz / hop 160


def build_meta(step, chunk_ms):
    cfg = step.cfg
    return dict(
        component='voxtral_encoder', chunk_ms=int(chunk_ms), chunk_mel=step.chunk_mel, enc_frames=step.Tq,
        out_frames=step.Tq // step.down, downsample=step.down, conv_stride=step.stride,
        left_pad=[step.lp1, step.lp2], num_mel_bins=int(cfg.num_mel_bins), hidden_size=int(cfg.hidden_size),
        num_layers=step.n_layers, num_attention_heads=int(cfg.num_attention_heads),
        num_key_value_heads=int(cfg.num_key_value_heads), head_dim=int(cfg.head_dim), window=step.window,
        ring_slots=step.W, kv_slots=step.S, inv_freq=[float(v) for v in step.enc.rotary_emb.inv_freq.float()],
        with_proj=step.proj is not None, out_dim=int(step.out_dim()), kv_mode='stateful',
        input_names=step.input_names(), output_names=step.output_names(), state_pairs=step.state_pairs())


def export_encoder(encoder, adapter, audio_proj, out_dir, chunk_ms=1920, weights='int8_asym', downsample=4,
                   keep_dtype=False, log=print):
    import openvino as ov
    from openvino._offline_transformations import apply_make_stateful_transformation
    if chunk_ms % 80:
        raise ValueError(f'chunk_ms must be a multiple of 80, got {chunk_ms}')
    os.makedirs(out_dir, exist_ok=True)
    if not keep_dtype:
        encoder, adapter = encoder.float(), adapter.float()
        audio_proj = audio_proj.float() if audio_proj is not None else None
    step = EncoderStepOV(encoder.eval(), adapter.eval(), audio_proj.eval() if audio_proj is not None else None,
                         chunk_mel=chunk_ms // MS_PER_MEL, downsample=downsample).eval()
    meta = build_meta(step, chunk_ms)
    t0 = time.perf_counter()
    dt = next(encoder.parameters()).dtype
    ex = tuple(t.to(dt) if t.is_floating_point() else t for t in step.example_inputs())
    with torch.no_grad():
        m = ov.convert_model(step, example_input=ex)
    for p, n in zip(m.inputs, step.input_names()):
        p.get_tensor().set_names({n})
    for p, n in zip(m.outputs, step.output_names()):
        p.get_tensor().set_names({n})
    m.reshape({n: ov.PartialShape(list(t.shape)) for n, t in zip(step.input_names(), ex)})
    m = _boundary_f32(m)
    apply_make_stateful_transformation(m, step.state_pairs())
    w = None if weights in (None, 'fp16') else weights
    if w:
        m = _compress(m, w)
    ov.save_model(m, os.path.join(out_dir, 'encoder.xml'), compress_to_fp16=not w)
    meta['weights'] = dict(mode=weights or 'fp16', in_memory=True)
    meta['export_sec'] = round(time.perf_counter() - t0, 1)
    with open(os.path.join(out_dir, 'encoder_meta.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=1)
    log(f'encoder: chunk {chunk_ms} ms = {step.chunk_mel} mel -> {step.Tq} frames -> {meta["out_frames"]} x '
        f'{meta["out_dim"]}; ring {step.W}+1 slots x {step.n_layers} layers; {meta["export_sec"]}s')
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model_dir', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--chunk_ms', type=int, default=1920)
    ap.add_argument('--weights', default='int8_asym', choices=['int8_asym', 'int8_sym', 'fp16'])
    ap.add_argument('--dtype', default='float32', choices=['float32', 'bfloat16'])
    ap.add_argument('--no_proj', action='store_true', help='stop at the Voxtral adapter (3072-d), no SI.audio_proj')
    a = ap.parse_args()
    from export.upstream_load import load_si
    t0 = time.perf_counter()
    model = load_si(a.model_dir, a.dtype, keep=('audio',))
    be = model.audio_encoder
    if be is None:
        raise SystemExit('audio encoder failed to load (model.audio_encoder is None)')
    print(f'loaded in {time.perf_counter() - t0:.1f}s')
    meta = export_encoder(be.encoder, be.adapter, None if a.no_proj else model.audio_proj, a.out, a.chunk_ms,
                          a.weights, be.downsample_factor, keep_dtype=a.dtype != 'float32')
    try:
        import psutil
        meta['rss_mb'] = round(psutil.Process().memory_info().rss / 2**20, 1)
    except Exception:                                    # noqa: BLE001
        pass
    print(json.dumps({k: v for k, v in meta.items() if k not in ('inv_freq', 'input_names', 'output_names',
                                                                    'state_pairs')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
