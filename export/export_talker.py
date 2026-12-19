"""Export the Talker backbone (static-length stateful steps) + Dual-Path Gating Bridge to OpenVINO (LIV-007).

CLI (A machine, .venv_export):
    python -m export.export_talker --model_dir models/LIVoice-Simul-4B --out ir/talker_int8 \
        [--lens 1 16] [--max_len 2048] [--bridge_len 16] [--weights int8_asym|int8_sym|fp16] [--dtype float32|bfloat16]

Writes
    talker_L{L}.xml/.bin    one stateful graph per static length (KV = ReadValue/Assign, M+1 slots, slot M = trash)
    bridge.xml/.bin         [1,Tb,Dthinker] x2 -> [1,Tb,Dtalker]   (per token; host chunks/pads)
    speech_embedding.npy    talker speech-token embedding table (fp16; sos/task/feedback embeddings on the host)
    speech_head.npy         llm_decoder weight (fp16; host logits for the NPU self-check)
    talker_meta.json        dims read from the upstream modules / config, token ids, names, weights
Ring / pin_sos / visible_start are host arithmetic (runtime/ov_talker.py), so one IR serves every mode.
"""
import argparse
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

from export.export_thinker import _boundary_f32, _compress  # noqa: E402
from export.talker_step import BridgeOV, TalkerStepOV  # noqa: E402


def _convert(module, example, in_names, out_names, stateful_pairs=None, weights=None):
    import openvino as ov
    with torch.no_grad():
        m = ov.convert_model(module, example_input=example)
    for p, n in zip(m.inputs, in_names):
        p.get_tensor().set_names({n})
    for p, n in zip(m.outputs, out_names):
        p.get_tensor().set_names({n})
    m.reshape({n: ov.PartialShape(list(t.shape)) for n, t in zip(in_names, example)})
    m = _boundary_f32(m)
    if stateful_pairs:
        from openvino._offline_transformations import apply_make_stateful_transformation
        apply_make_stateful_transformation(m, stateful_pairs)
    if weights:
        m = _compress(m, weights)
    return m


def export_talker(talker, out_dir, lens=(1, 16), max_len=2048, bridge_len=16, weights='int8_asym',
                  text_only=False, keep_dtype=False, log=print):
    """talker: upstream SITalker (or any object with .decoder/.llm_decoder/.thinker_proj/.text_proj/.fusion and
    sos/eos/task/fill token ids + config.speech_token_size).  bridge parts are optional (bridge_len=0 skips)."""
    import openvino as ov
    os.makedirs(out_dir, exist_ok=True)
    if not keep_dtype:
        talker = talker.float()
    dec = talker.decoder.eval()
    dt = next(dec.parameters()).dtype
    step = TalkerStepOV(dec, max_len).eval()
    cfg = dec.config
    hd = getattr(cfg, 'head_dim', cfg.hidden_size // cfg.num_attention_heads)
    rot = dec.rotary_emb
    w = None if weights in (None, 'fp16') else weights
    tcfg = getattr(talker, 'config', None)
    meta = dict(component='talker', max_len=int(max_len), kv_slots=step.kv_slots(), lens=sorted(int(x) for x in lens),
                hidden_size=int(cfg.hidden_size), num_layers=step.n_layers,
                num_attention_heads=int(cfg.num_attention_heads), num_key_value_heads=int(cfg.num_key_value_heads),
                head_dim=int(hd), inv_freq=[float(v) for v in rot.inv_freq.float()],
                attention_scaling=float(getattr(rot, 'attention_scaling', 1.0)), kv_mode='stateful',
                input_names=step.input_names(), output_names=step.output_names(), state_pairs=step.state_pairs(),
                sos_token=int(talker.sos_token), eos_token=int(talker.eos_token),
                task_token=int(talker.task_token), fill_token=int(talker.fill_token),
                speech_token_size=int(getattr(tcfg, 'speech_token_size', talker.eos_token)),
                vocab_size=int(talker.llm_decoder.out_features), weights=dict(mode=weights or 'fp16', in_memory=True))
    sizes = {}
    for L in meta['lens']:
        t0 = time.perf_counter()
        ex = tuple(t.to(dt) if t.is_floating_point() else t for t in step.example_inputs(L))
        m = _convert(step, ex, step.input_names(), step.output_names(), step.state_pairs(), w)
        ov.save_model(m, os.path.join(out_dir, f'talker_L{L}.xml'), compress_to_fp16=not w)
        sizes[f'talker_L{L}'] = round(os.path.getsize(os.path.join(out_dir, f'talker_L{L}.bin')) / 2**20, 1)
        log(f'talker_L{L}: {time.perf_counter() - t0:.1f}s, {sizes[f"talker_L{L}"]} MiB')
    if bridge_len and getattr(talker, 'thinker_proj', None) is not None:
        br = BridgeOV(talker, text_only).eval()
        Din = int(talker.thinker_proj.up.in_features)
        Dt = int(talker.text_proj.in_features)
        ex = (torch.randn(1, bridge_len, Din, dtype=dt), torch.randn(1, bridge_len, Dt, dtype=dt))
        m = _convert(br, ex, ['bridge_hidden', 'text_hidden'], ['cond'], None, w)
        ov.save_model(m, os.path.join(out_dir, 'bridge.xml'), compress_to_fp16=not w)
        meta['bridge'] = dict(len=int(bridge_len), in_dim=Din, text_dim=Dt, out_dim=int(cfg.hidden_size),
                              text_only=bool(text_only))
        log('bridge exported')
    np.save(os.path.join(out_dir, 'speech_embedding.npy'),
            dec.embed_tokens.weight.detach().float().numpy().astype(np.float16))
    np.save(os.path.join(out_dir, 'speech_head.npy'),
            talker.llm_decoder.weight.detach().float().numpy().astype(np.float16))
    meta['ir_mib'] = sizes
    with open(os.path.join(out_dir, 'talker_meta.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=1)
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model_dir', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--lens', type=int, nargs='+', default=[1, 16])
    ap.add_argument('--max_len', type=int, default=2048, help='upstream TalkerStreamState default (live_session)')
    ap.add_argument('--bridge_len', type=int, default=16)
    ap.add_argument('--weights', default='int8_asym', choices=['int8_asym', 'int8_sym', 'fp16'])
    ap.add_argument('--dtype', default='float32', choices=['float32', 'bfloat16'])
    a = ap.parse_args()
    from export.upstream_load import load_si
    t0 = time.perf_counter()
    model = load_si(a.model_dir, a.dtype, keep=('talker',))
    print(f'loaded in {time.perf_counter() - t0:.1f}s')
    text_only = getattr(model.config, 'cond_mode', 'full') == 'text_only'
    meta = export_talker(model.talker, a.out, a.lens, a.max_len, a.bridge_len, a.weights, text_only,
                         keep_dtype=a.dtype != 'float32')
    try:
        import psutil
        meta['rss_mb'] = round(psutil.Process().memory_info().rss / 2**20, 1)
    except Exception:                                    # noqa: BLE001
        pass
    meta['export_sec'] = round(time.perf_counter() - t0, 1)
    print(json.dumps({k: v for k, v in meta.items() if k not in ('inv_freq', 'input_names', 'output_names',
                                                                    'state_pairs')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
