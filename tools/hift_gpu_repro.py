"""LIV-011: HiFT on GPU -- reproduce the A-machine failures (static buckets -> all-zero / NaN wav, dynamic graph ->
"could not create a primitive descriptor for the concat primitive") and try compile-option workarounds.

    python -m tools.hift_gpu_repro --ir_dir ir\\hift_fp16_v2 --model_dir M --device GPU.0 \
        [--buckets 256 dyn] [--precisions f16 f32] [--config GPU_DISABLE_WINOGRAD_CONVOLUTION=YES ...] \
        [--frames 230] [--dump_feeds results\\liv011_hift_feeds] --out results\\liv011_hift_gpu_repro.json
    python -m tools.hift_gpu_repro --random_full --device GPU.0 --out x.json   # no model: full-size random HiFT

For every (bucket set, precision, extra config) variant: compile OVHiFT, run offline inference on the same mel as
the torch HiFT (same object -> same F0 / source), record compile error / infer error (first lines), non-finite and
all-zero outputs, SNR / LSD against torch, compile seconds.  A variant that fails does not stop the others.
--dump_feeds DIR writes the OV feeds (x, s_stft) of the first call per variant as npz for tools/ov_bisect.py.
--random_full builds a CosyVoice3-size CausalHiFTGenerator with random weights (tests/fixtures/cosyvoice3.yaml
numbers) and exports it to a temp dir (static buckets 256 + dynamic); this only reproduces shape / kernel-selection
problems, not weight-dependent overflow.
No timing gate (do not hold MACHINE_LOCK).
"""
import argparse
import json
import os
import sys
import tempfile
import time
import traceback

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UPSTREAM = os.path.join(ROOT, 'third_party', 'LIVoice-Simul')
for _p in (ROOT, UPSTREAM):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from runtime.devices import parse_kv  # noqa: E402


def random_full_hift(seed=0):
    from export.upstream_load import cosy_path
    cosy_path()
    from cosyvoice.hifigan.f0_predictor import CausalConvRNNF0Predictor
    from cosyvoice.hifigan.generator import CausalHiFTGenerator
    torch.manual_seed(seed)
    f0 = CausalConvRNNF0Predictor(num_class=1, in_channels=80, cond_channels=512)
    h = CausalHiFTGenerator(in_channels=80, base_channels=512, nb_harmonics=8, sampling_rate=24000, nsf_alpha=0.1,
                            nsf_sigma=0.003, nsf_voiced_threshold=10, upsample_rates=[8, 5, 3],
                            upsample_kernel_sizes=[16, 11, 7], istft_params=dict(n_fft=16, hop_len=4),
                            resblock_kernel_sizes=[3, 7, 11],
                            resblock_dilation_sizes=[[1, 3, 5], [1, 3, 5], [1, 3, 5]],
                            source_resblock_kernel_sizes=[7, 7, 11],
                            source_resblock_dilation_sizes=[[1, 3, 5], [1, 3, 5], [1, 3, 5]],
                            lrelu_slope=0.1, audio_limit=0.99, conv_pre_look_right=4, f0_predictor=f0)
    with torch.no_grad():
        f0.classifier.bias.fill_(150.0)
    return h.eval()


def first_lines(e, n=6):
    return '\n'.join(str(e).strip().splitlines()[:n])


def run_variant(ir_dir, hift, device, buckets, precision, extra, mel, dump_dir=None, tag=''):
    from bench import vocoder_parity as vp
    from runtime.ov_hift import OVHiFT, default_config
    cfg = default_config(device, precision)
    cfg.update(extra)
    rec = dict(buckets='meta' if buckets is None else (buckets if buckets == 'dyn' else list(buckets)), precision=precision,
               config={k: str(v) for k, v in cfg.items()})
    t0 = time.perf_counter()
    try:
        o = OVHiFT(ir_dir, hift, device, buckets=buckets, config=cfg, dump_feeds=dump_dir, dump_tag=tag)
    except Exception as e:                                   # noqa: BLE001
        rec.update(ok=False, stage='compile', error=first_lines(e), compile_sec=round(time.perf_counter() - t0, 2))
        return rec
    rec['compile_sec'] = {str(k): v for k, v in o.compile_sec.items()}
    rec['static_ir'] = {str(k): v for k, v in o.static_ir.items()}
    try:
        with torch.inference_mode():
            want, _ = hift.inference(mel, finalize=True)
            got, _ = o.inference(mel, finalize=True)
    except Exception as e:                                   # noqa: BLE001
        rec.update(ok=False, stage='infer', error=first_lines(e))
        return rec
    g, w = got.numpy().reshape(-1), want.numpy().reshape(-1)
    fin = bool(np.isfinite(g).all())
    rec.update(stage='done', nonfinite=int((~np.isfinite(g)).sum()), all_zero=bool(fin and not np.any(g)),
               rms_ov=round(float(np.sqrt(np.mean(np.nan_to_num(g) ** 2))), 5),
               rms_ref=round(float(np.sqrt(np.mean(w ** 2))), 5), hift_stats=dict(o.stats))
    rec.update(vp.wav_metrics(np.nan_to_num(g), w) if fin else dict(snr_db=None, lsd_db=None))
    rec['ok'] = bool(fin and not rec['all_zero'] and (rec.get('snr_db') or 0) >= 30)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ir_dir', default=None)
    ap.add_argument('--model_dir', default=None, help='real torch HiFT host parts / reference')
    ap.add_argument('--decoder_dir', default=None)
    ap.add_argument('--random_full', action='store_true', help='CosyVoice3-size random HiFT, exported to a temp dir')
    ap.add_argument('--device', default='GPU.0')
    ap.add_argument('--buckets', nargs='+', default=['meta', 'dyn'],
                    help='variants: "meta" (IR meta buckets), "dyn", or one int per static variant')
    ap.add_argument('--precisions', nargs='+', default=['f16', 'f32'])
    ap.add_argument('--config', nargs='*', default=None, help='extra compile config KEY=VALUE for every variant')
    ap.add_argument('--try_configs', action='store_true',
                    help='also try known GPU workaround options one by one (winograd off, activations scale)')
    ap.add_argument('--frames', type=int, default=230, help='mel frames of the test input (<= smallest bucket)')
    ap.add_argument('--dump_feeds', default=None, help='dir: npz of the first OV feed per variant')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    import openvino as ov
    from bench import vocoder_parity as vp
    tmp = None
    if a.random_full:
        from export.export_hift import export_hift
        hift = random_full_hift()
        if not a.ir_dir:
            tmp = tempfile.mkdtemp(prefix='hift_full_')
            export_hift(hift, tmp, 'fp16', buckets=(256,), log=print)
            a.ir_dir = tmp
    else:
        if not (a.model_dir and a.ir_dir):
            raise SystemExit('need --ir_dir and --model_dir (or --random_full)')
        from export.upstream_load import load_flow_hift
        _, hift, _, _ = load_flow_hift(a.model_dir, keep=('hift',), decoder_dir=a.decoder_dir)
    core = ov.Core()
    res = dict(ov=ov.__version__, device=a.device,
               device_name=core.get_property(a.device.split('.')[0], 'FULL_DEVICE_NAME')
               if a.device.split('.')[0] in core.available_devices else None,
               ir_dir=a.ir_dir, random_full=a.random_full, frames=a.frames, variants=[])
    try:
        res['gpu_arch'] = core.get_property(a.device, 'DEVICE_ARCHITECTURE')
    except Exception:                                        # noqa: BLE001
        pass
    mel = torch.from_numpy(vp.smooth_mel(a.frames, np.random.default_rng(0))[None])
    extra = parse_kv(a.config)
    configs = [extra]
    if a.try_configs:
        configs += [dict(extra, GPU_DISABLE_WINOGRAD_CONVOLUTION=True), dict(extra, ACTIVATIONS_SCALE_FACTOR=8.0)]
    for b in a.buckets:
        buckets = None if b == 'meta' else ('dyn' if b == 'dyn' else [int(b)])
        for p in a.precisions:
            for cfg in configs:
                tag = f"{b}_{p}" + ''.join(f'_{k}' for k in cfg if k not in extra)
                t0 = time.perf_counter()
                try:
                    rec = run_variant(a.ir_dir, hift, a.device, buckets, p, cfg, mel, a.dump_feeds, tag)
                except Exception:                            # noqa: BLE001
                    rec = dict(ok=False, stage='harness', error=traceback.format_exc()[-1500:])
                rec.update(variant=tag, wall_sec=round(time.perf_counter() - t0, 2))
                print('[variant]', json.dumps({k: v for k, v in rec.items() if k != 'hift_stats'}), flush=True)
                res['variants'].append(rec)
    res['any_ok'] = any(v.get('ok') for v in res['variants'])
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=1, default=str)
    print('wrote', a.out, 'any_ok', res['any_ok'])
    return 0


if __name__ == '__main__':
    sys.exit(main())
