"""Fast synthetic hardware auto-benchmark & 5-module optimal placement allocator.

Runs 3 tiny in-memory OpenVINO opset13 micro-benchmarks across available devices
(NPU / iGPU / CPU, plus P-Core/E-Core probe on hybrid CPUs) in ~5-10 seconds and
recommends the best placement for Encoder / Thinker / Talker / Flow / HiFT.

Usage:
    python -m runtime.auto_tune [--json]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Callable, Dict, List, Optional

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from runtime.device_config import (  # noqa: E402
    REPO_ROOT,
    STAGE_LABELS,
    default_config,
    probe_devices,
    validate_config,
)


def _sys_ram_mb() -> tuple:
    try:
        import psutil
        vm = psutil.virtual_memory()
        return round(vm.total / 1048576.0, 1), round(vm.available / 1048576.0, 1)
    except Exception:                                       # noqa: BLE001
        return None, None


def _build_prefill_model(dtype_str: str = 'f16'):
    import openvino as ov
    from openvino import opset13 as ops

    rng = np.random.default_rng(7)
    dt = ov.Type.f16 if dtype_str == 'f16' else ov.Type.f32
    np_dt = np.float16 if dtype_str == 'f16' else np.float32
    x = ops.parameter([1, 10, 1024], dt, name='x')
    cur = x
    for _ in range(4):
        w = ops.constant((rng.standard_normal((1024, 1024)) * 0.02).astype(np_dt))
        cur = ops.relu(ops.matmul(cur, w, False, False))
    return ov.Model([ops.result(cur)], [x], 'autotune_prefill_gemm')


def _build_decode_model(dtype_str: str = 'f16'):
    import openvino as ov
    from openvino import opset13 as ops

    rng = np.random.default_rng(11)
    dt = ov.Type.f16 if dtype_str == 'f16' else ov.Type.f32
    np_dt = np.float16 if dtype_str == 'f16' else np.float32
    x = ops.parameter([1, 1, 2048], dt, name='x')
    cur = x
    for _ in range(4):
        w = ops.constant((rng.standard_normal((2048, 2048)) * 0.02).astype(np_dt))
        cur = ops.relu(ops.matmul(cur, w, False, False))
    return ov.Model([ops.result(cur)], [x], 'autotune_decode_ar')


def _build_conv_model(dtype_str: str = 'f32'):
    import openvino as ov
    from openvino import opset13 as ops

    rng = np.random.default_rng(13)
    dt = ov.Type.f16 if dtype_str == 'f16' else ov.Type.f32
    np_dt = np.float16 if dtype_str == 'f16' else np.float32
    x = ops.parameter([1, 80, 256], dt, name='x')
    cur = ops.unsqueeze(x, ops.constant(np.array([2], dtype=np.int64)))  # [1, 80, 1, 256]
    for _ in range(3):
        w = ops.constant((rng.standard_normal((80, 80, 1, 5)) * 0.05).astype(np_dt))
        cur = ops.relu(ops.convolution(cur, w, strides=[1, 1], pads_begin=[0, 2], pads_end=[0, 2], dilations=[1, 1]))
    return ov.Model([ops.result(cur)], [x], 'autotune_conv_vocoder')


def _bench_one(core, model, device: str, x_np: np.ndarray, *,
               cfg: Optional[dict] = None, warmups: int = 2, iters: int = 8) -> dict:
    t0 = time.perf_counter()
    c_cfg = {'PERFORMANCE_HINT': 'LATENCY'}
    if cfg:
        c_cfg.update(cfg)
    try:
        cm = core.compile_model(model, device, c_cfg)
        compile_s = round(time.perf_counter() - t0, 3)
        req = cm.create_infer_request()
        for _ in range(warmups):
            req.infer({0: x_np})
        times = []
        for _ in range(iters):
            s = time.perf_counter()
            req.infer({0: x_np})
            times.append((time.perf_counter() - s) * 1000.0)
        out = req.get_output_tensor(0).data
        nonfinite = int(np.sum(~np.isfinite(out)))
        return {
            'ok': nonfinite == 0,
            'compile_s': compile_s,
            'median_ms': round(float(np.median(times)), 3),
            'nonfinite': nonfinite,
        }
    except Exception as exc:                                # noqa: BLE001
        return {'ok': False, 'error': str(exc)[:200]}


def recommend_placement(bench_results: Dict[str, dict], available_ids: List[str], *,
                        ir_root: Optional[str] = None,
                        total_ram_mb: Optional[float] = None,
                        hybrid_cpu: bool = False) -> dict:
    """Pure decision logic mapping synthetic micro-benchmark timings to optimal 5-module config."""
    avail = set(available_ids)

    def _ms(dev: str, op: str) -> Optional[float]:
        r = (bench_results.get(dev) or {}).get(op) or {}
        if r.get('ok') and r.get('median_ms') is not None:
            return float(r['median_ms'])
        return None

    has_v5sm = (ir_root is None) or os.path.isdir(os.path.join(ir_root, 'thinker_v5sm'))
    has_v5sf = (ir_root is None) or os.path.isdir(os.path.join(ir_root, 'thinker_v5sf'))

    devices: Dict[str, str] = {}
    reasons: Dict[str, str] = {}

    # 1. HiFT: never NPU (not verified on NPU); prefer CPU to avoid stealing iGPU from Talker/Flow
    devices['hift'] = 'CPU'
    hift_core = 'PCORE_ONLY' if hybrid_cpu else 'ANY_CORE'
    reasons['hift'] = (
        f'CPU ({hift_core}) 异步执行，避免与 Talker/Flow 争抢 iGPU 且避开 f16 Snake NaN'
        if hybrid_cpu else 'CPU 异步执行（f32 稳态高精度，避免争抢 iGPU）'
    )

    # 2. Flow: never NPU (>25 min compile); prefer GPU.0 if faster/healthy, else CPU
    gpu_conv = _ms('GPU.0', 'conv_vocoder') if 'GPU.0' in avail else None
    cpu_conv = _ms('CPU', 'conv_vocoder')
    if 'GPU.0' in avail and gpu_conv is not None and (cpu_conv is None or gpu_conv <= cpu_conv * 1.15):
        devices['flow'] = 'GPU.0'
        reasons['flow'] = f'GPU.0 卷积/DiT 较快 ({gpu_conv:.2f} ms vs CPU {cpu_conv if cpu_conv is not None else -1:.2f} ms)，避开 NPU 超长编译'
    else:
        devices['flow'] = 'CPU'
        reasons['flow'] = '无可用/更快 iGPU，回退至 CPU'

    # 3. Talker: prefer GPU.0 when decode beats CPU (NPU AR decode is too slow ~3075 ms/chunk)
    gpu_dec = _ms('GPU.0', 'decode_ar') if 'GPU.0' in avail else None
    cpu_dec = _ms('CPU', 'decode_ar')
    if 'GPU.0' in avail and gpu_dec is not None and (cpu_dec is None or gpu_dec <= cpu_dec * 1.25):
        devices['talker'] = 'GPU.0'
        reasons['talker'] = f'GPU.0 自回归步长最优 ({gpu_dec:.2f} ms vs CPU {cpu_dec if cpu_dec is not None else -1:.2f} ms)'
    else:
        devices['talker'] = 'CPU'
        reasons['talker'] = '无可用/更快 iGPU，Talker 分配至 CPU'

    # 4. Thinker: offload to NPU when NPU is healthy & competitive (frees GPU.0 for Talker+Flow)
    npu_pre = _ms('NPU', 'prefill_gemm') if 'NPU' in avail else None
    gpu_pre = _ms('GPU.0', 'prefill_gemm') if 'GPU.0' in avail else None
    cpu_pre = _ms('CPU', 'prefill_gemm')
    gpu_busy = (devices['talker'] == 'GPU.0' or devices['flow'] == 'GPU.0')
    npu_competitive = (
        npu_pre is not None
        and (gpu_pre is None or npu_pre <= gpu_pre * (3.0 if gpu_busy else 1.25))
        and (cpu_pre is None or npu_pre <= cpu_pre * 1.5)
    )
    if 'NPU' in avail and has_v5sm and npu_competitive:
        devices['thinker'] = 'NPU'
        reasons['thinker'] = f'NPU 矩阵吞吐健康 ({npu_pre:.2f} ms)，独立卸载 4B Thinker 释放 iGPU 给语音链路'
    elif 'GPU.0' in avail and has_v5sf and gpu_pre is not None and (cpu_pre is None or gpu_pre <= cpu_pre * 1.1):
        devices['thinker'] = 'GPU.0'
        reasons['thinker'] = f'NPU 不可用或偏慢，使用 GPU.0 ({gpu_pre:.2f} ms, thinker_v5sf)'
    else:
        devices['thinker'] = 'CPU'
        reasons['thinker'] = '仅 CPU 可用或 GPU/NPU 未通过测速，Thinker 分配至 CPU'

    # 5. Encoder: CPU E-Core on hybrid Panther Lake when NPU+iGPU are busy; GPU.0 only if CPU > 3x slower & GPU idle
    enc_core = 'ECORE_ONLY' if (hybrid_cpu and devices['hift'] == 'CPU') else 'ANY_CORE'
    if (
        'GPU.0' in avail and gpu_conv is not None and cpu_conv is not None
        and cpu_conv > gpu_conv * 3.0 and devices['talker'] != 'GPU.0'
    ):
        devices['encoder'] = 'GPU.0'
        reasons['encoder'] = f'CPU 偏慢 ({cpu_conv:.2f} ms vs GPU.0 {gpu_conv:.2f} ms)，Encoder 分配至 GPU.0'
    else:
        devices['encoder'] = 'CPU'
        reasons['encoder'] = (
            f'CPU ({enc_core}) 独立运行，与 HiFT (PCORE) / Thinker (NPU) / 语音 (iGPU) 错核并发'
            if enc_core == 'ECORE_ONLY'
            else 'CPU 稳定并发，避免挤占 iGPU'
        )

    cfg = default_config(available_ids)
    cfg['devices'] = devices
    cfg['encoder_core_type'] = enc_core
    cfg['hift_core_type'] = hift_core
    cfg['hift_async'] = True
    cfg['thinker_turbo'] = (devices['thinker'] == 'NPU')
    cfg['gpu_high_priority'] = any(d.startswith('GPU') for d in devices.values())
    cfg['gpu_keepalive_ms'] = 25.0 if any(d.startswith('GPU') for d in devices.values()) else 0.0
    cfg['gpu_keepalive_guard_ms'] = 25.0
    cfg['cache_enabled'] = True
    cfg['npu_cache_enabled'] = True
    cfg['gpu_cache_enabled'] = True
    cfg['cpu_cache_enabled'] = True
    cfg['chunk_ms'] = 2560
    resolved, warnings = validate_config(cfg, available_ids=available_ids, ir_root=ir_root)

    ram_warning = None
    if total_ram_mb is not None and total_ram_mb < 24000.0:
        ram_warning = f'检测到物理内存约 {total_ram_mb/1024:.1f} GB（推荐 32 GB），运行期可能出现内存吃紧或换页。'

    lines = [
        f'推荐配置 ({resolved["preset"]}):',
        *(f'  - {STAGE_LABELS[s]}: {devices[s]}  （{reasons[s]}）' for s in ('encoder', 'thinker', 'talker', 'flow', 'hift')),
    ]
    if ram_warning:
        lines.append(f'  ⚠ {ram_warning}')

    return {
        'recommended_config': resolved,
        'stage_reasons': reasons,
        'warnings': warnings,
        'ram_warning': ram_warning,
        'summary_text': '\n'.join(lines),
    }


def run_auto_tune(core=None, base_dir: Optional[str] = None, include_dgpu: bool = False,
                  on_log: Optional[Callable[[str], None]] = None) -> dict:
    """Benchmark available OpenVINO devices with tiny synthetic ops and recommend 5-module placement."""
    import openvino as ov

    t_all = time.perf_counter()
    log_fn = on_log or (lambda _m: None)
    core = core or ov.Core()
    base = base_dir or REPO_ROOT
    ir_root = os.path.join(base, 'ir')
    if not os.path.isdir(ir_root):
        ir_root = None

    devs = probe_devices(core, include_dgpu=include_dgpu)
    avail_ids = [d['id'] for d in devs]
    total_ram_mb, avail_ram_mb = _sys_ram_mb()

    m_pre_f16 = _build_prefill_model('f16')
    m_pre_f32 = _build_prefill_model('f32')
    m_dec_f16 = _build_decode_model('f16')
    m_dec_f32 = _build_decode_model('f32')
    m_conv_f32 = _build_conv_model('f32')
    m_conv_f16 = _build_conv_model('f16')

    rng = np.random.default_rng(0)
    x_pre_f16 = (rng.standard_normal((1, 10, 1024)) * 0.05).astype(np.float16)
    x_pre_f32 = x_pre_f16.astype(np.float32)
    x_dec_f16 = (rng.standard_normal((1, 1, 2048)) * 0.05).astype(np.float16)
    x_dec_f32 = x_dec_f16.astype(np.float32)
    x_conv_f32 = (rng.standard_normal((1, 80, 256)) * 0.05).astype(np.float32)
    x_conv_f16 = x_conv_f32.astype(np.float16)

    bench: Dict[str, dict] = {}
    hybrid_cpu = False
    hw_meta: Dict[str, dict] = {}

    for d in devs:
        did = d['id']
        du = did.upper()
        log_fn(f'测速设备 {d["label"]} …')
        meta = {'name': d['name'], 'short_type': d['short_type']}
        try:
            props = set(core.get_property(did, 'SUPPORTED_PROPERTIES'))
        except Exception:                                   # noqa: BLE001
            props = set()
        for k in ('DEVICE_ARCHITECTURE', 'NPU_MAX_TILES', 'GPU_EXECUTION_UNITS_COUNT'):
            if k in props:
                try:
                    meta[k] = str(core.get_property(did, k))
                except Exception:                           # noqa: BLE001
                    pass
        hw_meta[did] = meta

        use_f16 = du.startswith(('NPU', 'GPU'))
        extra = {'NPU_TURBO': True} if (du.startswith('NPU') and 'NPU_TURBO' in props) else {}
        bench[did] = {
            'prefill_gemm': _bench_one(
                core, m_pre_f16 if use_f16 else m_pre_f32, did,
                x_pre_f16 if use_f16 else x_pre_f32, cfg=extra, warmups=2, iters=8,
            ),
            'decode_ar': _bench_one(
                core, m_dec_f16 if use_f16 else m_dec_f32, did,
                x_dec_f16 if use_f16 else x_dec_f32, cfg=extra, warmups=2, iters=12,
            ),
            'conv_vocoder': _bench_one(
                core, m_conv_f16 if use_f16 else m_conv_f32, did,
                x_conv_f16 if use_f16 else x_conv_f32, cfg=extra, warmups=2, iters=8,
            ),
        }

        if du == 'CPU' and 'SCHEDULING_CORE_TYPE' in props:
            p_res = _bench_one(core, m_conv_f32, did, x_conv_f32,
                               cfg={'SCHEDULING_CORE_TYPE': 'PCORE_ONLY'}, warmups=1, iters=6)
            e_res = _bench_one(core, m_conv_f32, did, x_conv_f32,
                               cfg={'SCHEDULING_CORE_TYPE': 'ECORE_ONLY'}, warmups=1, iters=6)
            bench['CPU_PCORE'] = {'conv_vocoder': p_res}
            bench['CPU_ECORE'] = {'conv_vocoder': e_res}
            if p_res.get('ok') and e_res.get('ok'):
                hybrid_cpu = True

    rec = recommend_placement(
        bench, avail_ids, ir_root=ir_root, total_ram_mb=total_ram_mb, hybrid_cpu=hybrid_cpu,
    )
    elapsed_s = round(time.perf_counter() - t_all, 2)
    return {
        'ok': True,
        'elapsed_s': elapsed_s,
        'total_ram_mb': total_ram_mb,
        'avail_ram_mb': avail_ram_mb,
        'hybrid_cpu': hybrid_cpu,
        'hardware': hw_meta,
        'devices_bench': bench,
        **rec,
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description='Fast hardware auto-tune for LIVoice-Simul')
    ap.add_argument('--base_dir', default=REPO_ROOT)
    ap.add_argument('--json', action='store_true')
    args = ap.parse_args(argv)
    res = run_auto_tune(base_dir=args.base_dir)
    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        print(f'=== LIVoice-Simul Auto-Tune ({res["elapsed_s"]}s) ===')
        for dev, ops in res['devices_bench'].items():
            parts = []
            for name, r in ops.items():
                parts.append(f'{name}={r["median_ms"]:.2f}ms' if r.get('ok') else f'{name}=FAIL')
            print(f'  {dev:10s}: ' + ' | '.join(parts))
        print()
        print(res['summary_text'])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
