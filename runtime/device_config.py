"""Per-module OpenVINO inference device configuration for LIVoice-Simul.

Single source of truth shared by:
- runtime/patch.py (OVLiveEngine / MockLiveEngine)
- server/bridge.py (GET /api/devices, POST /api/config, WebSocket control)
- app/gui.py (Desktop GUI 5-module device panel)
- extension/ (Browser Extension popup device settings)

Stages: encoder / thinker / talker / flow / hift.
"""
from __future__ import annotations

import copy
import json
import os
from typing import Dict, List, Optional, Tuple

STAGES = ('encoder', 'thinker', 'talker', 'flow', 'hift')
CORE_TYPES = ('ANY_CORE', 'PCORE_ONLY', 'ECORE_ONLY')
DIRECTIONS = ('en2zh', 'zh2en', 'zh2ja')
CHUNK_OPTIONS = (2560, 1920)

STAGE_LABELS = {
    'encoder': 'Encoder (Voxtral)',
    'thinker': 'Thinker (Qwen3.5-4B)',
    'talker': 'Talker (0.6B)',
    'flow': 'Flow (CosyVoice3 DiT)',
    'hift': 'HiFT (声码器)',
}

PRESETS: Dict[str, dict] = {
    'panther_lake_optimal': {
        'label': 'Panther Lake 最优 (推荐)',
        'devices': {
            'encoder': 'CPU',
            'thinker': 'NPU',
            'talker': 'GPU.0',
            'flow': 'GPU.0',
            'hift': 'CPU',
        },
        'encoder_core_type': 'ECORE_ONLY',
        'hift_core_type': 'PCORE_ONLY',
        'hift_async': True,
        'thinker_turbo': True,
        'gpu_high_priority': True,
        'torch_threads': 2,
        'chunk_ms': 2560,
        'flow_context_sec': 7.4,
    },
    'igpu_cpu': {
        'label': '集显 + CPU (无 NPU 机型)',
        'devices': {
            'encoder': 'CPU',
            'thinker': 'GPU.0',
            'talker': 'GPU.0',
            'flow': 'GPU.0',
            'hift': 'CPU',
        },
        'encoder_core_type': 'ANY_CORE',
        'hift_core_type': 'ANY_CORE',
        'hift_async': True,
        'thinker_turbo': False,
        'gpu_high_priority': True,
        'torch_threads': 2,
        'chunk_ms': 2560,
        'flow_context_sec': 7.4,
    },
    'cpu_only': {
        'label': '全 CPU 兼容模式',
        'devices': {
            'encoder': 'CPU',
            'thinker': 'CPU',
            'talker': 'CPU',
            'flow': 'CPU',
            'hift': 'CPU',
        },
        'encoder_core_type': 'ANY_CORE',
        'hift_core_type': 'ANY_CORE',
        'hift_async': True,
        'thinker_turbo': False,
        'gpu_high_priority': False,
        'torch_threads': 2,
        'chunk_ms': 2560,
        'flow_context_sec': 7.4,
    },
}

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def probe_devices(core=None) -> List[dict]:
    """Return available OpenVINO devices as [{'id': 'CPU', 'name': '...'}, ...]."""
    try:
        if core is None:
            import openvino as ov
            core = ov.Core()
        devs = []
        for d in core.available_devices:
            try:
                name = str(core.get_property(d, 'FULL_DEVICE_NAME'))
            except Exception:                               # noqa: BLE001
                name = d
            devs.append({'id': str(d), 'name': name})
        if devs:
            return devs
    except Exception:                                       # noqa: BLE001
        pass
    return [{'id': 'CPU', 'name': 'CPU (Fallback)'}]


def default_config(available_ids: Optional[List[str]] = None) -> dict:
    """Choose the best preset matching available_ids and return a complete config dict."""
    if available_ids is None:
        available_ids = [d['id'] for d in probe_devices()]
    avail = set(available_ids)
    if 'NPU' in avail and 'GPU.0' in avail:
        preset_key = 'panther_lake_optimal'
    elif 'GPU.0' in avail:
        preset_key = 'igpu_cpu'
    else:
        preset_key = 'cpu_only'
    p = PRESETS[preset_key]
    return {
        'preset': preset_key,
        'devices': copy.deepcopy(p['devices']),
        'encoder_core_type': p['encoder_core_type'],
        'encoder_threads': 0,
        'hift_core_type': p['hift_core_type'],
        'hift_threads': 0,
        'hift_async': bool(p['hift_async']),
        'thinker_turbo': bool(p['thinker_turbo']),
        'gpu_high_priority': bool(p['gpu_high_priority']),
        'torch_threads': int(p['torch_threads']),
        'chunk_ms': int(p['chunk_ms']),
        'flow_context_sec': float(p['flow_context_sec']),
        'gpu_keepalive_ms': 0.0,
        'gpu_keepalive_guard_ms': 120.0,
        'direction': 'en2zh',
        'speaker_follow': True,
        'ir_root': 'ir',
        'model_dir': os.path.join('models', 'LIVoice-Simul-4B'),
        'ir_overrides': {},
    }


def apply_preset(cfg: dict, preset_key: str) -> dict:
    """Return a copy of cfg updated with the selected preset fields."""
    if preset_key not in PRESETS:
        raise ValueError(f'unknown preset: {preset_key}')
    out = copy.deepcopy(cfg)
    p = PRESETS[preset_key]
    out['preset'] = preset_key
    out['devices'] = copy.deepcopy(p['devices'])
    for k in ('encoder_core_type', 'hift_core_type', 'hift_async', 'thinker_turbo',
              'gpu_high_priority', 'torch_threads', 'chunk_ms', 'flow_context_sec'):
        out[k] = p[k]
    return out


def _abs_path(path: str, base_dir: Optional[str]) -> str:
    if os.path.isabs(path):
        return path
    return os.path.join(base_dir or REPO_ROOT, path)


def resolve_ir_paths(cfg: dict, base_dir: Optional[str] = None) -> Dict[str, str]:
    """Resolve the OpenVINO IR directory for each of the 5 stages."""
    base = base_dir or REPO_ROOT
    ir_root = _abs_path(cfg.get('ir_root') or 'ir', base)
    overrides = cfg.get('ir_overrides') or {}
    devs = cfg.get('devices') or {}
    chunk_ms = int(cfg.get('chunk_ms') or 2560)

    def pick(stage: str, candidates: List[str]) -> str:
        ov_path = overrides.get(stage)
        if ov_path:
            return _abs_path(ov_path, base)
        for name in candidates:
            p = os.path.join(ir_root, name)
            if os.path.isdir(p):
                return p
        return os.path.join(ir_root, candidates[0])

    th_dev = str(devs.get('thinker') or 'NPU').upper()
    thinker_cands = ['thinker_v5sf', 'thinker_v5sm'] if th_dev.startswith('GPU') else ['thinker_v5sm', 'thinker_v5sf']

    return {
        'encoder': pick('encoder', [f'encoder_c{chunk_ms}', 'encoder_c2560', 'encoder_c1920']),
        'thinker': pick('thinker', thinker_cands),
        'talker': pick('talker', ['talker_int8_m512', 'talker_int8_m1024', 'talker_int8_dyn', 'talker_int8']),
        'flow': pick('flow', ['flow_int8', 'flow_fp16']),
        'hift': pick('hift', ['hift_fp16']),
    }


def validate_config(cfg: Optional[dict], available_ids: Optional[List[str]] = None,
                    ir_root: Optional[str] = None) -> Tuple[dict, List[str]]:
    """Normalize, validate, and apply safe fallbacks. Returns (resolved_cfg, warnings)."""
    warnings: List[str] = []
    if available_ids is None:
        avail_list = [d['id'] for d in probe_devices()]
    else:
        avail_list = list(available_ids)
    avail = set(avail_list)

    base = default_config(avail_list)
    out = copy.deepcopy(base)
    if isinstance(cfg, dict):
        for k, v in cfg.items():
            if k == 'devices' and isinstance(v, dict):
                out['devices'].update({sk: str(sv) for sk, sv in v.items() if sk in STAGES and sv})
            elif k == 'ir_overrides' and isinstance(v, dict):
                out['ir_overrides'] = {str(sk): str(sv) for sk, sv in v.items() if sk in STAGES and sv}
            elif k in out:
                out[k] = v

    # Normalize scalar fields
    if out['encoder_core_type'] not in CORE_TYPES:
        warnings.append(f'encoder_core_type={out["encoder_core_type"]!r} 无效，已回退为 ANY_CORE')
        out['encoder_core_type'] = 'ANY_CORE'
    if out['hift_core_type'] not in CORE_TYPES:
        warnings.append(f'hift_core_type={out["hift_core_type"]!r} 无效，已回退为 ANY_CORE')
        out['hift_core_type'] = 'ANY_CORE'
    if out['direction'] not in DIRECTIONS:
        warnings.append(f'direction={out["direction"]!r} 无效，已回退为 en2zh')
        out['direction'] = 'en2zh'
    try:
        cm = int(out['chunk_ms'])
    except Exception:                                       # noqa: BLE001
        cm = 2560
    if cm not in CHUNK_OPTIONS:
        warnings.append(f'chunk_ms={cm} 不受支持，已回退为 2560')
        cm = 2560
    out['chunk_ms'] = cm
    out['encoder_threads'] = max(0, int(out.get('encoder_threads') or 0))
    out['hift_threads'] = max(0, int(out.get('hift_threads') or 0))
    out['torch_threads'] = max(1, int(out.get('torch_threads') or 2))
    out['hift_async'] = bool(out.get('hift_async', True))
    out['thinker_turbo'] = bool(out.get('thinker_turbo', True))
    out['gpu_high_priority'] = bool(out.get('gpu_high_priority', True))
    out['speaker_follow'] = bool(out.get('speaker_follow', True))
    out['flow_context_sec'] = max(2.0, min(12.0, float(out.get('flow_context_sec') or 7.4)))
    out['gpu_keepalive_ms'] = max(0.0, float(out.get('gpu_keepalive_ms') or 0.0))
    out['gpu_keepalive_guard_ms'] = max(0.0, float(out.get('gpu_keepalive_guard_ms') or 120.0))

    # Validate each stage device against availability & known hardware rules
    fallback_gpu = 'GPU.0' if 'GPU.0' in avail else next((d for d in avail_list if d.startswith('GPU')), None)
    for stage in STAGES:
        dev = str(out['devices'].get(stage) or 'CPU')
        if avail and dev not in avail:
            fb = fallback_gpu if (fallback_gpu and stage not in ('hift', 'encoder')) else 'CPU'
            warnings.append(f'{STAGE_LABELS[stage]} 指定的设备 {dev} 在本机不可用，已回退至 {fb}')
            dev = fb
        du = dev.upper()
        if stage == 'flow' and du.startswith('NPU'):
            fb = fallback_gpu or 'CPU'
            warnings.append(f'Flow 不支持 NPU（编译超时），已自动回退至 {fb}')
            dev = fb
        elif stage == 'hift' and du.startswith('NPU'):
            warnings.append('HiFT 不支持 NPU，已自动回退至 CPU')
            dev = 'CPU'
        elif stage == 'hift' and du.startswith('GPU'):
            warnings.append('HiFT 在 GPU 上将强制使用 f32 精度（避开 Snake f16 NaN）；建议放 CPU + PCORE_ONLY')
        elif stage == 'talker' and du.startswith('NPU'):
            warnings.append('Talker 在 NPU 上延迟较高（约 3075 ms/chunk），运行时自检失败会自动回退 GPU.0')
        out['devices'][stage] = dev

    # Non-fatal IR directory check
    if ir_root is not None:
        check_cfg = dict(out, ir_root=ir_root)
        base_check = os.path.dirname(os.path.abspath(ir_root)) if os.path.isabs(ir_root) else REPO_ROOT
        if os.path.isdir(_abs_path(ir_root, REPO_ROOT)):
            paths = resolve_ir_paths(check_cfg, base_check if os.path.isabs(ir_root) else REPO_ROOT)
            for stage, p in paths.items():
                if not os.path.isdir(p):
                    warnings.append(f'{STAGE_LABELS[stage]} 未找到 IR 目录：{p}')

    return out, warnings


def _cpu_supported_props(core) -> set:
    try:
        return set(core.get_property('CPU', 'SUPPORTED_PROPERTIES'))
    except Exception:                                       # noqa: BLE001
        return set()


def _gpu_supported_props(core, device: str) -> set:
    try:
        return set(core.get_property(device, 'SUPPORTED_PROPERTIES'))
    except Exception:                                       # noqa: BLE001
        return set()


def build_compile_configs(core, cfg: dict) -> Dict[str, dict]:
    """Build OpenVINO compile_model config dict for each of the 5 stages."""
    from runtime.devices import compile_config

    devs = cfg.get('devices') or {}
    cpu_props = _cpu_supported_props(core) if core is not None else set()
    out: Dict[str, dict] = {}
    for stage in STAGES:
        dev = str(devs.get(stage) or 'CPU')
        du = dev.upper()
        turbo = bool(cfg.get('thinker_turbo', True)) if (stage == 'thinker' and du.startswith('NPU')) else False
        c, _ = compile_config(core, dev, turbo=turbo) if core is not None else ({'PERFORMANCE_HINT': 'LATENCY'}, {})
        if du.startswith('GPU') and cfg.get('gpu_high_priority', True):
            gp = _gpu_supported_props(core, dev) if core is not None else set()
            if not gp or 'GPU_HOST_TASK_PRIORITY' in gp:
                c['GPU_HOST_TASK_PRIORITY'] = 'HIGH'
        if du.startswith('CPU') and stage in ('flow', 'hift'):
            c['INFERENCE_PRECISION_HINT'] = 'f32'
        elif du.startswith('GPU') and stage == 'hift':
            c['INFERENCE_PRECISION_HINT'] = 'f32'
        if du.startswith('CPU') and stage == 'encoder':
            ct = cfg.get('encoder_core_type', 'ANY_CORE')
            if ct and ct != 'ANY_CORE' and (not cpu_props or 'SCHEDULING_CORE_TYPE' in cpu_props):
                c['SCHEDULING_CORE_TYPE'] = ct
            nt = int(cfg.get('encoder_threads') or 0)
            if nt > 0:
                c['INFERENCE_NUM_THREADS'] = nt
        if du.startswith('CPU') and stage == 'hift':
            ct = cfg.get('hift_core_type', 'ANY_CORE')
            if ct and ct != 'ANY_CORE' and (not cpu_props or 'SCHEDULING_CORE_TYPE' in cpu_props):
                c['SCHEDULING_CORE_TYPE'] = ct
            nt = int(cfg.get('hift_threads') or 0)
            if nt > 0:
                c['INFERENCE_NUM_THREADS'] = nt
        out[stage] = c
    return out


def config_path() -> str:
    """User config path under %LOCALAPPDATA%\\LIVoiceOV\\config.json (fallback repo root)."""
    base = os.environ.get('LOCALAPPDATA') or os.path.expanduser('~')
    if base:
        d = os.path.join(base, 'LIVoiceOV')
        try:
            os.makedirs(d, exist_ok=True)
            if os.access(d, os.W_OK):
                return os.path.join(d, 'config.json')
        except Exception:                                   # noqa: BLE001
            pass
    return os.path.join(REPO_ROOT, 'livoice_config.json')


def load_config(path: Optional[str] = None, available_ids: Optional[List[str]] = None) -> Tuple[dict, List[str]]:
    p = path or config_path()
    raw = None
    if os.path.isfile(p):
        try:
            with open(p, encoding='utf-8') as f:
                raw = json.load(f)
        except Exception:                                   # noqa: BLE001
            raw = None
    return validate_config(raw, available_ids=available_ids)


def save_config(cfg: dict, path: Optional[str] = None) -> str:
    p = path or config_path()
    os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)
    with open(p, 'w', encoding='utf-8') as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
    return p
