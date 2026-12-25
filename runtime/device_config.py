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
import tempfile
from typing import Dict, List, Optional, Tuple

APP_VERSION = '1.3.0'
STAGES = ('encoder', 'thinker', 'talker', 'flow', 'hift')
CORE_TYPES = ('ANY_CORE', 'PCORE_ONLY', 'ECORE_ONLY')
BG_DELAY_OPTIONS = (8, 10, 12, 15)
NPU_CACHE_MODES = ('OPTIMIZE_SIZE', 'OPTIMIZE_SPEED')
AUDIO_CHANNEL_MODES = ('orig_left', 'dub_left', 'mix')
AUDIO_CHANNEL_LABELS = {
    'orig_left': '左原音 / 右配音 (推荐)',
    'dub_left': '左配音 / 右原音',
    'mix': '双耳混合',
}
_CACHE_DISABLE_TOKENS = {'off', 'none', '0', 'false', 'disable', 'disabled'}
DIRECTIONS = (
    'en2zh', 'zh2en',
    'zh2ja', 'ja2zh',
    'zh2ko', 'ko2zh',
    'en2ja', 'ja2en',
    'en2ko', 'ko2en',
)
DIRECTION_LABELS = {
    'en2zh': 'en2zh (英 → 中)',
    'zh2en': 'zh2en (中 → 英)',
    'zh2ja': 'zh2ja (中 → 日)',
    'ja2zh': 'ja2zh (日 → 中)',
    'zh2ko': 'zh2ko (中 → 韩)',
    'ko2zh': 'ko2zh (韩 → 中)',
    'en2ja': 'en2ja (英 → 日)',
    'ja2en': 'ja2en (日 → 英)',
    'en2ko': 'en2ko (英 → 韩)',
    'ko2en': 'ko2en (韩 → 英)',
}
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
        'gpu_keepalive_ms': 25.0,
        'gpu_keepalive_guard_ms': 25.0,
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
        'gpu_keepalive_ms': 25.0,
        'gpu_keepalive_guard_ms': 25.0,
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
        'gpu_keepalive_ms': 0.0,
        'gpu_keepalive_guard_ms': 25.0,
    },
}

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


CUSTOM_PRESET_KEY = 'custom'
CUSTOM_PRESET_LABEL = '自定义组合 (NPU / iGPU / CPU)'

_DGPU_KEYWORDS = ('dgpu', 'nvidia', 'rtx', 'gtx', 'geforce', 'radeon rx')


def _format_device_entry(dev_id: str, name: str) -> dict:
    du = dev_id.upper()
    if du.startswith('NPU'):
        short_type = 'NPU'
        label = f'NPU ({name})' if name != dev_id else 'NPU'
    elif du.startswith('GPU'):
        short_type = 'iGPU'
        label = f'iGPU [{dev_id}] ({name})' if name != dev_id else f'iGPU [{dev_id}]'
    elif du == 'CPU':
        short_type = 'CPU'
        label = f'CPU ({name})' if name != dev_id else 'CPU'
    else:
        short_type = dev_id
        label = f'{dev_id} ({name})' if name != dev_id else dev_id
    return {'id': dev_id, 'name': name, 'short_type': short_type, 'label': label}


def _device_sort_key(entry: dict) -> tuple:
    st = entry.get('short_type', '')
    order = {'NPU': 0, 'iGPU': 1, 'CPU': 2}.get(st, 3)
    return (order, entry['id'])


def _is_dgpu(dev_id: str, name: str, all_ids: List[str]) -> bool:
    low = (name or '').lower()
    if any(kw in low for kw in _DGPU_KEYWORDS):
        return True
    if dev_id.upper().startswith('GPU.') and dev_id.upper() != 'GPU.0' and 'GPU.0' in [x.upper() for x in all_ids]:
        return True
    return False


def probe_devices(core=None, include_dgpu: bool = False) -> List[dict]:
    """Return available OpenVINO devices as [{'id', 'name', 'short_type', 'label'}, ...].

    Discrete GPUs (e.g. GPU.1 / NVIDIA RTX) are filtered out by default so users
    choose cleanly among NPU / iGPU (GPU.0) / CPU.
    """
    try:
        if core is None:
            import openvino as ov
            core = ov.Core()
        raw_ids = [str(d) for d in core.available_devices]
        devs = []
        for d in raw_ids:
            try:
                name = str(core.get_property(d, 'FULL_DEVICE_NAME'))
            except Exception:                               # noqa: BLE001
                name = d
            if not include_dgpu and _is_dgpu(d, name, raw_ids):
                continue
            devs.append(_format_device_entry(d, name))
        if devs:
            devs.sort(key=_device_sort_key)
            return devs
    except Exception:                                       # noqa: BLE001
        pass
    return [_format_device_entry('CPU', 'CPU (Fallback)')]


def _env_path_override(var_name: str) -> Optional[str]:
    val = os.environ.get(var_name)
    if val and str(val).strip():
        return os.path.expanduser(str(val).strip())
    return None


def _device_cache_subdir(device: str) -> str:
    du = str(device or 'CPU').upper()
    if du.startswith('NPU'):
        return 'npu_cache'
    if du.startswith('GPU'):
        return 'gpu_cache'
    return 'cpu_cache'


def default_device_cache_dir(device: str, explicit: Optional[str] = None) -> Optional[str]:
    """Return a writable user-scope CACHE_DIR for NPU/GPU/CPU (never inside REPO_ROOT)."""
    raw = str(explicit).strip() if explicit and str(explicit).strip() else None
    if raw is None:
        env_val = os.environ.get('LIVOICE_CACHE_DIR')
        if env_val is not None and env_val.strip():
            raw = env_val.strip()
    if raw is not None and raw.lower() in _CACHE_DISABLE_TOKENS:
        return None

    subdir = _device_cache_subdir(device)
    candidates: List[str] = []
    if raw is not None:
        base_exp = os.path.expanduser(raw)
        if subdir == 'npu_cache':
            candidates.append(base_exp)
        else:
            candidates.append(os.path.join(base_exp, subdir.replace('_cache', '')))
    else:
        local_base = os.environ.get('LOCALAPPDATA') or os.path.expanduser('~')
        if local_base and local_base != '~' and os.path.isabs(local_base):
            candidates.append(os.path.join(local_base, 'LIVoiceOV', subdir))
        tmp_base = tempfile.gettempdir()
        if tmp_base and os.path.isabs(tmp_base):
            candidates.append(os.path.join(tmp_base, 'LIVoiceOV', subdir))

    repo_norm = os.path.normcase(os.path.abspath(REPO_ROOT))
    for cand in candidates:
        cand_abs = os.path.abspath(cand)
        if raw is None:
            cand_norm = os.path.normcase(cand_abs)
            if cand_norm == repo_norm or cand_norm.startswith(repo_norm + os.sep):
                continue
        try:
            os.makedirs(cand_abs, exist_ok=True)
            probe = os.path.join(cand_abs, f'.write_probe.{os.getpid()}')
            with open(probe, 'wb') as f:
                f.write(b'ok')
            os.remove(probe)
            return cand_abs
        except Exception:                                   # noqa: BLE001
            continue
    return None


def default_npu_cache_dir(explicit: Optional[str] = None) -> Optional[str]:
    """Backward-compatible helper returning the writable NPU CACHE_DIR."""
    return default_device_cache_dir('NPU', explicit)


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
        'gpu_keepalive_ms': float(p['gpu_keepalive_ms']),
        'gpu_keepalive_guard_ms': float(p['gpu_keepalive_guard_ms']),
        'cache_enabled': True,
        'cache_mode': 'OPTIMIZE_SIZE',
        'npu_cache_enabled': True,
        'npu_cache_mode': 'OPTIMIZE_SIZE',
        'npu_cache_dir': '',
        'gpu_cache_enabled': True,
        'cpu_cache_enabled': True,
        'prewarm_buckets': True,
        'output_device_name': '',
        'audio_channel_mode': 'orig_left',
        'direction': 'en2zh',
        'speaker_follow': True,
        'bg_keep': False,
        'bg_device': 'CPU',
        'bg_core_type': 'ANY_CORE',
        'bg_threads': 4,
        'bg_delay_sec': 12.0,
        'bg_duck_db': -4.0,
        'bg_vocals_to_engine': False,
        'ir_root': _env_path_override('LIVOICE_IR_DIR') or 'ir',
        'model_dir': _env_path_override('LIVOICE_MODELS_DIR') or os.path.join('models', 'LIVoice-Simul-4B'),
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
              'gpu_high_priority', 'torch_threads', 'chunk_ms', 'flow_context_sec',
              'gpu_keepalive_ms', 'gpu_keepalive_guard_ms'):
        out[k] = p[k]
    return out


def _abs_path(path: str, base_dir: Optional[str]) -> str:
    if os.path.isabs(path):
        return path
    return os.path.join(base_dir or REPO_ROOT, path)


def resolve_ir_paths(cfg: dict, base_dir: Optional[str] = None) -> Dict[str, str]:
    """Resolve the OpenVINO IR directory for each of the 5 stages."""
    base = base_dir or REPO_ROOT
    env_ir = _env_path_override('LIVOICE_IR_DIR')
    raw_ir_root = cfg.get('ir_root') or 'ir'
    if env_ir and raw_ir_root == 'ir':
        raw_ir_root = env_ir
    ir_root = _abs_path(raw_ir_root, base)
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
    ka_ms_raw = out.get('gpu_keepalive_ms')
    out['gpu_keepalive_ms'] = max(0.0, float(base['gpu_keepalive_ms'] if ka_ms_raw is None else ka_ms_raw))
    ka_g_raw = out.get('gpu_keepalive_guard_ms')
    out['gpu_keepalive_guard_ms'] = max(0.0, float(25.0 if ka_g_raw is None else ka_g_raw))
    env_cdir = (os.environ.get('LIVOICE_CACHE_DIR') or '').strip()
    env_cmode = (os.environ.get('LIVOICE_NPU_CACHE_MODE') or '').strip()
    cache_en = bool(out.get('cache_enabled', out.get('npu_cache_enabled', True)))
    npu_en = bool(out.get('npu_cache_enabled', cache_en))
    gpu_en = bool(out.get('gpu_cache_enabled', cache_en))
    cpu_en = bool(out.get('cpu_cache_enabled', cache_en))
    if env_cdir.lower() in _CACHE_DISABLE_TOKENS or env_cmode.lower() in _CACHE_DISABLE_TOKENS:
        cache_en = npu_en = gpu_en = cpu_en = False
    out['cache_enabled'] = cache_en
    out['npu_cache_enabled'] = npu_en
    out['gpu_cache_enabled'] = gpu_en
    out['cpu_cache_enabled'] = cpu_en
    cmode_raw = env_cmode.upper() if (env_cmode and env_cmode.upper() in NPU_CACHE_MODES) else str(out.get('cache_mode') or out.get('npu_cache_mode') or 'OPTIMIZE_SIZE').strip().upper()
    if cmode_raw not in NPU_CACHE_MODES:
        warnings.append(f'cache_mode={cmode_raw!r} 无效，已回退为 OPTIMIZE_SIZE')
        cmode_raw = 'OPTIMIZE_SIZE'
    out['cache_mode'] = cmode_raw
    out['npu_cache_mode'] = cmode_raw
    out['npu_cache_dir'] = str(out.get('npu_cache_dir') or '').strip()
    out['prewarm_buckets'] = bool(out.get('prewarm_buckets', True))
    out['output_device_name'] = str(out.get('output_device_name') or '').strip()
    ch_mode = str(out.get('audio_channel_mode') or 'orig_left').strip()
    if ch_mode not in AUDIO_CHANNEL_MODES:
        warnings.append(f'audio_channel_mode={ch_mode!r} 无效，已回退为 orig_left')
        ch_mode = 'orig_left'
    out['audio_channel_mode'] = ch_mode

    # Validate BGM separation settings (Phase 1: htdemucs on CPU / GPU.0 f32, no NPU)
    out['bg_keep'] = bool(out.get('bg_keep', False))
    bg_dev = str(out.get('bg_device') or 'CPU').strip()
    if bg_dev.upper().startswith('NPU'):
        warnings.append('提示：BGM 分离 (htdemucs) 暂不支持 NPU，已自动回退至 CPU')
        bg_dev = 'CPU'
    elif avail and bg_dev not in avail:
        warnings.append(f'BGM 分离指定的设备 {bg_dev} 在本机不可用，已回退至 CPU')
        bg_dev = 'CPU'
    if bg_dev.upper().startswith('GPU') and any(
        str(out['devices'].get(s) or '').upper().startswith('GPU') for s in ('talker', 'flow')
    ):
        warnings.append('提示：BGM 分离选 iGPU (f32) 额外占用约 2.7 GB 内存并与 Talker/Flow 争抢集显，推荐保持默认 CPU (4 线程)')
    out['bg_device'] = bg_dev
    bg_ct = str(out.get('bg_core_type') or 'ANY_CORE').strip().upper()
    if bg_ct not in CORE_TYPES:
        warnings.append(f'bg_core_type={bg_ct!r} 无效，已回退为 ANY_CORE')
        bg_ct = 'ANY_CORE'
    out['bg_core_type'] = bg_ct
    try:
        out['bg_threads'] = max(0, int(out.get('bg_threads') or 0))
    except Exception:                                       # noqa: BLE001
        out['bg_threads'] = 0
    try:
        out['bg_delay_sec'] = max(6.0, min(20.0, float(out.get('bg_delay_sec', 12.0))))
    except Exception:                                       # noqa: BLE001
        out['bg_delay_sec'] = 12.0
    try:
        out['bg_duck_db'] = max(-24.0, min(0.0, float(out.get('bg_duck_db', -4.0))))
    except Exception:                                       # noqa: BLE001
        out['bg_duck_db'] = -4.0
    out['bg_vocals_to_engine'] = bool(out.get('bg_vocals_to_engine', False))

    # Validate each stage device against availability; keep user's NPU/iGPU/CPU choice
    # when the device is present and emit non-blocking advisory tips for experimental combos.
    fallback_gpu = 'GPU.0' if 'GPU.0' in avail else next((d for d in avail_list if d.startswith('GPU')), None)
    for stage in STAGES:
        dev = str(out['devices'].get(stage) or 'CPU')
        if avail and dev not in avail:
            fb = fallback_gpu if (fallback_gpu and stage not in ('hift', 'encoder')) else 'CPU'
            warnings.append(f'{STAGE_LABELS[stage]} 指定的设备 {dev} 在本机不可用，已回退至 {fb}')
            dev = fb
        du = dev.upper()
        if stage == 'flow' and du.startswith('NPU'):
            warnings.append('提示：Flow 在 NPU 编译耗时较长（超过 25 分钟），如编译失败将自动回退 iGPU/CPU')
        elif stage == 'hift' and du.startswith('NPU'):
            warnings.append('提示：HiFT 在 NPU 暂未验证通过，如编译或推理异常将自动回退 CPU')
        elif stage == 'hift' and du.startswith('GPU'):
            warnings.append('提示：HiFT 在 iGPU 将强制使用 f32 精度（避开 Snake f16 NaN）')
        elif stage == 'talker' and du.startswith('NPU'):
            warnings.append('提示：Talker 在 NPU 延迟约 3075 ms/块，运行时自检异常将自动回退 iGPU')
        out['devices'][stage] = dev

    matched_preset = next(
        (k for k, p in PRESETS.items() if p['devices'] == out['devices']),
        CUSTOM_PRESET_KEY,
    )
    out['preset'] = matched_preset

    # Normalize persisted absolute paths when a portable package has been moved
    if out.get('model_dir') and os.path.isabs(str(out['model_dir'])) and not os.path.isdir(str(out['model_dir'])):
        warnings.append(f'配置的 model_dir 不存在（{out["model_dir"]}），已重置为默认相对路径 models/LIVoice-Simul-4B')
        out['model_dir'] = _env_path_override('LIVOICE_MODELS_DIR') or os.path.join('models', 'LIVoice-Simul-4B')
    if out.get('ir_root') and os.path.isabs(str(out['ir_root'])) and not os.path.isdir(str(out['ir_root'])):
        warnings.append(f'配置的 ir_root 不存在（{out["ir_root"]}），已重置为默认相对路径 ir')
        out['ir_root'] = _env_path_override('LIVOICE_IR_DIR') or 'ir'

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


def _device_supported_props(core, device: str) -> set:
    try:
        return set(core.get_property(device, 'SUPPORTED_PROPERTIES'))
    except Exception:                                       # noqa: BLE001
        return set()


def _cpu_supported_props(core) -> set:
    return _device_supported_props(core, 'CPU')


def _gpu_supported_props(core, device: str) -> set:
    return _device_supported_props(core, device)


def build_compile_configs(core, cfg: dict) -> Dict[str, dict]:
    """Build OpenVINO compile_model config dict for each of the 5 stages."""
    from runtime.devices import compile_config

    devs = cfg.get('devices') or {}
    cpu_props = _cpu_supported_props(core) if core is not None else set()
    global_cache_en = bool(cfg.get('cache_enabled', True))
    cache_mode = str(cfg.get('cache_mode') or cfg.get('npu_cache_mode') or 'OPTIMIZE_SIZE').strip().upper()
    if cache_mode not in NPU_CACHE_MODES:
        cache_mode = 'OPTIMIZE_SIZE'
    explicit_dir = cfg.get('npu_cache_dir') or None
    out: Dict[str, dict] = {}
    for stage in STAGES:
        dev = str(devs.get(stage) or 'CPU')
        du = dev.upper()
        turbo = bool(cfg.get('thinker_turbo', True)) if du.startswith('NPU') else False
        c, _ = compile_config(core, dev, turbo=turbo) if core is not None else ({'PERFORMANCE_HINT': 'LATENCY'}, {})
        want_cache = False
        if du.startswith('NPU'):
            want_cache = global_cache_en and bool(cfg.get('npu_cache_enabled', True))
        elif du.startswith('GPU'):
            want_cache = global_cache_en and bool(cfg.get('gpu_cache_enabled', True))
        elif du == 'CPU':
            want_cache = global_cache_en and bool(cfg.get('cpu_cache_enabled', True))
        if want_cache:
            cdir = default_device_cache_dir(dev, explicit_dir)
            if cdir:
                dev_props = _device_supported_props(core, dev) if core is not None else set()
                if not dev_props or 'CACHE_DIR' in dev_props or du == 'CPU':
                    c['CACHE_DIR'] = cdir
                    if not dev_props or 'CACHE_MODE' in dev_props:
                        c['CACHE_MODE'] = cache_mode
        if du.startswith('GPU') and cfg.get('gpu_high_priority', True):
            gp = _gpu_supported_props(core, dev) if core is not None else set()
            if not gp or 'GPU_HOST_TASK_PRIORITY' in gp:
                c['GPU_HOST_TASK_PRIORITY'] = 'HIGH'
        if du.startswith('CPU') and stage in ('flow', 'hift', 'talker'):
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
    """User config path: LIVOICE_CONFIG_PATH -> %LOCALAPPDATA%\\LIVoiceOV\\config.json -> temp -> repo root."""
    override = _env_path_override('LIVOICE_CONFIG_PATH')
    if override:
        return override
    candidates: List[str] = []
    base = os.environ.get('LOCALAPPDATA') or os.path.expanduser('~')
    if base and base != '~' and os.path.isabs(base):
        candidates.append(os.path.join(base, 'LIVoiceOV'))
    tmp_base = tempfile.gettempdir()
    if tmp_base and os.path.isabs(tmp_base):
        candidates.append(os.path.join(tmp_base, 'LIVoiceOV'))
    for d in candidates:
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
