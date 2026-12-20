"""Device compile configs, reusing livecaption's NPU turbo helper when available.

livecaption's App ships `app/npu_turbo.py::turbo_props(core, on_log)` (APP-139; NPU_TURBO must only go into
compile_model's config, never core.set_property). We import that exact implementation if the App
checkout is present (LIV_APP_DIR, default C:/Users/Trekker-PTL/confucius4-openvino/app), else fall back
to a minimal equivalent.
"""
import os
import sys

APP_DIR = os.environ.get('LIV_APP_DIR', 'C:/Users/Trekker-PTL/confucius4-openvino/app')

# Default stage placement (LIV-011).  HiFT = CPU: on A (Panther Lake GPU, OV 2026.5.1) the LIV-010 HiFT IR gives
# all-zero / NaN output with static buckets and a "concat primitive" error with the dynamic graph, while CPU f32 is
# 51.5 dB.  Switch: pass a device explicitly (bench --hift_device / --device), or env LIV_HIFT_DEVICE=GPU.0.
DEFAULT_PLACEMENT = dict(thinker='NPU', talker='GPU.0', flow='GPU.0', encoder='CPU', frontend='CPU',
                         hift=os.environ.get('LIV_HIFT_DEVICE', 'CPU'))


def parse_kv(items):
    """['KEY=VALUE', ...] -> compile config dict; YES/TRUE/NO/FALSE -> bool, numbers -> int/float, else str."""
    out = {}
    for it in items or []:
        k, sep, v = it.partition('=')
        if not sep:
            raise ValueError(f'config item needs KEY=VALUE, got {it!r}')
        lv = v.strip().lower()
        if lv in ('yes', 'true'):
            out[k] = True
        elif lv in ('no', 'false'):
            out[k] = False
        else:
            try:
                out[k] = int(v)
            except ValueError:
                try:
                    out[k] = float(v)
                except ValueError:
                    out[k] = v
    return out


def _supported(core, device):
    try:
        return set(core.get_property(device, 'SUPPORTED_PROPERTIES'))
    except Exception:                                   # noqa: BLE001
        return set()


def npu_turbo_props(core, on_log=print):
    if os.path.isdir(APP_DIR) and APP_DIR not in sys.path:
        sys.path.append(APP_DIR)
    try:
        from npu_turbo import turbo_props               # same implementation as the App
        props = dict(turbo_props(core=core, on_log=on_log))
        props['_source'] = 'app.npu_turbo'
        return props
    except Exception:                                   # noqa: BLE001
        pass
    if 'NPU_TURBO' in _supported(core, 'NPU'):
        return {'NPU_TURBO': True, '_source': 'fallback'}
    on_log('NPU_TURBO not supported by this driver; compiling without turbo')
    return {'_source': 'fallback-unsupported'}


def compile_config(core, device, turbo=True, cache_dir=None, extra=None, on_log=print):
    """Compile-time config for a device. Returns (config, info) where info notes where turbo came from."""
    cfg = {'PERFORMANCE_HINT': 'LATENCY'}
    info = {}
    if device.startswith('NPU') and turbo:
        t = npu_turbo_props(core, on_log)
        info['turbo_source'] = t.pop('_source', '?')
        cfg.update(t)
    if cache_dir:
        cfg['CACHE_DIR'] = cache_dir
    cfg.update(extra or {})
    return cfg, info


def device_names(core):
    out = {}
    for d in core.available_devices:
        try:
            out[d] = core.get_property(d, 'FULL_DEVICE_NAME')
        except Exception:                               # noqa: BLE001
            out[d] = '?'
    return out
