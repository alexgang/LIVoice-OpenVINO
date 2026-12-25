"""Environment, device, model, IR, and audio self-check for LIVoice-Simul MVP.

Usage:
    python tools/diagnose.py [--root DIR] [--json]
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
from typing import Dict, List, Optional, Tuple

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_ROOT = os.path.dirname(SCRIPT_DIR)

REQUIRED_HOST_KEYS = (
    'thinker_model.model.embed_tokens.weight',
    'talker_text_embed.weight',
    'talker.decoder.embed_tokens.weight',
    'talker.llm_decoder.weight',
)

REQUIRED_DEPS = (
    ('openvino', True),
    ('torch', True),
    ('transformers', True),
    ('safetensors', True),
    ('soundfile', True),
    ('librosa', True),
    ('aiohttp', True),
    ('psutil', True),
    ('onnxruntime', False),
    ('hyperpyyaml', True),
    ('numpy', True),
    ('tkinter', False),
)

IR_SPECS: Dict[str, dict] = {
    'encoder': {
        'dirs': ('encoder_c2560',),
        'files': ('encoder.xml', 'encoder.bin', 'encoder_meta.json'),
        'required': True,
    },
    'thinker_npu_cpu': {
        'dirs': ('thinker_v5sm',),
        'files': ('thinker_L1.xml', 'thinker_L1.bin', 'thinker_L10.xml', 'thinker_L10.bin', 'lm_head.xml', 'lm_head.bin', 'thinker_meta.json'),
        'required': False,
    },
    'thinker_igpu': {
        'dirs': ('thinker_v5sf',),
        'files': ('thinker_L1.xml', 'thinker_L1.bin', 'thinker_L10.xml', 'thinker_L10.bin', 'lm_head.xml', 'lm_head.bin', 'thinker_meta.json'),
        'required': False,
    },
    'talker': {
        'dirs': ('talker_int8_m512', 'talker_int8_m1024', 'talker_int8_dyn', 'talker_int8'),
        'files': ('talker_L1.xml', 'talker_L1.bin', 'bridge.xml', 'bridge.bin', 'talker_meta.json'),
        'required': True,
    },
    'flow': {
        'dirs': ('flow_int8', 'flow_fp16'),
        'files': ('flow_dit.xml', 'flow_dit.bin', 'flow_pre.xml', 'flow_pre.bin', 'flow_meta.json'),
        'required': True,
    },
    'hift': {
        'dirs': ('hift_fp16',),
        'files': ('hift.xml', 'hift.bin', 'hift_meta.json'),
        'required': True,
    },
}


def _dir_size_mb(path: str) -> float:
    total = 0
    for root, _dirs, files in os.walk(path):
        for fn in files:
            try:
                total += os.path.getsize(os.path.join(root, fn))
            except OSError:
                pass
    return round(total / (1024.0 * 1024.0), 1)


def _check_deps() -> Tuple[dict, bool]:
    items = []
    ok = True
    for mod, required in REQUIRED_DEPS:
        try:
            m = importlib.import_module(mod)
            ver = getattr(m, '__version__', None) or getattr(m, 'TkVersion', None) or 'installed'
            items.append({'name': mod, 'status': 'OK', 'version': str(ver), 'required': required})
        except Exception as exc:                            # noqa: BLE001
            status = 'FAIL' if required else 'WARN'
            if required:
                ok = False
            items.append({'name': mod, 'status': status, 'error': str(exc), 'required': required})
    return {
        'python_version': sys.version.split()[0],
        'executable': sys.executable,
        'items': items,
        'ok': ok,
    }, ok


def _check_devices(root: str) -> Tuple[dict, bool]:
    if root not in sys.path:
        sys.path.insert(0, root)
    try:
        from runtime.device_config import default_config, default_device_cache_dir, probe_devices
        devs = probe_devices()
        ids = [d['id'] for d in devs]
        cfg = default_config(ids)

        def _inspect_cache(dev_id: str) -> dict:
            cdir = default_device_cache_dir(dev_id, cfg.get('npu_cache_dir') or None)
            file_count = 0
            total_mb = 0.0
            if cdir and os.path.isdir(cdir):
                for fn in os.listdir(cdir):
                    if fn.lower().endswith(('.blob', '.cl_cache')):
                        file_count += 1
                        try:
                            total_mb += os.path.getsize(os.path.join(cdir, fn)) / (1024.0 * 1024.0)
                        except OSError:
                            pass
            mode_sup = False
            try:
                import openvino as ov
                core = ov.Core()
                props = set(core.get_property(dev_id, 'SUPPORTED_PROPERTIES'))
                mode_sup = 'CACHE_MODE' in props
            except Exception:                               # noqa: BLE001
                pass
            return {
                'dir': cdir,
                'writable': bool(cdir),
                'mode': cfg.get('cache_mode', 'OPTIMIZE_SIZE'),
                'cache_mode_supported': mode_sup,
                'cache_files': file_count,
                'cache_size_mb': round(total_mb, 1),
            }

        device_caches = {d_id: _inspect_cache(d_id) for d_id in ids if d_id in ('NPU', 'GPU.0', 'CPU')}
        npu_cache = None
        if 'NPU' in device_caches:
            nc = device_caches['NPU']
            npu_cache = {
                **nc,
                'blob_count': nc['cache_files'],
                'blob_size_mb': nc['cache_size_mb'],
            }
        return {
            'devices': devs,
            'recommended_preset': cfg['preset'],
            'recommended_devices': cfg['devices'],
            'npu_cache': npu_cache,
            'device_caches': device_caches,
            'ok': len(devs) > 0,
        }, len(devs) > 0
    except Exception as exc:                                # noqa: BLE001
        return {'devices': [], 'error': str(exc), 'ok': False}, False


def _inspect_safetensors_keys(model_dir: str) -> Tuple[List[str], str, Optional[str]]:
    idx_path = os.path.join(model_dir, 'model.safetensors.index.json')
    single_path = os.path.join(model_dir, 'model.safetensors')
    if os.path.isfile(single_path):
        try:
            from safetensors import safe_open
            with safe_open(single_path, framework='pt', device='cpu') as f:
                return list(f.keys()), 'single', None
        except Exception as exc:                            # noqa: BLE001
            return [], 'single', str(exc)
    if os.path.isfile(idx_path):
        try:
            with open(idx_path, encoding='utf-8') as f:
                wmap = json.load(f).get('weight_map') or {}
            missing_shards = sorted({fn for k, fn in wmap.items()
                                     if k in REQUIRED_HOST_KEYS and not os.path.isfile(os.path.join(model_dir, fn))})
            if missing_shards:
                return [], 'sharded', f'Missing shard files: {missing_shards}'
            return list(wmap.keys()), 'sharded', None
        except Exception as exc:                            # noqa: BLE001
            return [], 'sharded', str(exc)
    return [], 'missing', 'Neither model.safetensors nor model.safetensors.index.json found'


def _check_model(root: str) -> Tuple[dict, bool]:
    model_dir = os.environ.get('LIVOICE_MODELS_DIR') or os.path.join(root, 'models', 'LIVoice-Simul-4B')
    checks = []
    ok = True
    if not os.path.isdir(model_dir):
        return {
            'model_dir': model_dir,
            'checks': [{'name': 'model_dir', 'status': 'FAIL', 'detail': 'Directory not found'}],
            'size_mb': 0.0,
            'ok': False,
        }, False

    for fn in ('config.json', 'tokenizer.json'):
        p = os.path.join(model_dir, fn)
        exists = os.path.isfile(p)
        if not exists:
            ok = False
        checks.append({'name': fn, 'status': 'OK' if exists else 'FAIL', 'detail': 'present' if exists else 'missing'})

    keys, mode, err = _inspect_safetensors_keys(model_dir)
    if err:
        ok = False
        checks.append({'name': 'host_safetensors', 'status': 'FAIL', 'detail': f'{mode}: {err}'})
    else:
        missing = [k for k in REQUIRED_HOST_KEYS if k not in keys]
        if missing:
            ok = False
            checks.append({'name': 'host_safetensors', 'status': 'FAIL', 'detail': f'{mode}: missing keys {missing}'})
        else:
            checks.append({'name': 'host_safetensors', 'status': 'OK', 'detail': f'{mode}: all 4 host keys present'})

    dec_dir = os.path.join(model_dir, 'speech_decoder')
    for fn, required in (
        ('hift.pt', True),
        ('cosyvoice3.yaml', True),
        ('campplus.onnx', False),
        ('speech_tokenizer_v3.onnx', False),
    ):
        p = os.path.join(dec_dir, fn)
        exists = os.path.isfile(p)
        if exists:
            checks.append({'name': f'speech_decoder/{fn}', 'status': 'OK', 'detail': f'{round(os.path.getsize(p)/1048576.0, 1)} MB'})
        else:
            if required:
                ok = False
            checks.append({'name': f'speech_decoder/{fn}', 'status': 'FAIL' if required else 'WARN', 'detail': 'missing'})

    return {
        'model_dir': model_dir,
        'checks': checks,
        'size_mb': _dir_size_mb(model_dir),
        'ok': ok,
    }, ok


def _check_ir(root: str) -> Tuple[dict, bool]:
    ir_root = os.environ.get('LIVOICE_IR_DIR') or os.path.join(root, 'ir')
    items = []
    ok = True
    total_mb = 0.0
    thinker_found = 0
    for stage, spec in IR_SPECS.items():
        found_dir = None
        for cand in spec['dirs']:
            p = os.path.join(ir_root, cand)
            if os.path.isdir(p):
                found_dir = p
                break
        if found_dir is None:
            status = 'FAIL' if spec['required'] else 'WARN'
            if spec['required']:
                ok = False
            items.append({'stage': stage, 'status': status, 'dir': None, 'detail': f'none of {spec["dirs"]} found'})
            continue
        missing = [f for f in spec['files'] if not os.path.isfile(os.path.join(found_dir, f))]
        sz = _dir_size_mb(found_dir)
        total_mb += sz
        if missing:
            status = 'FAIL'
            ok = False
            items.append({'stage': stage, 'status': status, 'dir': os.path.basename(found_dir), 'size_mb': sz, 'detail': f'missing {missing}'})
        else:
            if stage.startswith('thinker_'):
                thinker_found += 1
            items.append({'stage': stage, 'status': 'OK', 'dir': os.path.basename(found_dir), 'size_mb': sz, 'detail': 'complete'})

    if thinker_found == 0:
        ok = False
        items.append({'stage': 'thinker_any', 'status': 'FAIL', 'dir': None, 'detail': 'Need at least one of thinker_v5sm or thinker_v5sf'})

    return {
        'ir_root': ir_root,
        'items': items,
        'total_size_mb': round(total_mb, 1),
        'ok': ok,
    }, ok


def _check_audio(root: str) -> dict:
    if root not in sys.path:
        sys.path.insert(0, root)
    try:
        from app.audio_io import has_wasapi_loopback, list_input_devices
        devs = list_input_devices()
        loopback = bool(has_wasapi_loopback())
        return {
            'status': 'OK' if (len(devs) > 0 or loopback) else 'WARN',
            'input_devices': devs,
            'wasapi_loopback': loopback,
        }
    except Exception as exc:                                # noqa: BLE001
        return {'status': 'WARN', 'input_devices': [], 'wasapi_loopback': False, 'error': str(exc)}


def _check_bgsep(root: str) -> dict:
    bg_dir = os.path.join(root, 'models', 'bgsep')
    xml_p = os.path.join(bg_dir, 'htdemucs_core.xml')
    bin_p = os.path.join(bg_dir, 'htdemucs_core.bin')
    if os.path.isfile(xml_p) and os.path.isfile(bin_p):
        sz = round((os.path.getsize(xml_p) + os.path.getsize(bin_p)) / (1024.0 * 1024.0), 1)
        return {'status': 'OK', 'dir': bg_dir, 'size_mb': sz, 'detail': 'htdemucs_core.{xml,bin} ready'}
    return {'status': 'WARN', 'dir': bg_dir, 'size_mb': 0.0, 'detail': 'optional BGM model not found'}


def run_diagnostics(root: str) -> dict:
    root = os.path.abspath(root)
    deps, deps_ok = _check_deps()
    devs, devs_ok = _check_devices(root)
    model, model_ok = _check_model(root)
    ir, ir_ok = _check_ir(root)
    audio = _check_audio(root)
    bgsep = _check_bgsep(root)
    overall_ok = bool(deps_ok and devs_ok and model_ok and ir_ok)
    return {
        'ok': overall_ok,
        'root': root,
        'deps': deps,
        'devices': devs,
        'model': model,
        'ir': ir,
        'audio': audio,
        'bgsep': bgsep,
    }


def _tag(status: str) -> str:
    return {'OK': '[ OK ]', 'WARN': '[WARN]', 'FAIL': '[FAIL]'}.get(status, f'[{status}]')


def _print_report(rep: dict):
    print('=== LIVoice-Simul MVP Self-Check ===')
    print(f'Root: {rep["root"]}')
    print()

    deps = rep['deps']
    print(f'1. Python & Dependencies ({deps["python_version"]} | {deps["executable"]})')
    for it in deps['items']:
        extra = it.get('version') or it.get('error', '')
        print(f'   {_tag(it["status"])} {it["name"]:14s} {extra}')
    print()

    devs = rep['devices']
    print('2. OpenVINO Devices')
    if devs.get('devices'):
        for d in devs['devices']:
            print(f'   [ OK ] {d["label"]}')
        print(f'   Recommended preset: {devs["recommended_preset"]} -> {devs["recommended_devices"]}')
        dcs = devs.get('device_caches') or {}
        for d_id in ('NPU', 'GPU.0', 'CPU'):
            if d_id in dcs:
                nc = dcs[d_id]
                tag = 'OK' if nc.get('writable') else 'WARN'
                sup = 'mode-supported' if nc.get('cache_mode_supported') else 'dir-cache'
                print(f'   {_tag(tag)} {d_id:5s} cache: {nc.get("dir")} ({nc.get("mode")} {sup}, {nc.get("cache_files")} files, {nc.get("cache_size_mb")} MB)')
    else:
        print(f'   [FAIL] No usable OpenVINO device: {devs.get("error", "none")}')
    print()

    model = rep['model']
    print(f'3. Host Model Weights ({model["size_mb"]} MB) - {model["model_dir"]}')
    for c in model['checks']:
        print(f'   {_tag(c["status"])} {c["name"]:28s} {c["detail"]}')
    print()

    ir = rep['ir']
    print(f'4. OpenVINO IR Assets ({ir["total_size_mb"]} MB) - {ir["ir_root"]}')
    for it in ir['items']:
        name = it.get('dir') or it['stage']
        sz = f'{it["size_mb"]} MB' if 'size_mb' in it else ''
        print(f'   {_tag(it["status"])} {it["stage"]:16s} {name:18s} {sz:9s} {it["detail"]}')
    print()

    audio = rep['audio']
    print('5. Audio I/O')
    print(f'   {_tag("OK" if audio["wasapi_loopback"] else "WARN")} WASAPI loopback available: {audio["wasapi_loopback"]}')
    print(f'   {_tag("OK" if audio["input_devices"] else "WARN")} Input devices detected: {len(audio["input_devices"])}')
    for d in audio['input_devices'][:8]:
        print(f'        - {d.get("name", d)}')
    print()

    bgsep = rep.get('bgsep') or {'status': 'WARN', 'size_mb': 0.0, 'detail': 'not checked'}
    print('6. BGM Separation Model (Optional)')
    print(f'   {_tag(bgsep["status"])} htdemucs_core    {bgsep["size_mb"]} MB   {bgsep["detail"]}')
    print()

    print(f'RESULT: {"PASS" if rep["ok"] else "FAIL"}')


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description='LIVoice-Simul MVP environment self-check')
    ap.add_argument('--root', default=DEFAULT_ROOT, help='Package or repo root directory')
    ap.add_argument('--json', action='store_true', help='Print JSON report')
    ap.add_argument('--auto-tune', dest='auto_tune', action='store_true', help='Run fast hardware auto-benchmark & print recommended placement')
    args = ap.parse_args(argv)
    rep = run_diagnostics(args.root)
    if args.auto_tune:
        if args.root not in sys.path:
            sys.path.insert(0, os.path.abspath(args.root))
        from runtime.auto_tune import run_auto_tune
        rep['auto_tune'] = run_auto_tune(base_dir=os.path.abspath(args.root))
    if args.json:
        print(json.dumps(rep, ensure_ascii=False, indent=2))
    else:
        _print_report(rep)
        if rep.get('auto_tune'):
            at = rep['auto_tune']
            print()
            print(f'=== Auto-Tune Recommendation ({at["elapsed_s"]}s) ===')
            print(at['summary_text'])
    return 0 if rep['ok'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
