"""Isolated memory footprint of ONE vocoder IR (LIV-013): HiFT or Flow, OpenVINO only -- no torch, no reference
model, no other component in the process.

    python tools\\ir_mem.py --component hift --ir_dir ir\\hift_fp16_v2 --devices CPU GPU.0 --precision f32 \
        --cases single all --out results\\liv013_mem_hift.json --timing_valid true
    python tools\\ir_mem.py --component flow --ir_dir ir\\flow_fp16 --devices CPU GPU.0 \
        --cases single all --out results\\liv013_mem_flow_fp16.json --timing_valid true

Every (device, case) runs in a FRESH child process (so the numbers do not include an earlier compile) and records
process memory at four points:
    import      after `import openvino` + ov.Core() (the baseline)
    plugin      after compiling + running a trivial 1-op model on the device(s): plugin DLLs / runtime, shared
                by every component of a process (summary rss_*_mb are relative to this point = the IR's own share;
                `delta` is relative to import, `delta_vs_plugin` to plugin)
    read        after read_model of every IR the case needs
    compile     after compile_model + create_infer_request
    infer       after --warm warm infers (+1 timed) with synthetic inputs of the real shapes
Process memory = rss_mb (working set), private_mb (Windows private bytes / commit; elsewhere = vms) and
peak_wset_mb; deltas vs `import` are in `delta`.  GPU: device memory as reported by the plugin
(core.get_property(device, 'GPU_MEMORY_STATISTICS'): bytes per allocation type, summed into total_mb), at the
same four points, plus GPU_DEVICE_TOTAL_MEM_SIZE; if the property is not exposed, the error text is recorded.
Cases:
  hift  single = hift_T<--bucket> (default 256) static IR; all = every static IR in hift_meta.json (6 buckets).
        Input = one bucket-sized feed x [1,80,T], s_stft [1,n_fft+2,T*up+1] (= the runtime's end-padded feed).
  flow  single = flow_dit.xml reshaped to the --bucket (default 800 = 2 s prompt + 10 s context + 48 new +
        lookahead = 702 mel frames, bucket 800), CFG batch 2; all = every bucket of flow_meta.json + flow_pre.xml on
        --pre_device (CPU, as OVFlow).  Input = CFG batch 2 at the case bucket (x, mu, cond [2,80,T], t [2],
        spks [2,80], cos/sin [1,T,rot], bias [1,1,T,T]); flow_pre gets one 351-token call.
Precision: --precision (default f32 = INFERENCE_PRECISION_HINT, as the runtime uses on CPU; on GPU.0 f32 is the
only working HiFT mode since LIV-011; for Flow on GPU pass --precision none to keep the plugin default f16).
Hold MACHINE_LOCK (the numbers are only meaningful on an otherwise idle machine).
"""
import argparse
import json
import os
import subprocess
import sys
import time


def proc_mem():
    try:
        import psutil
        mi = psutil.Process().memory_info()
        priv = getattr(mi, 'private', None)
        return dict(rss_mb=round(mi.rss / 2**20, 1),
                    private_mb=round((priv if priv is not None else mi.vms) / 2**20, 1),
                    peak_wset_mb=round(getattr(mi, 'peak_wset', 0) / 2**20, 1) or None)
    except Exception as e:                                   # noqa: BLE001
        return dict(error=repr(e))


def gpu_mem(core, device):
    if not device.upper().startswith('GPU'):
        return None
    out = {}
    try:
        st = core.get_property(device, 'GPU_MEMORY_STATISTICS')
        st = {str(k): int(v) for k, v in dict(st).items()}
        out.update(stats_bytes=st, total_mb=round(sum(st.values()) / 2**20, 1))
    except Exception as e:                                   # noqa: BLE001
        out['stats_error'] = repr(e)[:300]
    try:
        out['device_total_mb'] = round(int(core.get_property(device, 'GPU_DEVICE_TOTAL_MEM_SIZE')) / 2**20, 1)
    except Exception as e:                                   # noqa: BLE001
        out['device_total_error'] = repr(e)[:300]
    return out


def _feeds(cm, fill):
    import numpy as np
    rng = np.random.default_rng(0)
    feeds = {}
    for p in cm.inputs:
        name = p.get_any_name()
        shape = list(p.get_partial_shape().to_shape())
        if name in fill:
            feeds[name] = fill[name](shape)
        elif p.get_element_type().is_integral():
            feeds[name] = np.zeros(shape, dtype=np.int64)
        else:
            feeds[name] = (rng.standard_normal(shape) * 0.1).astype(np.float32)
    return feeds


def plan_hift(ir_dir, case, bucket):
    import numpy as np
    meta = json.load(open(os.path.join(ir_dir, 'hift_meta.json'), encoding='utf-8'))
    static = meta.get('static_irs') or {}
    if not static:
        raise SystemExit(f'{ir_dir}: no static IRs in hift_meta.json (export without --no_static)')
    keys = [str(bucket)] if case == 'single' else sorted(static, key=int)
    if case == 'single' and str(bucket) not in static:
        raise SystemExit(f'bucket {bucket} not in {sorted(static, key=int)}')
    fill = dict(x=lambda s: (np.random.default_rng(1).standard_normal(s) * 1.5 - 5).astype(np.float32))
    return [dict(tag=f'hift_T{k}', xml=os.path.join(ir_dir, static[k]), reshape=None, fill=fill,
                 infer=(k == keys[0] if case == 'single' else True)) for k in keys], meta


def plan_flow(ir_dir, case, bucket, pre_device):
    import numpy as np
    meta = json.load(open(os.path.join(ir_dir, 'flow_meta.json'), encoding='utf-8'))
    n, r = int(meta['mel_dim']), int(meta['rot_dim'])
    keys = [int(bucket)] if case == 'single' else sorted(int(b) for b in meta['buckets'])

    def shp(T):
        return dict(x=[2, n, T], mu=[2, n, T], cond=[2, n, T], cos=[1, T, r], sin=[1, T, r], bias=[1, 1, T, T])
    fill = dict(t=lambda s: np.full(s, 0.5, np.float32), bias=lambda s: np.zeros(s, np.float32))
    items = [dict(tag=f'flow_dit_T{T}', xml=os.path.join(ir_dir, 'flow_dit.xml'), reshape=shp(T), fill=fill,
                  infer=(T == int(bucket)) or case == 'all') for T in keys]
    if case == 'all':
        nt = 351
        items.append(dict(tag='flow_pre', xml=os.path.join(ir_dir, 'flow_pre.xml'), device=pre_device,
                          reshape=None, infer=True, dyn_shapes=dict(tokens=[1, nt], valid=[1, nt]),
                          fill=dict(tokens=lambda s: np.zeros(s, np.int64), valid=lambda s: np.ones(s, np.float32))))
    return items, meta


def child(a):
    """One (device, case) in this process."""
    import numpy as np
    t_start = time.perf_counter()
    import openvino as ov
    core = ov.Core()
    rec = dict(device=a.device, case=a.case, component=a.component, ov=ov.__version__, points={}, gpu={})

    def mark(k):
        rec['points'][k] = proc_mem()
        g = gpu_mem(core, a.device)
        if g is not None:
            rec['gpu'][k] = g
    mark('import')
    # load the device plugin(s) with a trivial 1-op model first: the plugin DLLs / runtime (~100 MB on GPU) are
    # shared by every component of the process, so `delta_vs_plugin` is the IR's own share
    devs = [a.device] + ([a.pre_device] if a.component == 'flow' and a.case == 'all' and a.pre_device != a.device
                         else [])
    from openvino import opset13 as ops
    p = ops.parameter([1, 8], np.float32)
    triv = ov.Model([ops.relu(p)], [p])
    keep = [core.compile_model(triv, d) for d in devs]
    for k in keep:
        k.create_infer_request().infer({0: np.zeros((1, 8), np.float32)})
    mark('plugin')
    if a.component == 'hift':
        items, meta = plan_hift(a.ir_dir, a.case, a.bucket or 256)
    else:
        items, meta = plan_flow(a.ir_dir, a.case, a.bucket or 800, a.pre_device)
    models = []
    for it in items:
        m = core.read_model(it['xml'])
        if it.get('reshape'):
            m.reshape({k: ov.PartialShape(v) for k, v in it['reshape'].items()})
        models.append(m)
    mark('read')
    cfg = {'PERFORMANCE_HINT': 'LATENCY'}
    if a.precision != 'none':
        cfg['INFERENCE_PRECISION_HINT'] = a.precision
    rec['config'] = dict(cfg)
    reqs, csec = [], {}
    for it, m in zip(items, models):
        dev = it.get('device') or a.device
        c = dict(cfg) if dev == a.device else {'PERFORMANCE_HINT': 'LATENCY', 'INFERENCE_PRECISION_HINT': 'f32'}
        t0 = time.perf_counter()
        cm = core.compile_model(m, dev, c)
        reqs.append((it, cm, cm.create_infer_request()))
        csec[it['tag']] = dict(device=dev, sec=round(time.perf_counter() - t0, 2))
    del models
    rec['compile'] = csec
    mark('compile')
    infer_ms = {}
    for it, cm, req in reqs:
        if not it['infer']:
            continue
        if it.get('dyn_shapes'):
            rng = np.random.default_rng(0)
            feeds = {}
            for p in cm.inputs:
                nm = p.get_any_name()
                ps = p.get_partial_shape()
                s = it['dyn_shapes'].get(nm) or [d.get_length() for d in ps]
                feeds[nm] = it['fill'][nm](s) if nm in it['fill'] else (rng.standard_normal(s) * 0.1).astype(np.float32)
        else:
            feeds = _feeds(cm, it['fill'])
        for _ in range(a.warm):
            req.infer(feeds)
        t0 = time.perf_counter()
        req.infer(feeds)
        infer_ms[it['tag']] = round((time.perf_counter() - t0) * 1000, 2)
    rec['infer_ms'] = infer_ms
    mark('infer')
    def deltas(b):
        base = rec['points'][b]
        return {k: {f: (round(v[f] - base[f], 1) if isinstance(v.get(f), (int, float)) and
                        isinstance(base.get(f), (int, float)) else None) for f in ('rss_mb', 'private_mb')}
                for k, v in rec['points'].items()}
    rec['delta'] = deltas('import')
    rec['delta_vs_plugin'] = deltas('plugin')
    if rec['gpu']:
        g0 = rec['gpu']['import'].get('total_mb')
        rec['gpu_delta_mb'] = {k: (round(v['total_mb'] - g0, 1) if g0 is not None and 'total_mb' in v else None)
                               for k, v in rec['gpu'].items()}
    rec['items'] = [it['tag'] for it in items]
    rec['torch_loaded'] = 'torch' in sys.modules
    rec['wall_sec'] = round(time.perf_counter() - t_start, 2)
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--component', required=True, choices=['hift', 'flow'])
    ap.add_argument('--ir_dir', required=True)
    ap.add_argument('--devices', nargs='+', default=['CPU', 'GPU.0'])
    ap.add_argument('--cases', nargs='+', default=['single', 'all'], choices=['single', 'all'])
    ap.add_argument('--bucket', type=int, default=None, help='single case: hift 256, flow 800')
    ap.add_argument('--precision', default='f32', help='INFERENCE_PRECISION_HINT, or "none" (plugin default)')
    ap.add_argument('--pre_device', default='CPU', help='flow_pre.xml device in the flow "all" case')
    ap.add_argument('--warm', type=int, default=2)
    ap.add_argument('--timing_valid', default='unknown')
    ap.add_argument('--out', default=None)
    ap.add_argument('--child', action='store_true', help=argparse.SUPPRESS)
    ap.add_argument('--device', default=None, help=argparse.SUPPRESS)
    ap.add_argument('--case', default=None, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.child:
        print('@@REC@@' + json.dumps(child(a)), flush=True)
        return 0
    if not a.out:
        raise SystemExit('--out is required')
    import openvino as ov
    avail = ov.Core().available_devices
    res = dict(component=a.component, ir_dir=a.ir_dir, args=vars(a), timing_valid=a.timing_valid,
               available_devices=avail, runs=[], skipped=[])
    for dev in a.devices:
        if dev.split('.')[0] == 'GPU' and not any(d.startswith('GPU') for d in avail):
            res['skipped'].append(dict(device=dev, reason='no GPU device'))
            continue
        for case in a.cases:
            cmd = [sys.executable, os.path.abspath(__file__), '--child', '--component', a.component, '--ir_dir',
                   a.ir_dir, '--device', dev, '--case', case, '--precision', a.precision, '--pre_device',
                   a.pre_device, '--warm', str(a.warm)] + (['--bucket', str(a.bucket)] if a.bucket else [])
            r = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8', errors='replace')
            line = next((ln for ln in r.stdout.splitlines() if ln.startswith('@@REC@@')), None)
            if r.returncode != 0 or line is None:
                res['runs'].append(dict(device=dev, case=case, ok=False, rc=r.returncode,
                                        error=(r.stderr or r.stdout)[-2000:]))
            else:
                rec = json.loads(line[len('@@REC@@'):])
                rec['ok'] = True
                res['runs'].append(rec)
            rr = res['runs'][-1]
            print(f'[{dev} {case}] ok={rr["ok"]}', json.dumps(dict(delta=rr.get('delta'),
                                                                   gpu_delta_mb=rr.get('gpu_delta_mb'))), flush=True)
    res['summary'] = [dict(device=r['device'], case=r['case'], ok=r['ok'],
                           rss_plugin_mb=(r.get('delta') or {}).get('plugin', {}).get('rss_mb'),
                           rss_compile_mb=(r.get('delta_vs_plugin') or {}).get('compile', {}).get('rss_mb'),
                           rss_infer_mb=(r.get('delta_vs_plugin') or {}).get('infer', {}).get('rss_mb'),
                           private_infer_mb=(r.get('delta_vs_plugin') or {}).get('infer', {}).get('private_mb'),
                           gpu_compile_mb=(r.get('gpu_delta_mb') or {}).get('compile'),
                           gpu_infer_mb=(r.get('gpu_delta_mb') or {}).get('infer'),
                           infer_ms=r.get('infer_ms')) for r in res['runs']]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=1, default=str)
    print(json.dumps(res['summary'], indent=1))
    print('wrote', a.out)
    return 0 if all(r['ok'] for r in res['runs']) else 1


if __name__ == '__main__':
    sys.exit(main())
