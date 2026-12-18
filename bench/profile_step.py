"""LIV-003c: where does a Thinker step spend its time? (diagnostic, not a gate)

    python -m bench.profile_step --ir_dir ir/thinker/int4 --device GPU.0 --L 1 --iters 60 \
        --out results/liv003c_prof_gpu_int4.json [--cache_dir ir/cache_prof] [--no_turbo]

Per graph length L it reports (median / p95 ms):
  * infer_feeds   : req.infer(dict of numpy)        -- what OVStaticThinker does today (host copy + infer)
  * infer_preset  : req.infer() with input tensors set once (shared host memory)   -- no per-step host copy
  * outputs_read  : np.array() of every output (what commit() touches)
  * state_bytes   : bytes of state inputs / outputs per step
  * perf_counts   : PERF_COUNT=YES per-op real time, summed by node type and top 25 nodes (one extra compile)
"""
import argparse
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from runtime.devices import compile_config, device_names  # noqa: E402
from runtime.state_bank import SlotBank, StateBank  # noqa: E402


def _stats(ts):
    a = np.asarray(ts) * 1000
    return dict(p50=round(float(np.percentile(a, 50)), 2), p95=round(float(np.percentile(a, 95)), 2), n=len(a))


def _feeds(cm, meta, L, rng):
    types = {}
    for p in cm.inputs:
        for n in p.get_names():
            types[n] = p.get_element_type().to_dtype()
    first = lambda pref, idx: types.get(f'{pref}.{idx[0]}', np.float32) if idx else np.float32  # noqa: E731
    if meta.get('kv_mode') == 'stateful':
        bank = SlotBank(meta, ring=True)
    else:
        bank = StateBank(meta, kv_dtype=first('past_k', meta['full_idx']), conv_dtype=first('conv', meta['lin_idx']),
                         ring=True)
    filled = min(64, bank.M // 2)                      # a realistic, partly filled cache
    bank.pos = filled
    bank.slot_time[:filled] = np.arange(filled)
    f = bank.step_inputs(L, L)
    f['x'] = (rng.standard_normal((1, L, meta['hidden_size'])) * 0.1).astype(types.get('x', np.float32))
    f.update(bank.state_inputs())
    return {k: v for k, v in f.items() if k in types}


def _names(port):
    return sorted(port.get_names())[0]


def run(core, ir_dir, device, L, iters, cfg, perf):
    import openvino as ov
    with open(os.path.join(ir_dir, 'thinker_meta.json'), encoding='utf-8') as fh:
        meta = json.load(fh)
    xml = os.path.join(ir_dir, f'thinker_L{L}.xml')
    rng = np.random.default_rng(0)
    res = {}
    c = dict(cfg)
    if perf:
        c['PERF_COUNT'] = True
    t0 = time.perf_counter()
    cm = core.compile_model(xml, device, c)
    res['compile_sec'] = round(time.perf_counter() - t0, 2)
    feeds = _feeds(cm, meta, L, rng)
    st_in = sum(v.nbytes for k, v in feeds.items() if k.startswith(('past_', 'conv.', 'rec.')))
    req = cm.create_infer_request()
    for _ in range(3):
        req.infer(feeds)
    st_out = sum(req.get_tensor(p).data.nbytes for p in cm.outputs if not _names(p).startswith('hidden'))
    res['state_bytes'] = dict(inputs=int(st_in), outputs=int(st_out))
    if not perf:
        t = []
        for _ in range(iters):
            a = time.perf_counter()
            req.infer(feeds)
            t.append(time.perf_counter() - a)
        res['infer_feeds_ms'] = _stats(t)
        req2 = cm.create_infer_request()
        keep = {}
        for p in cm.inputs:
            name = next(n for n in p.get_names() if n in feeds)
            keep[name] = np.ascontiguousarray(feeds[name])
            req2.set_tensor(p, ov.Tensor(keep[name], shared_memory=True))
        for _ in range(3):
            req2.infer()
        t, r = [], []
        for _ in range(iters):
            a = time.perf_counter()
            req2.infer()
            b = time.perf_counter()
            _ = [np.array(req2.get_tensor(p).data) for p in cm.outputs]
            t.append(b - a)
            r.append(time.perf_counter() - b)
        res['infer_preset_ms'] = _stats(t)
        res['outputs_read_ms'] = _stats(r)
    else:
        agg = defaultdict(float)
        nodes = defaultdict(float)
        n = max(5, iters // 4)
        for _ in range(n):
            req.infer(feeds)
            for pi in req.profiling_info:
                us = pi.real_time.total_seconds() * 1e6
                agg[pi.node_type] += us
                nodes[(pi.node_name, pi.node_type, pi.exec_type)] += us
        tot = sum(agg.values()) or 1.0
        res['perf_iters'] = n
        res['perf_total_ms_per_step'] = round(tot / n / 1000, 2)
        res['perf_by_type'] = [dict(type=k, ms=round(v / n / 1000, 3), pct=round(100 * v / tot, 1))
                               for k, v in sorted(agg.items(), key=lambda kv: -kv[1])[:30]]
        res['perf_top_nodes'] = [dict(name=k[0][:120], type=k[1], exec=k[2], ms=round(v / n / 1000, 3))
                                 for k, v in sorted(nodes.items(), key=lambda kv: -kv[1])[:25]]
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ir_dir', required=True)
    ap.add_argument('--device', default='GPU.0')
    ap.add_argument('--L', type=int, nargs='+', default=[1])
    ap.add_argument('--iters', type=int, default=60)
    ap.add_argument('--out', required=True)
    ap.add_argument('--cache_dir', default=None, help='timing compile only; the PERF_COUNT compile never uses cache')
    ap.add_argument('--no_turbo', action='store_true')
    ap.add_argument('--no_perf', action='store_true')
    ap.add_argument('--timing_valid', default='unknown')
    a = ap.parse_args()
    import openvino as ov
    core = ov.Core()
    cfg, info = compile_config(core, a.device, turbo=not a.no_turbo, cache_dir=a.cache_dir)
    out = dict(ov=ov.__version__, devices=device_names(core), args=vars(a), turbo=info,
               compile_config={k: str(v) for k, v in cfg.items()}, timing_valid=a.timing_valid, L={})
    for L in a.L:
        r = run(core, a.ir_dir, a.device, L, a.iters, cfg, perf=False)
        if not a.no_perf:
            pcfg = {k: v for k, v in cfg.items() if k != 'CACHE_DIR'}
            try:
                r['perf'] = run(core, a.ir_dir, a.device, L, a.iters, pcfg, perf=True)
            except Exception as e:                       # noqa: BLE001
                r['perf'] = dict(error=repr(e)[:300])
        out['L'][str(L)] = r
        print(f'[prof] L={L}', json.dumps({k: v for k, v in r.items() if k != 'perf'}))
        if 'perf' in r and 'perf_by_type' in r['perf']:
            print('[prof] by type', json.dumps(r['perf']['perf_by_type'][:12]))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, 'w', encoding='utf-8') as fh:
        json.dump(out, fh, indent=1)
    print('wrote', a.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
