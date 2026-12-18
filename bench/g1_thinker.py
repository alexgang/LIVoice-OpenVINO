"""LIV-003 G1 gate: Thinker speed on the target device + accuracy vs CPU golden.

    python -m bench.g1_thinker --ir_dir ir/thinker/int4 --device NPU --golden results/liv002_golden \
        --out results/liv003_g1_npu_int4.json [--no_turbo] [--cache_dir ir/cache] [--timing_valid true|false]

Speed (needs MACHINE_LOCK held by the caller; pass --timing_valid accordingly):
  * L=1 step, L=10 step, lm_head latency (median / p95 over many steps), across positions that wrap the
    2048-slot ring, plus compile time and process RSS.
  * chunk estimate = t(L10) + (n1 + 1) * (t(L1) + t(lm_head)) with n1 from the golden profile (p50 / p95)
    (kept for continuity as chunk_ms_p95_legacy: it under-counts, real chunk forwards are L=21..26).
  * LIV-003a replay estimate (the gate): every golden decision step (L, n1) is costed with the measured
    per-graph latencies, decomposing L exactly like OVStaticThinker (Lmax steps + one end-padded step or
    single steps), + one lm_head per forward.  G1 PASS if the p95 over steps (p95 latencies) < 1400 ms.
Accuracy (if --golden): replay every recorded thinker forward (same order, resets at attempt starts),
  hidden cosine per call, lm_head top-1 agreement vs golden top-1 and top-1-in-golden-top-5.
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from runtime.devices import compile_config, device_names  # noqa: E402
from runtime.ov_thinker import OVLmHead, OVStaticThinker, compile_thinker, make_thinker  # noqa: F401  # noqa: E402

G1_LIMIT_MS = 1400.0


def rss_mb():
    try:
        import psutil
        return round(psutil.Process().memory_info().rss / 2**20, 1)
    except Exception:                                    # noqa: BLE001
        return None


def pct(a, q):
    return round(float(np.percentile(a, q)) * 1000, 2) if len(a) else None


def speed(th, lm, D, rounds, n1, seed=0):
    rng = np.random.default_rng(seed)
    t1, t10, tlm = [], [], []
    th.reset()
    th(torch.from_numpy(rng.standard_normal((1, 64, D)).astype(np.float32) * 0.1))   # prompt-like prefill
    for _ in range(rounds):
        x10 = torch.from_numpy(rng.standard_normal((1, 10, D)).astype(np.float32) * 0.1)
        t0 = time.perf_counter()
        h = th(x10)
        t10.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        lm(h[0, -1])
        tlm.append(time.perf_counter() - t0)
        for _ in range(n1):
            x1 = torch.from_numpy(rng.standard_normal((1, 1, D)).astype(np.float32) * 0.1)
            t0 = time.perf_counter()
            h = th(x1)
            t1.append(time.perf_counter() - t0)
            t0 = time.perf_counter()
            lm(h[0, -1])
            tlm.append(time.perf_counter() - t0)
    return dict(L1_ms=dict(p50=pct(t1, 50), p95=pct(t1, 95), n=len(t1)),
                L10_ms=dict(p50=pct(t10, 50), p95=pct(t10, 95), n=len(t10)),
                lm_head_ms=dict(p50=pct(tlm, 50), p95=pct(tlm, 95), n=len(tlm)),
                final_pos=th.pos, wrapped=th.pos > th.max_len)


def decompose(L, lens, pad_min):
    """Graph lengths OVStaticThinker.__call__ runs for an L-token forward (same rule, no inference)."""
    lens = sorted(lens)
    Lmax, out, i = lens[-1], [], 0
    while i < L:
        rest = L - i
        if rest >= Lmax or rest in lens:
            g = nv = min(rest, Lmax)
        elif rest >= pad_min:
            g, nv = Lmax, rest
        else:
            g = nv = max(l for l in lens if l <= rest)
        out.append(g)
        i += nv
    return out


def replay_estimate(steps, t_graph, t_lm, lens, pad_min):
    """steps: [{'L','n1'}]; t_graph: {L: sec}; returns per-step chunk ms list."""
    res = []
    for s in steps:
        ms = sum(t_graph[g] for g in decompose(int(s['L']), lens, pad_min)) + t_lm
        ms += int(s['n1']) * (t_graph[1] + t_lm)
        res.append(ms)
    return res


def resets_for(z, n, prof_item=None):
    """LIV-003a: goldens recorded before the LIV-002 _cache_len fix mark EVERY forward as a reset, which made the
    replay drop all context (cos ~0.1-0.2 even on CPU FP16).  If resets cover every call, use the reprofiled
    resets (each item starts with an empty cache and keeps it) instead.  Returns (set, source)."""
    rec = [int(r) for r in z['resets']]
    if n > 1 and len(rec) >= n:
        if prof_item is not None and prof_item.get('resets') is not None and len(prof_item['resets']) < n:
            return set(int(r) for r in prof_item['resets']), 'g1_profile'
        return {0}, 'first_call'
    return set(rec), 'npz'


def accuracy(th, lm, golden_dir, prof_items=None):
    rep = {}
    for f in sorted(glob.glob(os.path.join(golden_dir, 'thinker_*.npz'))):
        tag = os.path.basename(f)[len('thinker_'):-4]
        z = np.load(f)
        n = len([k for k in z.files if k.startswith('x_')])
        resets, rsrc = resets_for(z, n, (prof_items or {}).get(tag))
        lmf = os.path.join(golden_dir, f'lmhead_{tag}.npz')
        gl = np.load(lmf) if os.path.exists(lmf) else None
        cos, top1, top5 = [], [], []
        for i in range(n):
            if i in resets:
                th.reset()
            x, h_ref = z[f'x_{i:04d}'], z[f'h_{i:04d}']
            h = th(torch.from_numpy(x)).numpy()
            a, b = h.reshape(-1, h.shape[-1]), h_ref.reshape(-1, h_ref.shape[-1])
            c = (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-9)
            cos.append(float(c.min()))
            if gl is not None and i < len(gl['idx']):
                pred = int(lm(torch.from_numpy(h[0, -1])).argmax())
                top1.append(pred == int(gl['idx'][i][0]))
                top5.append(pred in set(int(v) for v in gl['idx'][i][:5]))
        rep[tag] = dict(calls=n, resets=len(resets), resets_source=rsrc, cos_min=round(min(cos), 5) if cos else None,
                        cos_p01=round(float(np.percentile(cos, 1)), 5) if cos else None,
                        cos_mean=round(float(np.mean(cos)), 5) if cos else None,
                        top1_agree=round(float(np.mean(top1)), 4) if top1 else None,
                        top1_in_top5=round(float(np.mean(top5)), 4) if top5 else None)
        print(f'[acc] {tag}: {rep[tag]}')
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ir_dir', required=True)
    ap.add_argument('--device', default='NPU')
    ap.add_argument('--lm_device', default=None, help='default = same as --device')
    ap.add_argument('--golden', default=None)
    ap.add_argument('--out', required=True)
    ap.add_argument('--rounds', type=int, default=80, help='chunk-like rounds (each: 1xL10 + n1xL1)')
    ap.add_argument('--n1', type=int, default=None, help='L1 steps per round; default golden p95 or 30')
    ap.add_argument('--no_turbo', action='store_true')
    ap.add_argument('--cache_dir', default=None)
    ap.add_argument('--pad_min', type=int, default=4)
    ap.add_argument('--timing_valid', default='unknown')
    ap.add_argument('--skip_speed', action='store_true')
    a = ap.parse_args()

    import openvino as ov
    core = ov.Core()
    res = dict(ov=ov.__version__, devices=device_names(core), args=vars(a), rss_start_mb=rss_mb())
    cfg, info = compile_config(core, a.device, turbo=not a.no_turbo, cache_dir=a.cache_dir)
    res['compile_config'] = {k: str(v) for k, v in cfg.items()}
    res.update(info)
    t0 = time.perf_counter()
    comp = compile_thinker(a.ir_dir, a.device, config=cfg, core=core)
    lm_dev = a.lm_device or a.device
    lm_cfg, _ = compile_config(core, lm_dev, turbo=not a.no_turbo, cache_dir=a.cache_dir)
    lm = OVLmHead(a.ir_dir, lm_dev, core=core, config=lm_cfg)
    res['compile_sec'] = dict(comp['compile_sec'], total=round(time.perf_counter() - t0, 2))
    res['rss_after_compile_mb'] = rss_mb()
    th = make_thinker(comp, pad_min=a.pad_min)
    D = int(comp['meta']['hidden_size'])
    res['meta'] = {k: v for k, v in comp['meta'].items() if k not in ('inv_freq', 'input_names', 'output_names')}

    prof, prof_items = None, {}
    if a.golden and os.path.exists(os.path.join(a.golden, 'g1_profile.json')):
        with open(os.path.join(a.golden, 'g1_profile.json'), encoding='utf-8') as f:
            pj = json.load(f)
        prof = pj['n1_per_step']
        prof_items = {it['id']: it for it in pj.get('items', [])}
    n1 = a.n1 or (int(np.ceil(prof['p95'])) if prof else 30)
    if not a.skip_speed:
        sp = speed(th, lm, D, a.rounds, n1)
        res['speed'] = sp
        t10, t1, tl = sp['L10_ms']['p50'], sp['L1_ms']['p50'], sp['lm_head_ms']['p50']
        t10p, t1p, tlp = sp['L10_ms']['p95'], sp['L1_ms']['p95'], sp['lm_head_ms']['p95']
        n1_p50 = prof['p50'] if prof else n1
        est = dict(n1_p50=n1_p50, n1_p95=n1,
                   chunk_ms_typical_legacy=round(t10 + (n1_p50 + 1) * (t1 + tl), 1),
                   chunk_ms_p95_legacy=round(t10p + (n1 + 1) * (t1p + tlp), 1),
                   tok_per_s=round(1000.0 / (t1 + tl), 1) if t1 else None)
        est['G1_legacy'] = 'PASS' if est['chunk_ms_p95_legacy'] < G1_LIMIT_MS else 'FAIL'
        steps = [s for it in prof_items.values() for s in it.get('steps', [])]
        if steps:
            Lmax = max(th.lens)
            g50 = {1: t1, Lmax: t10}
            g95 = {1: t1p, Lmax: t10p}
            r50 = replay_estimate(steps, g50, tl, [1, Lmax], th.pad_min)
            r95 = replay_estimate(steps, g95, tlp, [1, Lmax], th.pad_min)
            est.update(replay_steps=len(steps),
                       chunk_ms_replay_p50=round(float(np.percentile(r50, 50)), 1),
                       chunk_ms_replay_p95=round(float(np.percentile(r95, 95)), 1),
                       chunk_ms_replay_max=round(float(max(r95)), 1))
            est['G1'] = 'PASS' if est['chunk_ms_replay_p95'] < G1_LIMIT_MS else 'FAIL'
            est['gate'] = 'replay'
        else:
            est['G1'], est['gate'] = est['G1_legacy'], 'legacy'
        res['g1_estimate'] = est
        print('[speed]', json.dumps(sp))
        print('[G1]', json.dumps(est))
    res['rss_peak_mb'] = rss_mb()
    if a.golden:
        res['accuracy'] = accuracy(th, lm, a.golden, prof_items)
    res['timing_valid'] = a.timing_valid
    res['thinker_stats'] = {k: (v if k != 'sec' else {L: round(s, 3) for L, s in v.items()})
                            for k, v in th.stats.items()}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=1, default=str)
    print('wrote', a.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
