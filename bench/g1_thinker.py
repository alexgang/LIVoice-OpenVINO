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
  * LIV-007: stateful thinkers hand their state over whenever the graph length changes (L10 <-> L1, ~2 per
    chunk).  That time is now measured separately (speed.handoff_ms), removed from the L1/L10 samples, and the
    replay adds handoff p50/p95 once per graph switch of each step (replay_handoffs_per_step).  The LIV-003a..006
    numbers (handoff inside the L1 p95, multiplied by n1) stay as *_legacy fields.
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


def _handoff_sec(th):
    return float(getattr(th, 'stats', {}).get('handoff_sec', 0.0))


def speed(th, lm, D, rounds, n1, seed=0):
    """LIV-007: the state handoff of stateful thinkers (L10 <-> L1 graph switch, inside th(x)) is timed separately
    and removed from the L1/L10 samples (L1_ms / L10_ms); the raw samples are kept as L1_ms_legacy /
    L10_ms_legacy (LIV-003..006 numbers, handoff included)."""
    rng = np.random.default_rng(seed)
    t1, t10, tlm, t1_raw, t10_raw, tho = [], [], [], [], [], []

    def call(x, clean, raw):
        h0 = _handoff_sec(th)
        t0 = time.perf_counter()
        h = th(x)
        dt = time.perf_counter() - t0
        dh = _handoff_sec(th) - h0
        raw.append(dt)
        clean.append(dt - dh)
        if dh > 0:
            tho.append(dh)
        return h

    th.reset()
    th(torch.from_numpy(rng.standard_normal((1, 64, D)).astype(np.float32) * 0.1))   # prompt-like prefill
    for _ in range(rounds):
        x10 = torch.from_numpy(rng.standard_normal((1, 10, D)).astype(np.float32) * 0.1)
        h = call(x10, t10, t10_raw)
        t0 = time.perf_counter()
        lm(h[0, -1])
        tlm.append(time.perf_counter() - t0)
        for _ in range(n1):
            x1 = torch.from_numpy(rng.standard_normal((1, 1, D)).astype(np.float32) * 0.1)
            h = call(x1, t1, t1_raw)
            t0 = time.perf_counter()
            lm(h[0, -1])
            tlm.append(time.perf_counter() - t0)
    return dict(L1_ms=dict(p50=pct(t1, 50), p95=pct(t1, 95), n=len(t1)),
                L10_ms=dict(p50=pct(t10, 50), p95=pct(t10, 95), n=len(t10)),
                lm_head_ms=dict(p50=pct(tlm, 50), p95=pct(tlm, 95), n=len(tlm)),
                handoff_ms=dict(p50=pct(tho, 50), p95=pct(tho, 95), n=len(tho),
                                per_round=round(len(tho) / max(1, rounds), 2)),
                L1_ms_legacy=dict(p50=pct(t1_raw, 50), p95=pct(t1_raw, 95), n=len(t1_raw)),
                L10_ms_legacy=dict(p50=pct(t10_raw, 50), p95=pct(t10_raw, 95), n=len(t10_raw)),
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


def step_graphs(s, lens, pad_min):
    """Graph lengths run for one golden decision step: its L-token forward, then n1 single-token forwards."""
    return decompose(int(s['L']), lens, pad_min) + [1] * int(s['n1'])


def count_handoffs(steps, lens, pad_min):
    """Graph switches per step (stateful thinkers hand the state over on every switch), including the switch from
    the previous step's last graph.  Steps are taken in order (one item after another)."""
    out, prev = [], None
    for s in steps:
        g = step_graphs(s, lens, pad_min)
        n = sum(1 for a, b in zip(g, g[1:]) if a != b) + (1 if prev is not None and g[0] != prev else 0)
        out.append(n)
        prev = g[-1]
    return out


def replay_estimate(steps, t_graph, t_lm, lens, pad_min, t_handoff=0.0):
    """steps: [{'L','n1'}]; t_graph: {L: sec}; returns per-step chunk ms list.
    t_handoff (LIV-007): cost of one state handoff, added once per graph switch (count_handoffs)."""
    res = []
    hand = count_handoffs(steps, lens, pad_min) if t_handoff else [0] * len(steps)
    for s, nh in zip(steps, hand):
        ms = sum(t_graph[g] for g in decompose(int(s['L']), lens, pad_min)) + t_lm
        ms += int(s['n1']) * (t_graph[1] + t_lm)
        ms += nh * t_handoff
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


def scale_steps_for_chunk(steps, src_chunk_ms, dst_chunk_ms):
    """Synthetically scale recorded golden decision steps from src_chunk_ms to dst_chunk_ms (LIV-015).

    Each +640 ms chunk adds 8 adapter frames (640 / 80 = 8 -> L += 8) and scales decode tokens by dst/src.
    Returns (scaled_steps, synthetic_flag, note_or_None).
    """
    src, dst = float(src_chunk_ms), float(dst_chunk_ms)
    if int(round(src)) == int(round(dst)):
        return steps, False, None
    delta_L = int(round((dst - src) / 80.0))
    scale = dst / src
    scaled = [dict(L=max(1, int(s['L']) + delta_L), n1=max(0, int(round(int(s['n1']) * scale)))) for s in steps]
    note = (f'SYNTHETIC estimate from {src:g} ms golden -> {dst:g} ms chunk '
            f'(L {delta_L:+d}, n1 x {scale:.3f}); re-record with bench.golden --chunk_ms {int(round(dst))} for real values')
    return scaled, True, note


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
    # LIV-015
    ap.add_argument('--chunk_ms', type=float, default=1920.0,
                    help='target chunk duration in ms (scales G1 limit and synthetically scales mismatched golden)')
    ap.add_argument('--mem_period', type=float, default=0.2, help='system available-memory sampling period (s)')
    a = ap.parse_args()

    from bench.memwatch import MemWatch, apply as judge_timing
    watch = MemWatch(period=a.mem_period).start('run')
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

    prof, prof_items, golden_chunk_ms = None, {}, 1920.0
    if a.golden and os.path.exists(os.path.join(a.golden, 'g1_profile.json')):
        with open(os.path.join(a.golden, 'g1_profile.json'), encoding='utf-8') as f:
            pj = json.load(f)
        prof = pj['n1_per_step']
        prof_items = {it['id']: it for it in pj.get('items', [])}
        golden_chunk_ms = float(pj.get('chunk_ms') or 1920.0)
    limit_ms = round(G1_LIMIT_MS * float(a.chunk_ms) / 1920.0, 1)
    scale = float(a.chunk_ms) / golden_chunk_ms if golden_chunk_ms else 1.0
    synthetic = int(round(golden_chunk_ms)) != int(round(a.chunk_ms))
    n1 = a.n1 or (int(np.ceil(prof['p95'] * scale)) if prof else int(np.ceil(30 * scale)))
    if not a.skip_speed:
        watch.begin('timed')
        try:
            sp = speed(th, lm, D, a.rounds, n1)
        finally:
            watch.end('timed')
        res['speed'] = sp
        t10, t1, tl = sp['L10_ms']['p50'], sp['L1_ms']['p50'], sp['lm_head_ms']['p50']
        t10p, t1p, tlp = sp['L10_ms']['p95'], sp['L1_ms']['p95'], sp['lm_head_ms']['p95']
        r10, r1 = sp['L10_ms_legacy']['p50'], sp['L1_ms_legacy']['p50']
        r10p, r1p = sp['L10_ms_legacy']['p95'], sp['L1_ms_legacy']['p95']
        ho, hop = sp['handoff_ms']['p50'] or 0.0, sp['handoff_ms']['p95'] or 0.0
        n1_p50 = round(prof['p50'] * scale, 2) if prof else n1
        est = dict(chunk_ms=float(a.chunk_ms), g1_limit_ms=limit_ms, golden_chunk_ms=golden_chunk_ms,
                   synthetic_chunk_estimate=synthetic, estimate_note=None,
                   n1_p50=n1_p50, n1_p95=n1,
                   chunk_ms_typical_legacy=round(r10 + (n1_p50 + 1) * (r1 + tl), 1),
                   chunk_ms_p95_legacy=round(r10p + (n1 + 1) * (r1p + tlp), 1),
                   tok_per_s=round(1000.0 / (t1 + tl), 1) if t1 else None,
                   handoff_ms_p50=ho, handoff_ms_p95=hop)
        est['G1_legacy'] = 'PASS' if est['chunk_ms_p95_legacy'] < limit_ms else 'FAIL'
        steps = [s for it in prof_items.values() for s in it.get('steps', [])]
        if steps:
            steps, synth_flag, est_note = scale_steps_for_chunk(steps, golden_chunk_ms, a.chunk_ms)
            est['synthetic_chunk_estimate'] = synth_flag
            est['estimate_note'] = est_note
            Lmax = max(th.lens)
            lens = [1, Lmax]
            r50 = replay_estimate(steps, {1: t1, Lmax: t10}, tl, lens, th.pad_min, ho)
            r95 = replay_estimate(steps, {1: t1p, Lmax: t10p}, tlp, lens, th.pad_min, hop)
            # LIV-003a..006 replay: handoff hidden inside the L1/L10 samples (L1 p95 x n1 over-counts it on GPU)
            l50 = replay_estimate(steps, {1: r1, Lmax: r10}, tl, lens, th.pad_min)
            l95 = replay_estimate(steps, {1: r1p, Lmax: r10p}, tlp, lens, th.pad_min)
            nh = count_handoffs(steps, lens, th.pad_min) if (sp['handoff_ms']['n'] or 0) else [0]
            est.update(replay_steps=len(steps),
                       chunk_ms_replay_p50=round(float(np.percentile(r50, 50)), 1),
                       chunk_ms_replay_p95=round(float(np.percentile(r95, 95)), 1),
                       chunk_ms_replay_max=round(float(max(r95)), 1),
                       replay_handoffs_per_step=round(float(np.mean(nh)), 2),
                       chunk_ms_replay_p50_legacy=round(float(np.percentile(l50, 50)), 1),
                       chunk_ms_replay_p95_legacy=round(float(np.percentile(l95, 95)), 1),
                       chunk_ms_replay_max_legacy=round(float(max(l95)), 1))
            est['G1'] = 'PASS' if est['chunk_ms_replay_p95'] < limit_ms else 'FAIL'
            est['G1_replay_legacy'] = 'PASS' if est['chunk_ms_replay_p95_legacy'] < limit_ms else 'FAIL'
            est['gate'] = 'replay'
        else:
            est['G1'], est['gate'] = est['G1_legacy'], 'legacy'
        res['g1_estimate'] = est
        print('[speed]', json.dumps(sp))
        print('[G1]', json.dumps(est))
    res['rss_peak_mb'] = rss_mb()
    if a.golden:
        res['accuracy'] = accuracy(th, lm, a.golden, prof_items)
    watch.stop()
    judge_timing(res, watch, a.timing_valid)
    res['thinker_stats'] = {k: (v if k != 'sec' else {L: round(s, 3) for L, s in v.items()})
                            for k, v in th.stats.items()}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=1, default=str)
    print('wrote', a.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
