"""LIV-011 (d): why is the Talker cond prefill p95 388 ms in the LIV-010 paced arm (component_parity: 74 ms)?

    python -m bench.talker_prefill_diag --ir_dir ir\\talker_int8_m1024 --device GPU.0 --lens dyn \
        [--cond_len 17] [--positions 1 256 512 900 1000 1007 1008 1015 1100] [--gaps_ms 0 40 200] [--reps 5] \
        --out results\\liv011_talker_prefill_diag.json --timing_valid true

Two hypotheses, measured separately (Talker alone, synthetic inputs, same graph / ring / pin_sos as the workers):
  A. ring wrap: upstream TalkerDecodeGraph.prefill (mirrored by OVTalkerDecodeGraph) splits a prefill that does not
     fit before max_len into `room` tokens + single steps -> up to cond_len x step.  The concurrency talker worker
     never resets, so after ~max_len tokens every prefill wraps.  `by_position`: prefill_ms and graph pieces per
     prefill at each start position (positions >= max_len - cond_len + 1 wrap).
  B. idle gaps: paced = one step per 40 ms, the GPU idles in between (clock / power state).  `by_gap`: step_ms and a
     fresh (non-wrapping) prefill_ms after N steps spaced by gap_ms.
Also `fresh_vs_wrap`: summary of A, and `verdict` (which one explains a p95 of several hundred ms).
Hold MACHINE_LOCK (timing).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UPSTREAM = os.path.join(ROOT, 'third_party', 'LIVoice-Simul')
for _p in (ROOT, UPSTREAM):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from runtime.devices import compile_config, device_names  # noqa: E402


def stats(ts):
    a = np.asarray(ts, dtype=np.float64) * 1000
    if not len(a):
        return dict(n=0)
    return dict(p50=round(float(np.percentile(a, 50)), 2), p95=round(float(np.percentile(a, 95)), 2),
                max=round(float(a.max()), 2), n=int(len(a)))


class Diag:
    def __init__(self, ir, comp, seed=0):
        from runtime.ov_talker import OVTalkerDecodeGraph
        self.g = OVTalkerDecodeGraph(compiled=comp, ring=True, pin_sos=True, on_nan='raise')
        self.meta = comp['meta']
        self.M = int(self.meta['max_len'])
        self.D = int(self.meta['hidden_size'])
        self.emb = np.load(os.path.join(ir, 'speech_embedding.npy')).astype(np.float32)
        self.n_speech = int(self.meta['speech_token_size'])
        self.rng = np.random.default_rng(seed)
        self.chunk = int(self.meta.get('dyn_len') or 16)

    def restart(self, pos):
        """Reset, SOS, then advance to `pos` with prefill pieces of <= chunk tokens (fast, never wraps)."""
        g = self.g
        g.reset()
        g.prefill(torch.from_numpy(self.emb[[int(self.meta['sos_token'])]][None]))
        while g.pos < pos:
            n = min(self.chunk, pos - g.pos, self.M - g.pos)
            if n <= 0:
                break
            g.prefill(torch.from_numpy(self.rng.standard_normal((1, n, self.D)).astype(np.float32) * 0.1))

    def prefill(self, n):
        k0 = sum(self.g.stats['steps'].values())
        x = torch.from_numpy(self.rng.standard_normal((1, n, self.D)).astype(np.float32))
        a = time.perf_counter()
        self.g.prefill(x)
        return time.perf_counter() - a, sum(self.g.stats['steps'].values()) - k0

    def step(self):
        x = torch.from_numpy(self.emb[self.rng.integers(0, self.n_speech)][None, None])
        a = time.perf_counter()
        self.g.step(x)
        return time.perf_counter() - a


def run(ir, comp, cond_len=17, positions=None, gaps_ms=(0, 40, 200), reps=5, gap_steps=12):
    d = Diag(ir, comp)
    M = d.M
    positions = positions or [1, 256, 512, M - 124, M - cond_len - 7, M - cond_len, M - cond_len + 1,
                              M - cond_len + 8, M + 76]
    res = dict(max_len=M, cond_len=cond_len, wrap_from_pos=M - cond_len + 1, by_position={}, by_gap={})
    d.restart(1)
    d.prefill(cond_len)                                      # warm-up
    d.step()
    for p in positions:
        ts, pieces = [], []
        for _ in range(reps):
            if p <= M:
                d.restart(p)
            else:                                            # beyond max_len: fill, then single steps past the end
                d.restart(M - 1)
                while d.g.pos < p:
                    d.step()
            dt, k = d.prefill(cond_len)
            ts.append(dt)
            pieces.append(k)
        res['by_position'][str(p)] = dict(prefill_ms=stats(ts), pieces=int(np.median(pieces)),
                                          wraps=p + cond_len > M)
        print('[pos]', p, json.dumps(res['by_position'][str(p)]), flush=True)
    for gap in gaps_ms:
        st, pf = [], []
        for _ in range(reps):
            d.restart(64)
            for _ in range(gap_steps):
                st.append(d.step())
                if gap:
                    time.sleep(gap / 1000)
            pf.append(d.prefill(cond_len)[0])
        res['by_gap'][str(gap)] = dict(step_ms=stats(st), prefill_fresh_ms=stats(pf))
        print('[gap]', gap, json.dumps(res['by_gap'][str(gap)]), flush=True)
    fresh = [v['prefill_ms']['p50'] for v in res['by_position'].values() if not v['wraps']]
    wrap = [v['prefill_ms']['p50'] for v in res['by_position'].values() if v['wraps']]
    res['fresh_vs_wrap'] = dict(fresh_p50_mean=round(float(np.mean(fresh)), 2) if fresh else None,
                                wrap_p50_mean=round(float(np.mean(wrap)), 2) if wrap else None)
    g0 = res['by_gap'].get(str(gaps_ms[0]), {}).get('prefill_fresh_ms', {}).get('p50')
    gl = res['by_gap'].get(str(gaps_ms[-1]), {}).get('prefill_fresh_ms', {}).get('p50')
    fw = res['fresh_vs_wrap']
    res['verdict'] = dict(
        wrap_factor=round(fw['wrap_p50_mean'] / fw['fresh_p50_mean'], 2) if fresh and wrap else None,
        gap_factor=round(gl / g0, 2) if g0 and gl else None,
        note='wrap_factor >> 1: the ring-wrap split (single steps) explains the slow prefills; gap_factor >> 1: '
             'idle gaps between paced steps slow the next prefill (GPU clock / power state)')
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--ir_dir', required=True)
    ap.add_argument('--device', default='GPU.0')
    ap.add_argument('--lens', nargs='+', default=['dyn'])
    ap.add_argument('--cond_len', type=int, default=17)
    ap.add_argument('--positions', type=int, nargs='*', default=None)
    ap.add_argument('--gaps_ms', type=float, nargs='*', default=[0, 40, 200])
    ap.add_argument('--gap_steps', type=int, default=12)
    ap.add_argument('--reps', type=int, default=5)
    ap.add_argument('--no_turbo', action='store_true')
    ap.add_argument('--timing_valid', default='unknown')
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    import openvino as ov
    from runtime.ov_talker import compile_talker
    core = ov.Core()
    cfg, _ = compile_config(core, a.device, turbo=not a.no_turbo)
    lens = [x if x == 'dyn' else int(x) for x in a.lens]
    t0 = time.perf_counter()
    comp = compile_talker(a.ir_dir, a.device, lens=lens, config=cfg, core=core)
    out = dict(ov=ov.__version__, devices=device_names(core), args=vars(a), timing_valid=a.timing_valid,
               compile_sec=round(time.perf_counter() - t0, 2))
    out.update(run(a.ir_dir, comp, a.cond_len, a.positions, a.gaps_ms, a.reps, a.gap_steps))
    print(json.dumps(dict(fresh_vs_wrap=out['fresh_vs_wrap'], verdict=out['verdict'])))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=1, default=str)
    print('wrote', a.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
