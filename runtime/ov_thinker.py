"""OVStaticThinker: drop-in replacement of upstream `Qwen3_5StaticRunner` on OpenVINO (LIV-003).

Interface used by upstream (ThinkerRunner / DualStatic): reset(), __call__(x[1,n,D]) -> hidden[1,n,D],
attributes pos / max_len / ring, plus prepare() / ensure_graphs() as no-op-compatible hooks.

IR layout written by export/export_thinker.py:
    <ir_dir>/thinker_meta.json
    <ir_dir>/thinker_L{L}.xml/.bin     for each static length L
    <ir_dir>/lm_head.xml/.bin          [1,D] -> [1,V]
"""
import json
import logging
import os
import time

import numpy as np
import torch

from .state_bank import SlotBank, StateBank

log = logging.getLogger('livoice_ov.thinker')


def _ov():
    import openvino as ov
    return ov


def _port_name(port, wanted):
    """Compiled models may attach several tensor names to one port (e.g. 'k_embed.1' + 'new_k.1');
    pick the one from our contract."""
    names = port.get_names()
    for n in wanted:
        if n in names:
            return n
    raise KeyError(f'port {sorted(names)} has none of the expected names')


def compile_thinker(ir_dir, device='NPU', lens=None, config=None, core=None, cache_dir=None):
    """Compile every static length once; the dict is shared by all OVStaticThinker instances."""
    ov = _ov()
    core = core or ov.Core()
    with open(os.path.join(ir_dir, 'thinker_meta.json'), encoding='utf-8') as f:
        meta = json.load(f)
    lens = tuple(lens or meta['lens'])
    cfg = dict(config or {})
    if cache_dir:
        cfg.setdefault('CACHE_DIR', cache_dir)
    compiled = {'meta': meta, 'models': {}, 'compile_sec': {}}
    for L in lens:
        t0 = time.perf_counter()
        compiled['models'][L] = core.compile_model(os.path.join(ir_dir, f'thinker_L{L}.xml'), device, cfg)
        compiled['compile_sec'][L] = round(time.perf_counter() - t0, 2)
        log.info('thinker L=%d compiled on %s in %.1fs', L, device, compiled['compile_sec'][L])
    return compiled


class OVStaticThinker:
    def __init__(self, ir_dir=None, device='NPU', max_len=None, lens=None, ring=True, core=None,
                 compiled=None, config=None, pad_min=4):
        """pad_min: a remainder r (0<r<Lmax) runs as one end-padded Lmax step if r >= pad_min,
        otherwise as r single-token steps. Set pad_min > Lmax to disable padding."""
        self.compiled = compiled or compile_thinker(ir_dir, device, lens, config, core)
        self.meta = self.compiled['meta']
        if max_len is not None and int(max_len) != int(self.meta['max_len']):
            raise ValueError(f'IR was exported for max_len={self.meta["max_len"]}, asked {max_len}')
        self.max_len = int(self.meta['max_len'])
        self.ring = bool(ring)
        self.lens = sorted(self.compiled['models'])
        self.graph_lens = tuple(self.lens)
        self.pad_min = int(pad_min)
        self.requests = {L: m.create_infer_request() for L, m in self.compiled['models'].items()}
        m0 = self.compiled['models'][self.lens[0]]
        types = {_port_name(p, self.meta['input_names']): p.get_element_type().to_dtype() for p in m0.inputs}
        self.out_ports = {L: [(_port_name(p, self.meta['output_names']), p) for p in m.outputs]
                          for L, m in self.compiled['models'].items()}
        kv_dt = types.get(f'past_k.{self.meta["full_idx"][0]}', np.float32) if self.meta['full_idx'] else np.float32
        cv_dt = types.get(f'conv.{self.meta["lin_idx"][0]}', np.float32) if self.meta['lin_idx'] else np.float32
        self.x_dtype = types.get('x', np.float32)
        self.bank = StateBank(self.meta, kv_dtype=kv_dt, conv_dtype=cv_dt, ring=self.ring)
        self.stats = dict(steps={L: 0 for L in self.lens}, sec={L: 0.0 for L in self.lens}, padded=0)

    # ---- upstream-compatible API --------------------------------------------
    @property
    def pos(self):
        return self.bank.pos

    def reset(self):
        self.bank.reset()

    def prepare(self):
        pass

    def ensure_graphs(self, lens):
        missing = [int(n) for n in lens if int(n) not in self.lens]
        if missing:
            log.info('lengths %s have no graph; they will be decomposed into %s', missing, self.lens)

    @torch.inference_mode()
    def __call__(self, x):
        x = x.detach().to(torch.float32).cpu().numpy()
        n = x.shape[1]
        outs, i = [], 0
        Lmax = self.lens[-1]
        while i < n:
            rest = n - i
            if rest >= Lmax or rest in self.requests:
                L = nv = min(rest, Lmax)
            elif rest >= self.pad_min:
                L, nv = Lmax, rest                      # one end-padded step instead of many small ones
                self.stats['padded'] += 1
            else:
                L = nv = max(l for l in self.lens if l <= rest)   # requires 1 in lens
            outs.append(self._step(x[:, i:i + nv], L, nv))
            i += nv
        return torch.from_numpy(np.concatenate(outs, axis=1))

    # ---- one static step ------------------------------------------------------
    def _step(self, xs, L, nv):
        if nv < L:
            xs = np.concatenate([xs, np.zeros((1, L - nv, xs.shape[2]), dtype=xs.dtype)], axis=1)
        feeds = self.bank.step_inputs(L, nv)
        feeds['x'] = xs.astype(self.x_dtype, copy=False)
        feeds.update(self.bank.state_inputs())
        req = self.requests[L]
        t0 = time.perf_counter()
        req.infer(feeds)
        self.stats['sec'][L] += time.perf_counter() - t0
        self.stats['steps'][L] += 1
        outs = {n: req.get_tensor(p).data for n, p in self.out_ports[L]}
        self.bank.commit(outs, nv)
        return np.array(outs['hidden'][:, :nv], dtype=np.float32)


class OVStatefulThinker(OVStaticThinker):
    """Same API as OVStaticThinker for IRs exported with --stateful (LIV-005): KV / conv / recurrent states are
    ReadValue/Assign variables inside each compiled graph, so nothing big crosses the host boundary per step.
    The L=1 and L=Lmax graphs have separate variables: when the step length changes, the states are handed
    over once (query_state -> set_state), i.e. about twice per chunk instead of on every step."""

    def __init__(self, ir_dir=None, device='NPU', max_len=None, lens=None, ring=True, core=None,
                 compiled=None, config=None, pad_min=4):
        self.compiled = compiled or compile_thinker(ir_dir, device, lens, config, core)
        self.meta = self.compiled['meta']
        if self.meta.get('kv_mode') != 'stateful':
            raise ValueError('IR is not stateful; use OVStaticThinker')
        if max_len is not None and int(max_len) != int(self.meta['max_len']):
            raise ValueError(f'IR was exported for max_len={self.meta["max_len"]}, asked {max_len}')
        self.max_len = int(self.meta['max_len'])
        self.ring = bool(ring)
        self.lens = sorted(self.compiled['models'])
        self.graph_lens = tuple(self.lens)
        self.pad_min = int(pad_min)
        self.requests = {L: m.create_infer_request() for L, m in self.compiled['models'].items()}
        m0 = self.compiled['models'][self.lens[0]]
        self.x_dtype = next((p.get_element_type().to_dtype() for p in m0.inputs if 'x' in p.get_names()),
                            np.float32)
        self.out_ports = {L: [(_port_name(p, self.meta['output_names']), p) for p in m.outputs]
                          for L, m in self.compiled['models'].items()}
        self.bank = SlotBank(self.meta, ring=self.ring)
        self.active = None
        self.stats = dict(steps={L: 0 for L in self.lens}, sec={L: 0.0 for L in self.lens}, padded=0,
                          handoffs=0, handoff_sec=0.0)
        self.reset()

    def reset(self):
        self.bank.reset()
        for r in self.requests.values():
            r.reset_state()
        self.active = None

    def _handoff(self, L):
        if self.active is None or self.active == L:
            self.active = L
            return
        t0 = time.perf_counter()
        src = {s.name: s for s in self.requests[self.active].query_state()}
        for s in self.requests[L].query_state():
            s.state = src[s.name].state
        self.stats['handoffs'] += 1
        self.stats['handoff_sec'] += time.perf_counter() - t0
        self.active = L

    def _step(self, xs, L, nv):
        if nv < L:
            xs = np.concatenate([xs, np.zeros((1, L - nv, xs.shape[2]), dtype=xs.dtype)], axis=1)
        feeds = self.bank.step_inputs(L, nv)
        feeds['x'] = xs.astype(self.x_dtype, copy=False)
        self._handoff(L)
        req = self.requests[L]
        t0 = time.perf_counter()
        req.infer(feeds)
        self.stats['sec'][L] += time.perf_counter() - t0
        self.stats['steps'][L] += 1
        h = np.array(req.get_tensor(dict(self.out_ports[L])['hidden']).data[:, :nv], dtype=np.float32)
        self.bank.commit(None, nv)
        return h


def make_thinker(compiled, pad_min=4, **kw):
    """OVStatefulThinker for --stateful IRs, else OVStaticThinker."""
    cls = OVStatefulThinker if compiled['meta'].get('kv_mode') == 'stateful' else OVStaticThinker
    return cls(compiled=compiled, pad_min=pad_min, **kw)


class OVLmHead:
    def __init__(self, ir_dir=None, device='NPU', core=None, compiled=None, config=None):
        ov = _ov()
        core = core or ov.Core()
        self.compiled = compiled or core.compile_model(os.path.join(ir_dir, 'lm_head.xml'), device, config or {})
        self.req = self.compiled.create_infer_request()
        self.in_dtype = self.compiled.inputs[0].get_element_type().to_dtype()

    @torch.inference_mode()
    def __call__(self, hidden):
        """hidden [D] or [1,D] -> logits [V] or [1,V] (torch float32), like upstream lm_head(h[:, -1])."""
        squeeze = hidden.dim() == 1
        h = hidden.reshape(1, -1).detach().to(torch.float32).cpu().numpy().astype(self.in_dtype, copy=False)
        self.req.infer({0: h})
        out = torch.from_numpy(np.array(self.req.get_output_tensor(0).data, dtype=np.float32))
        return out[0] if squeeze else out
