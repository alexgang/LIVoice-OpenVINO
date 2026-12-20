"""LIV-011: locate the first OpenVINO node whose output goes wrong on a device (NaN / Inf / large error / compile or
infer error), against a reference device (default CPU f32) on the same IR and the same inputs.

    python tools\\ov_bisect.py --xml ir\\hift_fp16_v2\\hift_T256.xml --device GPU.0 \
        [--inputs results\\liv011_hift_feeds\\x.npz | --preset hift [--T 256]] [--precision f32|f16] \
        [--config KEY=VALUE ...] [--mode all|bisect|both] [--rel_tol 0.05] --out results\\liv011_bisect_T256.json

Inputs: --inputs npz (keys = input names, e.g. dumped by OVHiFT(dump_feeds=...) / tools/hift_gpu_repro.py
--dump_feeds), or --preset hift (x = smooth log-mel [1,80,T], s_stft = 0.1*randn [1,18,T*120+1]; T from the
static IR or --T), or --preset randn (every input N(0,1) of its static shape / --T for the last dynamic dim).
Dynamic IRs are compiled dynamic (no reshape) so the dynamic-shape kernels are what is tested.

Reference: the same IR on --ref_device (CPU, INFERENCE_PRECISION_HINT f32) with EVERY candidate node added as an
extra output (one compile; CPU results do not depend on what is exposed).
Candidates: nodes in topological order whose first output is floating point (shape subgraphs, Constants,
Parameters and Results are skipped).
A node is bad when its device output has a non-finite value where the reference is finite, or
rel_err = max|dev - ref| / (max|ref| + 1e-6) > --rel_tol, or the truncated model fails to compile / infer.
  --mode all:    one device compile with every candidate exposed as an output -> first bad node in topological order
                 (exposing outputs can change fusions: if nothing is bad here, the bug needs a fused pattern)
  --mode bisect: binary search over k on truncated models (only candidate k as the Result, its whole upstream
                 kept, so fusions upstream of k are as in the real graph): smallest bad k, assuming "bad stays
                 bad downstream" (checked: the final output is evaluated first; the neighbours k-1 / k are
                 re-checked).  Then the bad node alone (its inputs fed with the reference values) is run on the
                 device -> isolated_bad says whether the op itself is broken or only in its graph context.
  --mode both (default): all, then bisect.
Report: final output status, first bad node (index, type, friendly name, input / output shapes, producers),
the reference / device stats of that node, the last good node, timings.  No timing gate (no MACHINE_LOCK).
"""
import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from runtime.devices import parse_kv  # noqa: E402

SKIP_TYPES = {'Parameter', 'Constant', 'Result', 'ShapeOf'}


def _short(e, n=8):
    return '\n'.join(str(e).strip().splitlines()[:n])


def candidates(model):
    """Topologically ordered nodes with a floating-point first output that depend on a Parameter (= what we can
    compare; constant subgraphs such as weight decompression are skipped)."""
    out, live = [], set()
    for op in model.get_ordered_ops():
        name = op.get_friendly_name()
        if op.get_type_name() == 'Parameter':
            live.add(name)
            continue
        if not any(op.input(i).get_source_output().get_node().get_friendly_name() in live
                   for i in range(op.get_input_size())):
            continue
        live.add(name)
        if op.get_type_name() in SKIP_TYPES or op.get_output_size() == 0:
            continue
        if not op.get_output_element_type(0).is_real():
            continue
        out.append(op)
    return out


def make_inputs(model, preset, T=None, npz=None, seed=0):
    rng = np.random.default_rng(seed)
    if npz:
        z = np.load(npz)
        return {k: np.ascontiguousarray(z[k]) for k in z.files}
    feeds = {}
    for p in model.inputs:
        name = p.get_any_name()
        ps = p.get_partial_shape()
        if ps.is_static:
            shape = [int(d) for d in ps.to_shape()]
        else:
            if T is None:
                raise SystemExit(f'input {name} is dynamic ({ps}); give --T or --inputs')
            shape = [int(d.get_length()) if d.is_static else None for d in ps]
            if preset == 'hift' and name == 's_stft':
                shape[-1] = T * 120 + 1
            else:
                shape[-1] = T
            shape = [1 if d is None else d for d in shape]
        if preset == 'hift' and name == 'x':
            from bench.vocoder_parity import smooth_mel
            feeds[name] = smooth_mel(shape[-1], rng, n_mel=shape[1])[None]
        elif preset == 'hift' and name == 's_stft':
            feeds[name] = (rng.standard_normal(shape) * 0.1).astype(np.float32)
        else:
            feeds[name] = rng.standard_normal(shape).astype(np.float32)
    return feeds


def compare(dev, ref, rel_tol):
    dev = np.asarray(dev, np.float64)
    ref = np.asarray(ref, np.float64)
    st = dict(shape=list(ref.shape), ref_finite=bool(np.isfinite(ref).all()),
              dev_nonfinite=int((~np.isfinite(dev)).sum()) if dev.shape == ref.shape else None,
              ref_absmax=float(np.nanmax(np.abs(ref))) if ref.size else 0.0)
    if dev.shape != ref.shape:
        st.update(bad=True, why=f'shape {list(dev.shape)} != {list(ref.shape)}')
        return st
    st['dev_absmax'] = float(np.nanmax(np.abs(np.nan_to_num(dev, nan=0, posinf=0, neginf=0)))) if dev.size else 0.
    fin = np.isfinite(ref)
    if (~np.isfinite(dev) & fin).any():
        st.update(bad=True, why='non-finite on device where the reference is finite')
        return st
    d = np.abs(np.where(fin, dev - ref, 0.0))
    rel = float(d.max() / (np.abs(np.where(fin, ref, 0)).max() + 1e-6)) if d.size else 0.0
    st['rel_err'] = round(rel, 6)
    st['all_zero_dev'] = bool(dev.size and not np.any(dev) and np.any(ref))
    st['bad'] = bool(rel > rel_tol or st['all_zero_dev'])
    if st['bad']:
        st['why'] = 'all-zero on device' if st['all_zero_dev'] else f'rel_err {rel:.4g} > {rel_tol}'
    return st


def node_info(op):
    ins = []
    for i in range(op.get_input_size()):
        src = op.input(i).get_source_output()
        ins.append(dict(shape=str(op.input(i).get_partial_shape()), type=str(op.input(i).get_element_type()),
                        producer=f'{src.get_node().get_type_name()}:{src.get_node().get_friendly_name()}'))
    return dict(type=op.get_type_name(), name=op.get_friendly_name(), inputs=ins,
                output_shape=str(op.get_output_partial_shape(0)), output_type=str(op.get_output_element_type(0)))


class Bisector:
    def __init__(self, core, xml, device, cfg, ref_device, ref_cfg, feeds, rel_tol, log=print):
        import openvino as ov
        self.ov, self.core, self.xml = ov, core, xml
        self.device, self.cfg, self.ref_device, self.ref_cfg = device, cfg, ref_device, ref_cfg
        self.feeds, self.rel_tol, self.log = feeds, rel_tol, log
        self.model = core.read_model(xml)
        self.cands = candidates(self.model)
        self.names = [op.get_friendly_name() for op in self.cands]
        self.names_all_live = self._live_names()
        self.ref = self._reference()
        self.checked = {}

    def _model_with(self, ops, keep_results=False):
        """Fresh copy of the IR whose Results are (the original Results if keep_results, then) output 0 of every
        op in `ops`, in that order (explicit Results, so an op that already feeds a Result is not deduplicated)."""
        m = self.core.read_model(self.xml)
        by = {op.get_friendly_name(): op for op in m.get_ordered_ops()}
        res = [self.ov.opset13.result(by[o.get_friendly_name()].output(0)) for o in ops]
        if keep_results:
            res = [self.ov.opset13.result(r.input(0).get_source_output()) for r in m.get_results()] + res
        return self.ov.Model(res, m.get_parameters(), 'probe')

    def _infer(self, model, device, cfg):
        cm = self.core.compile_model(model, device, cfg)
        req = cm.create_infer_request()
        names = {p.get_any_name() for p in model.inputs}
        req.infer({k: v for k, v in self.feeds.items() if k in names})
        return [np.array(req.get_output_tensor(i).data) for i in range(len(cm.outputs))]

    def _reference(self):
        t0 = time.perf_counter()
        m = self._model_with(self.cands, keep_results=True)
        outs = self._infer(m, self.ref_device, self.ref_cfg)
        n0 = len(self.model.outputs)
        self.final_ref = outs[:n0]
        ref = dict(zip(self.names, outs[n0:]))
        self.log(f'reference on {self.ref_device}: {len(ref)} candidate outputs in {time.perf_counter() - t0:.1f}s')
        return ref

    def final_output(self):
        t0 = time.perf_counter()
        try:
            outs = self._infer(self.core.read_model(self.xml), self.device, self.cfg)
        except Exception as e:                              # noqa: BLE001
            return dict(bad=True, why='compile/infer error', error=_short(e), sec=round(time.perf_counter() - t0, 1))
        res = [compare(o, r, self.rel_tol) for o, r in zip(outs, self.final_ref)]
        return dict(bad=any(r['bad'] for r in res), outputs=res, sec=round(time.perf_counter() - t0, 1))

    def mode_all(self):
        t0 = time.perf_counter()
        try:
            outs = self._infer(self._model_with(self.cands, keep_results=True), self.device, self.cfg)
        except Exception as e:                              # noqa: BLE001
            return dict(error=_short(e), sec=round(time.perf_counter() - t0, 1))
        outs = outs[len(self.model.outputs):]
        first, n_bad = None, 0
        for i, (name, o) in enumerate(zip(self.names, outs)):
            st = compare(o, self.ref[name], self.rel_tol)
            if st['bad']:
                n_bad += 1
                if first is None:
                    first = dict(index=i, **node_info(self.cands[i]), stats=st)
        return dict(first_bad=first, n_bad=n_bad, n_candidates=len(self.cands), sec=round(time.perf_counter() - t0, 1))

    def check(self, k):
        if k in self.checked:
            return self.checked[k]
        t0 = time.perf_counter()
        try:
            out = self._infer(self._model_with([self.cands[k]]), self.device, self.cfg)[0]
            st = compare(out, self.ref[self.names[k]], self.rel_tol)
        except Exception as e:                              # noqa: BLE001
            st = dict(bad=True, why='compile/infer error', error=_short(e))
        st['sec'] = round(time.perf_counter() - t0, 2)
        self.checked[k] = st
        self.log(f'  [{k:4d}/{len(self.cands)}] {self.cands[k].get_type_name():>16s} '
                 f'{self.names[k][:60]:60s} -> {"BAD " + st.get("why", "") if st["bad"] else "ok"}')
        return st

    def isolated(self, k):
        """The bad node alone: its data inputs become Parameters fed with the reference values."""
        ov = self.ov
        op = self._fresh(k)
        params, feeds = [], {}
        for i in range(op.get_input_size()):
            src = op.input(i).get_source_output()
            node = src.get_node()
            if node.get_type_name() == 'Constant' or node.get_friendly_name() not in self.ref and \
                    node.get_friendly_name() not in self.names_all_live:
                continue                                    # constant (sub)graph input: keep it
            name = node.get_friendly_name()
            if name in self.ref and src.get_index() == 0:
                val = self.ref[name]
            else:                                           # non-float / multi-output producer: compute on ref
                val = self._infer(ov.Model([ov.opset13.result(src)], self._fresh_params(), 'p'), self.ref_device,
                                  self.ref_cfg)[0]
            p = ov.opset13.parameter(list(val.shape), src.get_element_type(), name=f'in{i}')
            params.append(p)
            feeds[f'in{i}'] = val
            op.input(i).replace_source_output(p.output(0))
        m = ov.Model([ov.opset13.result(op.output(0))], params, 'isolated')
        try:
            cm = self.core.compile_model(m, self.device, self.cfg)
            req = cm.create_infer_request()
            req.infer(feeds)
            st = compare(np.array(req.get_output_tensor(0).data), self.ref[self.names[k]], self.rel_tol)
        except Exception as e:                              # noqa: BLE001
            st = dict(bad=True, why='compile/infer error', error=_short(e))
        return st

    def _live_names(self):
        live = set()
        for op in self.model.get_ordered_ops():
            if op.get_type_name() == 'Parameter' or any(
                    op.input(i).get_source_output().get_node().get_friendly_name() in live
                    for i in range(op.get_input_size())):
                live.add(op.get_friendly_name())
        return live

    def _fresh(self, k):
        self._fresh_model = self.core.read_model(self.xml)
        by = {o.get_friendly_name(): o for o in self._fresh_model.get_ordered_ops()}
        return by[self.names[k]]

    def _fresh_params(self):
        return self._fresh_model.get_parameters()

    def bisect(self):
        t0 = time.perf_counter()
        n = len(self.cands)
        if not self.check(n - 1)['bad']:
            return dict(first_bad=None, note='last candidate is fine as a truncated model -> the failure needs the '
                        'Result-side pattern (or is in a non-float path); see --mode all', compiles=len(self.checked),
                        sec=round(time.perf_counter() - t0, 1))
        lo, hi = 0, n - 1                                  # invariant: hi is bad; nodes < lo are good
        if self.check(0)['bad']:
            hi = 0
        while lo < hi:
            mid = (lo + hi) // 2
            if self.check(mid)['bad']:
                hi = mid
            else:
                lo = mid + 1
        k = hi
        res = dict(first_bad=dict(index=k, **node_info(self.cands[k]), stats=self.checked[k]),
                   last_good=(dict(index=k - 1, type=self.cands[k - 1].get_type_name(), name=self.names[k - 1])
                              if k > 0 else None))
        try:
            res['isolated'] = self.isolated(k)
        except Exception as e:                              # noqa: BLE001
            res['isolated'] = dict(error=_short(e))
        res['isolated_bad'] = bool(res['isolated'].get('bad'))
        res.update(compiles=len(self.checked), sec=round(time.perf_counter() - t0, 1),
                   checked={str(i): dict(type=self.cands[i].get_type_name(), name=self.names[i], bad=v['bad'],
                                         why=v.get('why'), rel_err=v.get('rel_err'))
                            for i, v in sorted(self.checked.items())})
        return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--xml', required=True)
    ap.add_argument('--device', default='GPU.0')
    ap.add_argument('--ref_device', default='CPU')
    ap.add_argument('--precision', default=None, choices=['f16', 'f32'], help='INFERENCE_PRECISION_HINT on --device')
    ap.add_argument('--config', nargs='*', default=None, help='extra device compile config KEY=VALUE')
    ap.add_argument('--inputs', default=None, help='npz with one array per input name')
    ap.add_argument('--preset', default='hift', choices=['hift', 'randn'])
    ap.add_argument('--T', type=int, default=None, help='length of the last dim for dynamic inputs')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--mode', default='both', choices=['all', 'bisect', 'both'])
    ap.add_argument('--rel_tol', type=float, default=0.05)
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    import openvino as ov
    core = ov.Core()
    cfg = {'PERFORMANCE_HINT': 'LATENCY'}
    if a.precision:
        cfg['INFERENCE_PRECISION_HINT'] = a.precision
    cfg.update(parse_kv(a.config))
    ref_cfg = {'INFERENCE_PRECISION_HINT': 'f32'} if a.ref_device == 'CPU' else {}
    feeds = make_inputs(core.read_model(a.xml), a.preset, a.T, a.inputs, a.seed)
    t0 = time.perf_counter()
    b = Bisector(core, a.xml, a.device, cfg, a.ref_device, ref_cfg, feeds, a.rel_tol)
    res = dict(ov=ov.__version__, xml=a.xml, device=a.device, ref_device=a.ref_device,
               config={k: str(v) for k, v in cfg.items()}, inputs={k: list(v.shape) for k, v in feeds.items()},
               input_source=a.inputs or f'preset:{a.preset}', rel_tol=a.rel_tol, n_candidates=len(b.cands))
    try:
        res['gpu_arch'] = core.get_property(a.device, 'DEVICE_ARCHITECTURE')
    except Exception:                                       # noqa: BLE001
        pass
    res['final'] = b.final_output()
    print('[final]', json.dumps(res['final']), flush=True)
    if a.mode in ('all', 'both'):
        res['all'] = b.mode_all()
        print('[all]', json.dumps(res['all']), flush=True)
    if a.mode in ('bisect', 'both'):
        res['bisect'] = b.bisect()
        print('[bisect]', json.dumps({k: v for k, v in res['bisect'].items() if k != 'checked'}), flush=True)
    res['sec'] = round(time.perf_counter() - t0, 1)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=1, default=str)
    print('wrote', a.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
