"""OVTalkerDecodeGraph: drop-in for upstream `model/model_si.py::TalkerDecodeGraph` on OpenVINO (LIV-007),
plus OVTalkerBridge (Dual-Path Gating Bridge = SI._fuse_talker_condition) and the NPU self-check / fallback.

Interface kept from upstream (used by TalkerStreamState.stream_generate, DualGraph, live_session):
    g.prefill(x[1,L,D]) -> hidden[1,L,D];  g.step(x[1,1,D]) -> hidden[1,1,D];  g.reset()
    attributes max_len / ring / pin_sos / pos / on_advance / visible_start (0-d long tensor, set by live_session)
    constructor `type(g)(talker, max_len=..., ring=True, pin_sos=True)` works (DualGraph builds its standby graph
    like that): `talker` may be an IR dir, or any object carrying `_ov_talker` = dict from compile_talker /
    make_talker (patch.py attaches it to the upstream SITalker), so both graphs share the compiled models.
Upstream semantics mirrored on the host: absolute RoPE positions, write slots (ring: cpos % M; pin_sos: slot 0 =
SOS forever, others 1 + (p-1) % (M-1)), and the attention mask (incl. visible_start) -- computed exactly with
upstream's formulas, then the graph scatters K/V at the write slots and attends the whole buffer.

Graphs: one stateful IR per static length (default 1 and 16).  A forward of n tokens is split into graph pieces
(Lmax pieces, an end-padded piece if the remainder >= pad_min, else single steps); end-padded tokens write the
trash slot M.  Each graph keeps its own state variables -> when the piece length changes the state is handed over
once (query_state -> set_state), counted in stats['handoffs'] / stats['handoff_sec'].
LIV-009: on GPU that handoff copies the whole KV through the host (A: 470 MB, 123 ms).  `talker_dyn.xml`
(export --dyn_len N) is ONE stateful graph with a bounded dynamic length 1..N: compile it with lens=('dyn',) and
every step / prefill piece runs on the same request and the same device-resident state -> zero handoffs.  When
'dyn' is compiled the static graphs are not used (pieces = exact chunks of <= N tokens, no end padding).

NPU (plan risk: Qwen3-TTS-style NaN / no-EOS on NPU):
  * make_talker(..., device='NPU') runs talker_self_check() against an OV CPU f32 compile of the same IR
    (finite hidden, cosine, greedy top-1 agreement, EOS reached when the reference reaches it); on failure the
    compiled dict is rebuilt on `fallback_device` (default GPU.0) and the report is kept in compiled['self_check'].
  * at run time every piece's hidden is checked; non-finite -> on_nan='fallback': recompile on the fallback device
    once (shared by all graphs on that compiled dict), migrate the state, re-run the piece (the bad piece's KV
    slots are overwritten by the re-run before they are attended); on_nan='raise': FloatingPointError.

Ring-wrap prefill (LIV-013), `wrap_prefill`:
  'steps'  (default, = upstream TalkerDecodeGraph.prefill) a prefill that does not fit before max_len runs `room`
           tokens as one prefill and every further token as a single step (17 x step ~ 280-450 ms on A once the
           ring is full).
  'split2' at most 2 logical pieces split at the ring boundary: the `room` tokens (still fresh slots, exact), then
           ALL remaining tokens as ONE windowed prefill.  The graph scatters a piece's K/V before attending, so a
           query would see the later tokens of the same piece in the slots they overwrite; the host mask therefore
           hides, for query j, every slot written by a later token of the windowed piece.  Semantics: query j sees
           SOS + positions [p_last - (M-2), p_j] (the ring window anchored at the piece END; upstream's single steps
           anchor it at p_j, i.e. query j sees up to n-1-j older positions more -- n = piece length, 17 of 1023
           slots).  Exactly reproducible without a ring: an unsplit prefill on a cache that never wraps with
           visible_start = p_last - (M-2) (tests/test_liv013.py).  The KV left behind is identical to 'steps'.
           Needs pin_sos and piece length <= M-1 (otherwise falls back to 'steps').
  The default comes from compiled['wrap_prefill'] when set (so DualGraph standby graphs inherit it).
"""
import json
import logging
import os
import time

import numpy as np
import torch

log = logging.getLogger('livoice_ov.talker')
NEG = np.float32(-np.inf)
WRAP_MODES = ('steps', 'split2')


def load_meta(ir_dir):
    with open(os.path.join(ir_dir, 'talker_meta.json'), encoding='utf-8') as f:
        return json.load(f)


def _default_config(device, cache_dir=None):
    cfg = {'PERFORMANCE_HINT': 'LATENCY'}
    if device == 'CPU':
        cfg['INFERENCE_PRECISION_HINT'] = 'f32'
    if cache_dir:
        cfg['CACHE_DIR'] = cache_dir
    return cfg


def compile_talker(ir_dir, device='GPU.0', lens=None, config=None, core=None, cache_dir=None):
    """Compile every static length once; the dict is shared by all OVTalkerDecodeGraph instances."""
    import openvino as ov
    core = core or ov.Core()
    meta = load_meta(ir_dir)
    lens = tuple(lens or meta['lens'])
    if 'dyn' in lens and not meta.get('dyn_len'):
        raise ValueError(f'{ir_dir} has no talker_dyn.xml (export with --dyn_len N)')
    cfg = dict(config if config is not None else _default_config(device))
    if cache_dir:
        cfg.setdefault('CACHE_DIR', cache_dir)
    comp = {'meta': meta, 'models': {}, 'compile_sec': {}, 'device': device, 'ir_dir': ir_dir, 'core': core,
            'cache_dir': cache_dir, 'gen': 0}
    for L in lens:
        t0 = time.perf_counter()
        name = 'talker_dyn.xml' if L == 'dyn' else f'talker_L{int(L)}.xml'
        key = 'dyn' if L == 'dyn' else int(L)
        comp['models'][key] = core.compile_model(os.path.join(ir_dir, name), device, cfg)
        comp['compile_sec'][key] = round(time.perf_counter() - t0, 2)
        log.info('talker L=%s compiled on %s in %.1fs', key, device, comp['compile_sec'][key])
    return comp


def switch_device(comp, device, config=None):
    """Recompile the shared dict on another device in place (instances migrate their state lazily)."""
    new = compile_talker(comp['ir_dir'], device, tuple(comp['models']), config, comp['core'], comp.get('cache_dir'))
    comp.setdefault('switched', []).append(dict(src=comp['device'], dst=device, at=time.time()))
    comp.update(models=new['models'], compile_sec=new['compile_sec'], device=device, gen=comp['gen'] + 1)
    log.warning('talker switched to %s', device)
    return comp


def plan_pieces(n, lens, pad_min):
    """[(graph_len, n_valid)] covering n tokens with the available static lengths."""
    lens = sorted(lens)
    Lmax, out, i = lens[-1], [], 0
    while i < n:
        rest = n - i
        if rest >= Lmax:
            g = nv = Lmax
        elif rest in lens:
            g = nv = rest
        else:
            smaller = [L for L in lens if L <= rest]
            if not smaller or rest >= pad_min:
                g, nv = min(L for L in lens if L > rest), rest
            else:
                g = nv = max(smaller)
        out.append((g, nv))
        i += nv
    return out


def talker_mask_slots(cpos, M, ring, pin_sos, visible_start=0):
    """Upstream TalkerDecodeGraph._forward mask / write-slot arithmetic on the host.
    cpos [L] absolute positions -> (visible bool [L,M], write_slots [L])."""
    sl = np.arange(M, dtype=np.int64)[None]
    q = cpos.astype(np.int64)[:, None]
    if pin_sos:
        absolute = q - np.mod(q - sl, M - 1)
        vis = (sl == 0) | ((absolute >= 1) & (absolute >= int(visible_start)))
        write = np.where(cpos == 0, 0, 1 + np.mod(cpos - 1, M - 1))
    else:
        vis = np.broadcast_to(sl <= q, (len(cpos), M))
        write = np.mod(cpos, M) if ring else cpos.copy()
    return vis, write.astype(np.int64)


class OVTalkerDecodeGraph:
    def __init__(self, talker=None, max_len=None, *, ring=False, pin_sos=False, ir_dir=None, device='GPU.0',
                 compiled=None, core=None, config=None, pad_min=4, on_nan='fallback', wrap_prefill=None,
                 profile=False):
        if compiled is None:
            if isinstance(talker, (str, os.PathLike)):
                ir_dir = str(talker)
            elif talker is not None and getattr(talker, '_ov_talker', None) is not None:
                compiled = talker._ov_talker
            if compiled is None:
                if ir_dir is None:
                    raise ValueError('need an IR dir, a compiled dict, or a talker carrying _ov_talker')
                compiled = compile_talker(ir_dir, device, config=config, core=core)
        self.compiled = compiled
        self.meta = compiled['meta']
        M = int(self.meta['max_len'])
        if max_len is not None and int(max_len) != M:
            raise ValueError(f'talker IR was exported for max_len={M}, asked {max_len}')
        self.max_len = M
        self.ring, self.pin_sos = bool(ring), bool(pin_sos)
        if pin_sos and (not ring or M < 2):
            raise ValueError('pinned SOS requires a ring with at least two positions')
        self.pad_min = int(pad_min)
        self.on_nan = on_nan
        self.profile = bool(profile)
        self.wrap_prefill = wrap_prefill or compiled.get('wrap_prefill') or 'steps'
        if self.wrap_prefill not in WRAP_MODES:
            raise ValueError(f'wrap_prefill must be one of {WRAP_MODES}')
        self.D = int(self.meta['hidden_size'])
        self.inv_freq = np.asarray(self.meta['inv_freq'], dtype=np.float32)
        self.rope_scale = float(self.meta.get('attention_scaling', 1.0))
        self.visible_start = torch.zeros((), dtype=torch.long)
        self.on_advance = None
        self.pos = 0
        self.stats = dict(steps={}, sec={}, padded=0, handoffs=0, handoff_sec=0.0, nan_events=0, fallbacks=0,
                          wrap_prefills=0, wrap_windowed=0,
                          profile=dict(hide_sec=0.0, feeds_sec=0.0, set_sec=0.0, infer_sec=0.0, out_sec=0.0, calls=0))
        self._emb = None
        self._bind()
        self.reset()

    # ---- compiled models ------------------------------------------------------
    def _bind(self):
        c = self.compiled
        self._gen = c['gen']
        self.dyn_len = int(self.meta['dyn_len']) if 'dyn' in c['models'] else 0
        self.lens = ['dyn'] if self.dyn_len else sorted(c['models'])
        models = {L: c['models'][L] for L in self.lens}
        self.requests = {L: m.create_infer_request() for L, m in models.items()}
        self.out_port = {L: next(p for p in m.outputs if 'hidden' in p.get_names()) for L, m in models.items()}
        self.active = None
        for L in self.lens:
            self.stats['steps'].setdefault(L, 0)
            self.stats['sec'].setdefault(L, 0.0)

    def _migrate(self):
        """compiled dict was switched to another device: move the live state into the new requests."""
        old = self.requests[self.active] if self.active is not None else None
        snap = {s.name: np.array(s.state.data) for s in old.query_state()} if old is not None else None
        act = self.active
        self._bind()
        if snap is not None:
            import openvino as ov
            req = self.requests[act]
            for s in req.query_state():
                s.state = ov.Tensor(snap[s.name])
            self.active = act

    @property
    def device(self):
        return self.compiled['device']

    # ---- upstream API ---------------------------------------------------------
    def reset(self):
        for r in self.requests.values():
            r.reset_state()
        self.active = None
        self.visible_start.zero_()
        self.pos = 0

    def _check(self, n):
        if not self.ring and self.pos + n > self.max_len:
            raise RuntimeError(f'talker sequence exceeds the static cache {self.max_len} ({self.pos} + {n})')

    def prefill(self, x):
        """(1, L, D) multi-token input (ring split per self.wrap_prefill, see module doc)."""
        if self.ring and self.pos + x.size(1) > self.max_len:
            self.stats['wrap_prefills'] += 1
            room = max(0, self.max_len - self.pos)
            outputs = [self.prefill(x[:, :room])] if room else []
            rest = x[:, room:]
            n = rest.size(1)
            if self.wrap_prefill == 'split2' and self.pin_sos and 1 < n <= self.max_len - 1:
                self.stats['wrap_windowed'] += 1
                h = self._forward(rest, self.pos + np.arange(n, dtype=np.int64), hide_later=True)
                before = self.pos
                self.pos += n
                if self.on_advance is not None:
                    self.on_advance('prefill', n, before, self.pos)
                outputs.append(h)
            else:
                for token in rest.split(1, dim=1):
                    outputs.append(self.step(token).clone())
            return torch.cat(outputs, dim=1)
        self._check(x.size(1))
        h = self._forward(x, self.pos + np.arange(x.size(1), dtype=np.int64))
        before = self.pos
        self.pos += x.size(1)
        if self.on_advance is not None:
            self.on_advance('prefill', x.size(1), before, self.pos)
        return h

    def step(self, x):
        """(1, 1, D) single token."""
        self._check(1)
        h = self._forward(x, np.array([self.pos], dtype=np.int64))
        before = self.pos
        self.pos += 1
        if self.on_advance is not None:
            self.on_advance('step', x.size(1), before, self.pos)
        return h

    def _embeddings(self):
        if self._emb is None:
            self._emb = np.load(os.path.join(self.compiled['ir_dir'], 'speech_embedding.npy'))
        return self._emb

    def special_embed(self, token_id, dtype=None, device=None):
        e = torch.from_numpy(self._embeddings()[int(token_id)].astype(np.float32)).reshape(1, 1, -1)
        return e.to(dtype=dtype or torch.float32, device=device or 'cpu')

    def sos_embed(self, dtype=None, device=None):
        return self.special_embed(self.meta['sos_token'], dtype, device)

    # ---- host inputs ------------------------------------------------------------
    def _rope(self, cpos):
        freqs = cpos[:, None].astype(np.float32) * self.inv_freq[None]
        emb = np.concatenate([freqs, freqs], axis=-1)
        return (np.cos(emb) * self.rope_scale)[None], (np.sin(emb) * self.rope_scale)[None]

    def _feeds(self, cpos, L, nv, hide=None):
        """hide [nv, M] bool (optional): slots query j must not see (written by a later token of the same windowed
        prefill, see module doc)."""
        M = self.max_len
        cp = np.concatenate([cpos, np.full(L - nv, cpos[-1], dtype=np.int64)]) if nv < L else cpos
        vis, write = talker_mask_slots(cp, M, self.ring, self.pin_sos, int(self.visible_start))
        if hide is not None:
            vis = vis.copy()
            vis[:nv] &= ~hide
        ok = np.concatenate([vis, np.zeros((L, 1), dtype=bool)], axis=1)          # trash slot M never visible
        write = write.copy()
        write[nv:] = M
        cos, sin = self._rope(cp)
        return dict(cos=cos, sin=sin, mask=np.where(ok, np.float32(0), NEG)[None, None], slots=write)

    # ---- graph pieces -----------------------------------------------------------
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

    def _piece(self, xs, cpos, L, nv, hide=None):
        if self._gen != self.compiled['gen']:
            self._migrate()
        key = L
        if L == 'dyn':
            L = nv
        if not self.profile:
            if nv < L:
                xs = np.concatenate([xs, np.zeros((L - nv, xs.shape[1]), dtype=xs.dtype)], axis=0)
                self.stats['padded'] += 1
            feeds = self._feeds(cpos, L, nv, hide)
            feeds['x'] = xs[None]
            self._handoff(key)
            req = self.requests[key]
            t0 = time.perf_counter()
            req.infer(feeds)
            self.stats['sec'][key] += time.perf_counter() - t0
            self.stats['steps'][key] += 1
            return np.array(req.get_tensor(self.out_port[key]).data[0, :nv], dtype=np.float32)
        import openvino as ov
        pr = self.stats['profile']
        tf0 = time.perf_counter()
        if nv < L:
            xs = np.concatenate([xs, np.zeros((L - nv, xs.shape[1]), dtype=xs.dtype)], axis=0)
            self.stats['padded'] += 1
        feeds = self._feeds(cpos, L, nv, hide)
        feeds['x'] = xs[None]
        pr['feeds_sec'] += time.perf_counter() - tf0
        self._handoff(key)
        req = self.requests[key]
        ts0 = time.perf_counter()
        for name, val in feeds.items():
            req.set_tensor(name, ov.Tensor(np.ascontiguousarray(val)))
        ti0 = time.perf_counter()
        pr['set_sec'] += ti0 - ts0
        req.start_async()
        req.wait()
        to0 = time.perf_counter()
        dt_inf = to0 - ti0
        pr['infer_sec'] += dt_inf
        pr['calls'] += 1
        self.stats['sec'][key] += dt_inf
        self.stats['steps'][key] += 1
        out = np.array(req.get_tensor(self.out_port[key]).data[0, :nv], dtype=np.float32)
        pr['out_sec'] += time.perf_counter() - to0
        return out

    def _plan(self, n):
        if self.dyn_len:
            return [('dyn', min(self.dyn_len, n - i)) for i in range(0, n, self.dyn_len)]
        return plan_pieces(n, self.lens, self.pad_min)

    def _hide_later(self, cpos):
        """[n, M] bool: slot written by a token after j in cpos (the windowed wrap prefill, see module doc)."""
        _, write = talker_mask_slots(cpos, self.max_len, self.ring, self.pin_sos)
        n = len(cpos)
        hide = np.zeros((n, self.max_len), dtype=bool)
        for j in range(n - 1):
            hide[j, write[j + 1:]] = True
        return hide

    def _forward(self, x, cpos, hide_later=False):
        dtype = x.dtype
        xs = x.detach().to(torch.float32).cpu().numpy()[0]
        if self.profile and hide_later:
            t0 = time.perf_counter()
            hide = self._hide_later(cpos)
            self.stats['profile']['hide_sec'] += time.perf_counter() - t0
        else:
            hide = self._hide_later(cpos) if hide_later else None
        outs, i = [], 0
        for L, nv in self._plan(len(cpos)):
            hd = hide[i:i + nv] if hide is not None else None
            h = self._piece(xs[i:i + nv], cpos[i:i + nv], L, nv, hd)
            if not np.isfinite(h).all():
                self.stats['nan_events'] += 1
                fb = self.compiled.get('fallback_device')
                if self.on_nan != 'fallback' or not fb or fb == self.device:
                    raise FloatingPointError(f'talker produced non-finite hidden on {self.device} at pos {cpos[i]}')
                log.warning('talker NaN on %s at pos %d -> falling back to %s', self.device, cpos[i], fb)
                switch_device(self.compiled, fb)
                self.stats['fallbacks'] += 1
                h = self._piece(xs[i:i + nv], cpos[i:i + nv], L, nv, hd)
            outs.append(h)
            i += nv
        return torch.from_numpy(np.concatenate(outs, axis=0))[None].to(dtype)


class OVTalkerBridge:
    """Dual-Path Gating Bridge on OV: (bridge_hidden [1,T,Dth], text_hidden [1,T,Dth]) -> cond [1,T,D]."""

    def __init__(self, ir_dir=None, device='GPU.0', core=None, compiled=None, config=None):
        import openvino as ov
        core = core or ov.Core()
        self.meta = load_meta(ir_dir)['bridge'] if ir_dir else None
        if compiled is None:
            t0 = time.perf_counter()
            compiled = core.compile_model(os.path.join(ir_dir, 'bridge.xml'), device,
                                          config if config is not None else _default_config(device))
            self.compile_sec = round(time.perf_counter() - t0, 2)
        self.compiled = compiled
        self.req = compiled.create_infer_request()
        self.Tb = int(compiled.inputs[0].get_partial_shape()[1].get_length())
        self.sec, self.calls = 0.0, 0

    @torch.inference_mode()
    def __call__(self, bridge_hidden, text_hidden):
        dtype = bridge_hidden.dtype
        b = bridge_hidden.detach().to(torch.float32).cpu().numpy()[0]
        t = text_hidden.detach().to(torch.float32).cpu().numpy()[0]
        T, outs = b.shape[0], []
        for s in range(0, T, self.Tb):
            n = min(self.Tb, T - s)
            bb, tt = b[s:s + n], t[s:s + n]
            if n < self.Tb:
                bb = np.concatenate([bb, np.zeros((self.Tb - n, bb.shape[1]), np.float32)])
                tt = np.concatenate([tt, np.zeros((self.Tb - n, tt.shape[1]), np.float32)])
            t0 = time.perf_counter()
            self.req.infer({'bridge_hidden': bb[None], 'text_hidden': tt[None]})
            self.sec += time.perf_counter() - t0
            self.calls += 1
            outs.append(np.array(self.req.get_tensor('cond').data[0, :n], dtype=np.float32))
        if not outs:
            return torch.zeros(1, 0, int(self.compiled.outputs[0].get_partial_shape()[2].get_length()), dtype=dtype)
        return torch.from_numpy(np.concatenate(outs))[None].to(dtype)


# ---------------------------------------------------------------------------------- NPU self-check / fallback
def _eos_z(logits, allowed, eos):
    """EOS logit standardised over the allowed (speech + EOS) logits: position of EOS in the distribution."""
    v = logits[allowed]
    return float((logits[eos] - v.mean()) / (v.std() + 1e-9))


def talker_self_check(compiled, ref_compiled, steps=40, cos_min=0.98, cond_len=8, seed=0, eos_rank_max=3,
                      eos_z_tol=0.5):
    """Deterministic probe ([sos] + cond + [task], then greedy finalize-mode decoding teacher-forced with the
    reference's tokens) on the target compile vs an OV CPU f32 compile of the same IR.  Fails on non-finite hidden,
    hidden cosine < cos_min, or a wrong EOS behaviour.

    EOS criterion (LIV-009): the old rule only fired when the reference itself emitted EOS inside `steps`, which a
    random probe never does (LIV-007: never active).  Now EVERY step compares the EOS logit standardised over the
    allowed logits (z = (l_eos - mean) / std) between device and reference: max |z_dev - z_ref| must stay
    <= eos_z_tol (a device that suppresses or spuriously boosts EOS -- the Qwen3-TTS NPU failure mode: no EOS, runs
    to the cap -- shifts z long before a reference EOS would appear).  The old rank rule is kept for the case where
    the reference does emit EOS.  The head rows come from each compile's own IR dir (normally identical)."""
    meta = compiled['meta']
    emb = np.load(os.path.join(compiled['ir_dir'], 'speech_embedding.npy')).astype(np.float32)
    head = np.load(os.path.join(compiled['ir_dir'], 'speech_head.npy')).astype(np.float32)
    head_ref = np.load(os.path.join(ref_compiled['ir_dir'], 'speech_head.npy')).astype(np.float32)
    n_speech, eos = int(meta['speech_token_size']), int(meta['eos_token'])
    allowed = np.full(head.shape[0], False)
    allowed[:n_speech] = True
    allowed[eos] = True
    g = OVTalkerDecodeGraph(compiled=compiled, ring=True, pin_sos=True, on_nan='raise')
    r = OVTalkerDecodeGraph(compiled=ref_compiled, ring=True, pin_sos=True, on_nan='raise')
    rng = np.random.default_rng(seed)
    cond = rng.standard_normal((cond_len, emb.shape[1])).astype(np.float32)
    x0 = np.concatenate([emb[[meta['sos_token']]], cond, emb[[meta['task_token']]]])[None]
    rep = dict(ok=False, device=compiled['device'], steps=0, finite=True, reason='')
    cs, agree, zr, zg = [], [], [], []
    t0 = time.perf_counter()
    try:
        hg = g.prefill(torch.from_numpy(x0))[0, -1].numpy()
        hr = r.prefill(torch.from_numpy(x0))[0, -1].numpy()
        for i in range(steps):
            if not np.isfinite(hg).all():
                rep.update(finite=False, reason=f'non-finite hidden at step {i}')
                break
            cs.append(float(hg @ hr / (np.linalg.norm(hg) * np.linalg.norm(hr) + 1e-9)))
            lr_raw, lg_raw = head_ref @ hr, head @ hg
            zr.append(_eos_z(lr_raw, allowed, eos))
            zg.append(_eos_z(lg_raw, allowed, eos))
            lr, lg = np.where(allowed, lr_raw, -np.inf), np.where(allowed, lg_raw, -np.inf)
            tr, tg = int(lr.argmax()), int(lg.argmax())
            agree.append(tr == tg)
            rep['steps'] = i + 1
            if tr == eos:
                rep['ref_eos_step'] = i
                rep['dev_eos_rank'] = int((lg > lg[eos]).sum()) + 1
                break
            xe = torch.from_numpy(emb[tr][None, None])
            hg, hr = g.step(xe)[0, -1].numpy(), r.step(xe)[0, -1].numpy()
    except FloatingPointError as e:
        rep.update(finite=False, reason=str(e))
    rep['cos_min'] = round(min(cs), 5) if cs else None
    rep['cos_mean'] = round(float(np.mean(cs)), 5) if cs else None
    rep['top1_agree'] = round(float(np.mean(agree)), 4) if agree else None
    if zr:
        dz = np.abs(np.asarray(zg) - np.asarray(zr))
        rep.update(eos_z_err_max=round(float(dz.max()), 4), eos_z_err_mean=round(float(dz.mean()), 4),
                   eos_z_ref_mean=round(float(np.mean(zr)), 3), eos_z_dev_mean=round(float(np.mean(zg)), 3),
                   eos_z_tol=eos_z_tol)
    rep['sec'] = round(time.perf_counter() - t0, 2)
    if rep['finite'] and not rep['reason']:
        if rep['cos_min'] is None or rep['cos_min'] < cos_min:
            rep['reason'] = f'cos_min {rep["cos_min"]} < {cos_min}'
        elif rep.get('eos_z_err_max', 0.0) > eos_z_tol:
            rep['reason'] = f'EOS logit z differs by {rep["eos_z_err_max"]} > {eos_z_tol} (device suppresses/boosts EOS)'
        elif 'ref_eos_step' in rep and rep['dev_eos_rank'] > eos_rank_max:
            rep['reason'] = f'reference emits EOS at step {rep["ref_eos_step"]}, device ranks it {rep["dev_eos_rank"]}'
        else:
            rep['ok'] = True
    return rep


def make_talker(ir_dir, device='GPU.0', config=None, core=None, cache_dir=None, self_check=None,
                fallback_device='GPU.0', ref_lens=(1,), lens=None):
    """Compile for `device`; on NPU (or self_check=True) verify against OV CPU f32 and fall back if it fails.
    Returns the shared compiled dict (compiled['self_check'] holds the report, compiled['fallback_device'] is used
    for run-time NaN fallback)."""
    import openvino as ov
    core = core or ov.Core()
    comp = compile_talker(ir_dir, device, lens=lens, config=config, core=core, cache_dir=cache_dir)
    comp['fallback_device'] = fallback_device if fallback_device != device else None
    if self_check if self_check is not None else device.upper().startswith('NPU'):
        ref = compile_talker(ir_dir, 'CPU', lens=ref_lens, config=_default_config('CPU'), core=core)
        rep = talker_self_check(comp, ref)
        del ref
        comp['self_check'] = rep
        log.info('talker self-check on %s: %s', device, rep)
        if not rep['ok'] and comp['fallback_device']:
            log.warning('talker self-check failed on %s (%s) -> %s', device, rep['reason'], fallback_device)
            new = compile_talker(ir_dir, fallback_device, lens=lens, core=core, cache_dir=cache_dir)
            new.update(self_check=rep, fallback_from=device, fallback_device=None)
            comp = new
    return comp
