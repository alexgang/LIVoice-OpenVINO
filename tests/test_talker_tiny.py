"""LIV-007 tiny-config parity: stateful static-length Talker IRs (OV CPU) vs upstream TalkerDecodeGraph
(eager CPU), incl. ring / pin_sos / visible_start, prefill decomposition + end padding + graph handoff,
DualGraph standby construction, Dual-Path Gating Bridge, NPU self-check and the NaN fallback hook."""
import numpy as np
import pytest
import torch
import transformers

from model.model_si import GatedBridge, TalkerDecodeGraph, TalkerFusion

from export.export_talker import export_talker
from runtime import ov_talker as ot
from runtime.ov_talker import OVTalkerBridge, OVTalkerDecodeGraph, compile_talker, make_talker, plan_pieces

D, DTH, M = 32, 24, 12


class TinyTalker(torch.nn.Module):
    def __init__(self, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        cfg = transformers.Qwen3Config(vocab_size=40, hidden_size=D, intermediate_size=48, num_hidden_layers=2,
                                       num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                                       max_position_embeddings=4096)
        cfg._attn_implementation = 'sdpa'
        self.decoder = transformers.Qwen3Model(cfg).eval()
        with torch.no_grad():
            for n, p in self.decoder.named_parameters():
                if 'norm' in n:
                    p.normal_(1.0, 0.3)
        self.llm_decoder = torch.nn.Linear(D, 40, bias=False)
        self.thinker_proj = GatedBridge(DTH, D)
        self.text_proj = torch.nn.Linear(DTH, D, bias=False)
        self.fusion = TalkerFusion(D)
        self.sos_token, self.eos_token, self.task_token, self.fill_token = 35, 34, 36, 37
        self.config = type('C', (), {'speech_token_size': 34})()
        self.eval()

    @property
    def backbone(self):
        return self.decoder

    @property
    def speech_embedding(self):
        return self.decoder.embed_tokens

    def sos_embed(self, dtype=None, device=None):
        return self.speech_embedding.weight[self.sos_token].reshape(1, 1, -1).detach()

    def task_embed(self, dtype=None, device=None):
        return self.speech_embedding.weight[self.task_token].reshape(1, 1, -1).detach()


class CpuGraph(TalkerDecodeGraph):
    """Upstream graph with the CUDA-graph replay replaced by the same eager _forward (CPU reference)."""

    def step(self, x):
        self._check(1)
        h = self._forward(x, torch.tensor([self.pos]))
        before = self.pos
        self.pos += 1
        if self.on_advance is not None:
            self.on_advance('step', 1, before, self.pos)
        return h


@pytest.fixture(scope='module')
def talker():
    return TinyTalker()


@pytest.fixture(scope='module')
def ir(talker, tmp_path_factory):
    d = tmp_path_factory.mktemp('talker')
    meta = export_talker(talker, str(d), lens=(1, 4), max_len=M, bridge_len=8, weights='fp16', log=lambda *_: None,
                         dyn_len=5)
    assert meta['kv_slots'] == M + 1 and meta['lens'] == [1, 4] and meta['speech_token_size'] == 34
    assert meta['dyn_len'] == 5
    return str(d)


@pytest.fixture(scope='module')
def comp(ir):
    return compile_talker(ir, 'CPU')


def test_plan_pieces():
    assert plan_pieces(9, [1, 4], 2) == [(4, 4), (4, 4), (1, 1)]
    assert plan_pieces(7, [1, 4], 2) == [(4, 4), (4, 3)]
    assert plan_pieces(6, [1, 4], 3) == [(4, 4), (1, 1), (1, 1)]
    assert plan_pieces(3, [8], 4) == [(8, 3)]                     # single static graph: always padded
    assert plan_pieces(1, [1, 16], 4) == [(1, 1)]


def _drive(ref, ov, talker, sched, vis_at=None):
    torch.manual_seed(7)
    adv_r, adv_o = [], []
    ref.on_advance = lambda *a: adv_r.append(a)
    ov.on_advance = lambda *a: adv_o.append(a)
    for i, n in enumerate(sched):
        if vis_at is not None and i == vis_at[0]:
            ref.visible_start.fill_(vis_at[1])
            ov.visible_start.fill_(vis_at[1])
        x = torch.randn(1, n, D)
        with torch.inference_mode():
            want = (ref.step(x) if n == 1 else ref.prefill(x)).clone()
            got = ov.step(x) if n == 1 else ov.prefill(x)
        torch.testing.assert_close(got, want, atol=3e-3, rtol=3e-3)
    assert adv_r == adv_o and ref.pos == ov.pos


SCHED = [4, 1, 1, 1, 6, 1, 1, 3, 1, 1, 1, 1, 7, 1, 1, 1, 2, 1, 1, 1, 1, 5, 1, 1]


@pytest.mark.parametrize('mode', [(False, False), (True, False), (True, True)], ids=['static', 'ring', 'pin_sos'])
@pytest.mark.parametrize('pad_min', [2, 99])
def test_ov_matches_upstream(talker, comp, mode, pad_min):
    ring, pin = mode
    sched = SCHED if ring else [4, 1, 1, 3, 1, 1]
    ref = CpuGraph(talker, max_len=M, ring=ring, pin_sos=pin)
    ov = OVTalkerDecodeGraph(compiled=comp, max_len=M, ring=ring, pin_sos=pin, pad_min=pad_min)
    _drive(ref, ov, talker, sched, vis_at=(14, 20) if pin else None)
    if ring:
        assert ov.pos > 2 * M
    assert ov.stats['handoffs'] > 0
    if pad_min == 2 and not ring:          # ring: upstream splits wrapping prefills into steps anyway
        assert ov.stats['padded'] > 0
    ref.reset()
    ov.reset()
    assert int(ov.visible_start) == 0
    _drive(ref, ov, talker, [3, 1, 1])
    if not ring:
        with pytest.raises(RuntimeError):
            ov.prefill(torch.randn(1, M, D))


def test_dualgraph_standby_and_switch(talker, comp):
    """DualGraph builds its standby graph as type(first)(talker, max_len=..., ring=True, pin_sos=True)."""
    from inference.dual_kv import DualGraph

    class OVTalkerObj(TinyTalker):
        pass

    t_ov = OVTalkerObj()
    t_ov.load_state_dict(talker.state_dict())
    t_ov._ov_talker = comp
    ref = DualGraph(talker, CpuGraph(talker, max_len=M, ring=True, pin_sos=True), torch.float32, 'cpu')
    ov = DualGraph(t_ov, OVTalkerDecodeGraph(t_ov, max_len=M, ring=True, pin_sos=True), torch.float32, 'cpu')
    assert isinstance(ov.graphs[1], OVTalkerDecodeGraph) and ov.graphs[1].compiled is comp
    torch.manual_seed(3)
    with torch.inference_mode():
        ref.prefill(talker.sos_embed())
        ov.prefill(t_ov.sos_embed())
        for i in range(640):
            x = torch.randn(1, 3 if i % 50 == 0 else 1, D)
            a = ref.prefill(x) if x.size(1) > 1 else ref.step(x)
            b = ov.prefill(x) if x.size(1) > 1 else ov.step(x)
            torch.testing.assert_close(b, a.clone(), atol=3e-3, rtol=3e-3)
        ref.finish_write('fill')
        ov.finish_write('fill')
        assert ref.primary == ov.primary == 1 and ref.pos == ov.pos
        x = torch.randn(1, 1, D)
        torch.testing.assert_close(ov.step(x), ref.step(x).clone(), atol=3e-3, rtol=3e-3)


def test_bridge(talker, ir):
    br = OVTalkerBridge(ir, 'CPU')
    torch.manual_seed(4)
    b, t = torch.randn(1, 19, DTH), torch.randn(1, 19, DTH)
    with torch.no_grad():
        want = talker.fusion(talker.thinker_proj(b), talker.text_proj(t))
    torch.testing.assert_close(br(b, t), want, atol=3e-3, rtol=3e-3)       # fp16-stored weights
    assert br.calls == 3 and br(b[:, :0], t[:, :0]).shape == (1, 0, D)


def test_sos_embed(talker, comp):
    g = OVTalkerDecodeGraph(compiled=comp, ring=True, pin_sos=True)
    torch.testing.assert_close(g.sos_embed(), talker.sos_embed(), atol=1e-2, rtol=1e-2)     # fp16 table


def test_int8_export_close(talker, tmp_path):
    d = tmp_path / 'int8'
    export_talker(talker, str(d), lens=(1, 4), max_len=M, bridge_len=8, weights='int8_asym', log=lambda *_: None)
    ref = CpuGraph(talker, max_len=M, ring=True, pin_sos=True)
    ov = OVTalkerDecodeGraph(str(d), device='CPU', ring=True, pin_sos=True)
    torch.manual_seed(5)
    with torch.inference_mode():
        for n in [5, 1, 1, 1, 4, 1]:
            x = torch.randn(1, n, D)
            a, b = (ref.prefill(x) if n > 1 else ref.step(x)).clone(), (ov.prefill(x) if n > 1 else ov.step(x))
            c = torch.nn.functional.cosine_similarity(a.reshape(-1, D), b.reshape(-1, D)).min().item()
            assert c > 0.99, c


def test_self_check_pass_and_detect(talker, ir, tmp_path):
    comp = make_talker(ir, 'CPU', self_check=True)
    assert comp['self_check']['ok'], comp['self_check']
    other = tmp_path / 'other'
    export_talker(TinyTalker(seed=9), str(other), lens=(1, 4), max_len=M, bridge_len=0, weights='fp16',
                  log=lambda *_: None)
    rep = ot.talker_self_check(compile_talker(ir, 'CPU'), compile_talker(str(other), 'CPU'))
    assert not rep['ok'] and 'cos_min' in rep['reason']


def test_self_check_failure_falls_back(ir, monkeypatch):
    orig = ot.compile_talker

    def fake_compile(ir_dir, device='GPU.0', *a, **k):
        c = orig(ir_dir, 'CPU' if device == 'FAKE' else device, *a, **k)
        c['device'] = device
        return c

    monkeypatch.setattr(ot, 'compile_talker', fake_compile)
    monkeypatch.setattr(ot, 'talker_self_check', lambda *a, **k: dict(ok=False, reason='forced'))
    comp = make_talker(ir, 'FAKE', self_check=True, fallback_device='CPU')
    assert comp['device'] == 'CPU' and comp['fallback_from'] == 'FAKE' and comp['self_check']['reason'] == 'forced'


def test_runtime_nan_fallback(talker, ir, monkeypatch):
    orig = ot.compile_talker

    def fake_compile(ir_dir, device='GPU.0', *a, **k):
        c = orig(ir_dir, 'CPU' if device == 'FAKE' else device, *a, **k)
        c['device'] = device
        return c

    monkeypatch.setattr(ot, 'compile_talker', fake_compile)
    comp = ot.compile_talker(ir, 'FAKE')
    comp['fallback_device'] = 'CPU'
    g = OVTalkerDecodeGraph(compiled=comp, ring=True, pin_sos=True)
    g2 = OVTalkerDecodeGraph(compiled=comp, ring=True, pin_sos=True)      # shares the dict, migrates lazily
    ref = CpuGraph(talker, max_len=M, ring=True, pin_sos=True)
    ref2 = CpuGraph(talker, max_len=M, ring=True, pin_sos=True)
    real_piece = g._piece
    state = {'n': 0}

    def nan_once(*a):
        h = real_piece(*a)
        state['n'] += 1
        return h * np.nan if state['n'] == 6 else h

    g._piece = nan_once
    torch.manual_seed(6)
    with torch.inference_mode():
        for n in [4, 1, 1, 1, 1, 3, 1, 1]:
            x = torch.randn(1, n, D)
            x2 = torch.randn(1, n, D)
            want = (ref.prefill(x) if n > 1 else ref.step(x)).clone()
            want2 = (ref2.prefill(x2) if n > 1 else ref2.step(x2)).clone()
            torch.testing.assert_close(g.prefill(x) if n > 1 else g.step(x), want, atol=3e-3, rtol=3e-3)
            torch.testing.assert_close(g2.prefill(x2) if n > 1 else g2.step(x2), want2, atol=3e-3, rtol=3e-3)
    assert g.stats['nan_events'] == 1 and g.stats['fallbacks'] == 1 and comp['device'] == 'CPU' and comp['gen'] == 1
    g3 = OVTalkerDecodeGraph(compiled=comp, ring=True, pin_sos=True, on_nan='raise')
    g3._piece = lambda *a: np.full((a[3], D), np.nan, np.float32)
    with pytest.raises(FloatingPointError):
        g3.step(torch.randn(1, 1, D))


def test_component_parity_talker(talker, ir, tmp_path):
    """bench.component_parity talker: tiny in-process reference (bridge + teacher-forced decode, ring wrap) and
    the CLI speed-only path with the self-check."""
    import json
    import subprocess
    import sys
    from bench import component_parity as cp
    from test_thinker_tiny import ROOT_M
    emb = torch.nn.Embedding(50, DTH)
    ref = dict(talker=talker, fuse=lambda b, t: talker.fusion(talker.thinker_proj(b), talker.text_proj(t)),
               text_embed=emb, bridge_dim=DTH, text_vocab=50)
    res = cp.run_talker(dict(ir_dir=ir, device='CPU', steps=40, prompt_len=5, seg_max=6, seg_steps=5, cond_len=6,
                             self_check=True), ref=ref, rng=np.random.default_rng(0))
    acc = res['accuracy']
    assert acc['cos_min'] > 0.999 and acc['top1_agree'] == 1.0 and acc['ring_wrapped'], acc
    assert acc['bridge']['cos_min'] > 0.999 and res['self_check']['ok']
    sp = res['speed']
    assert sp['step_ms']['n'] >= 40 and sp['handoff_ms']['n'] > 0 and sp['bridge_ms']['n'] > 0
    out = tmp_path / 't.json'
    r = subprocess.run([sys.executable, '-m', 'bench.component_parity', 'talker', '--ir_dir', ir, '--device', 'CPU',
                        '--skip_acc', '--steps', '20', '--prompt_len', '3', '--out', str(out)],
                       cwd=ROOT_M, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    j = json.loads(out.read_text(encoding='utf-8'))
    assert j['speed']['step_ms']['n'] >= 20 and 'self_check' not in j
    for lens, key in (('1', 'handoff_ms'), ('4', 'handoff_ms')):         # single-graph modes: no handoff at all
        r = subprocess.run([sys.executable, '-m', 'bench.component_parity', 'talker', '--ir_dir', ir, '--device',
                            'CPU', '--skip_acc', '--steps', '10', '--prompt_len', '3', '--lens', lens, '--out',
                            str(out)], cwd=ROOT_M, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-2000:]
        j = json.loads(out.read_text(encoding='utf-8'))
        assert j['compiled_lens'] == [int(lens)] and j['speed'][key]['n'] == 0 and j['speed']['handoffs'] == 0


# ------------------------------------------------------------------------------------------------ LIV-009
@pytest.mark.parametrize('mode', [(False, False), (True, True)], ids=['static', 'pin_sos'])
def test_dyn_graph_matches_upstream_without_handoff(talker, ir, mode):
    """talker_dyn.xml: one stateful graph, L dynamic in 1..5 -> same hidden as upstream, zero handoffs/padding."""
    ring, pin = mode
    comp = compile_talker(ir, 'CPU', lens=('dyn',))
    assert list(comp['models']) == ['dyn']
    ref = CpuGraph(talker, max_len=M, ring=ring, pin_sos=pin)
    ov = OVTalkerDecodeGraph(compiled=comp, max_len=M, ring=ring, pin_sos=pin)
    sched = SCHED if ring else [4, 1, 1, 3, 1, 1]
    _drive(ref, ov, talker, sched, vis_at=(14, 20) if pin else None)
    assert ov.stats['handoffs'] == 0 and ov.stats['padded'] == 0 and ov.stats['steps']['dyn'] >= len(sched)
    ov.reset()
    ref.reset()
    _drive(ref, ov, talker, [7, 1, 1])                      # 7 > dyn_len: split into 5 + 2, still exact
    with pytest.raises(ValueError):
        compile_talker(_no_dyn_copy(ir), 'CPU', lens=('dyn',))


def _no_dyn_copy(ir):
    import json
    import shutil
    import tempfile
    d = tempfile.mkdtemp()
    for f in ('talker_meta.json', 'talker_L1.xml', 'talker_L1.bin'):
        shutil.copy(f'{ir}/{f}', d)
    m = json.load(open(f'{d}/talker_meta.json', encoding='utf-8'))
    m.pop('dyn_len')
    json.dump(m, open(f'{d}/talker_meta.json', 'w', encoding='utf-8'))
    return d


def test_parity_single_graph_modes(talker, ir):
    """component_parity talker accuracy in the single-graph modes (--lens 4 = the A '--lens 16' mode, and dyn)."""
    from bench import component_parity as cp
    for lens in ((4,), ('dyn',)):
        comp = compile_talker(ir, 'CPU', lens=lens)
        acc = cp.talker_accuracy(comp, dict(talker=talker), dict(steps=30, prompt_len=5, seg_max=6),
                                 np.random.default_rng(3))
        assert acc['step']['cos_min'] > 0.999 and acc['prefill']['cos_min'] > 0.999, acc
        assert acc['top1_agree'] == 1.0 and acc['handoffs'] == 0 and acc['ring_wrapped'], acc


def test_smaller_max_len_identical_before_wrap(talker, tmp_path):
    """--max_len 1024 vs 2048 (here 12 vs 24): bit-for-bit the same math while pos <= the smaller ring (masked
    slots never contribute), which is where upstream's DualGraph keeps the active graph (switch at pos >= 600)."""
    d2 = tmp_path / 'm24'
    export_talker(talker, str(d2), lens=(1, 4), max_len=2 * M, bridge_len=0, weights='fp16', log=lambda *_: None)
    a = OVTalkerDecodeGraph(compiled=compile_talker(str(d2), 'CPU'), ring=True, pin_sos=True)
    ref = CpuGraph(talker, max_len=M, ring=True, pin_sos=True)
    torch.manual_seed(2)
    with torch.inference_mode():
        for n in [4, 1, 1, 3, 1, 1, 1]:                      # pos 12 = M
            x = torch.randn(1, n, D)
            want = (ref.step(x) if n == 1 else ref.prefill(x)).clone()
            torch.testing.assert_close(a.step(x) if n == 1 else a.prefill(x), want, atol=3e-3, rtol=3e-3)


def test_self_check_eos_criterion_active(ir, tmp_path):
    """LIV-009: the EOS rule fires without a reference EOS (device that pushes EOS down -> fail)."""
    import shutil
    rep = ot.talker_self_check(compile_talker(ir, 'CPU'), compile_talker(ir, 'CPU'))
    assert rep['ok'] and rep['eos_z_err_max'] < 1e-3 and 'ref_eos_step' not in rep, rep
    bad = tmp_path / 'bad'
    shutil.copytree(ir, bad)
    head = np.load(bad / 'speech_head.npy').astype(np.float32)
    head[34] = -3.0 * head[34] - 0.5                                     # eos_token = 34
    np.save(bad / 'speech_head.npy', head.astype(np.float16))
    rep = ot.talker_self_check(compile_talker(str(bad), 'CPU'), compile_talker(ir, 'CPU'))
    assert not rep['ok'] and 'EOS logit z' in rep['reason'] and rep['cos_min'] > 0.999, rep
