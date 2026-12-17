"""Tiny-config parity: OV stateless Thinker steps vs upstream Qwen3_5StaticRunner (CPU, fp32).

Covers: L=1/L=10 graphs, end-padding (L=9 as padded 10), arbitrary lengths, ring wrap-around with
eviction, reset, and the lm_head graph. No real weights needed.
"""
import numpy as np
import pytest
import torch

from model.qwen3_5_compat import Qwen3_5TextCompatConfig, Qwen3_5CompatTextModel
from model.qwen3_5_static import Qwen3_5StaticRunner

from export.export_thinker import export_thinker
from export.thinker_step import ThinkerStepOV, recurrent_delta_rule
from runtime.ov_thinker import OVStaticThinker, OVLmHead, compile_thinker
from runtime.state_bank import StateBank

M = 32
ROOT_M = __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))


def tiny_model(seed=0):
    torch.manual_seed(seed)
    cfg = Qwen3_5TextCompatConfig(
        vocab_size=97, hidden_size=64, intermediate_size=96, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, head_dim=32, full_attention_interval=2,
        linear_conv_kernel_dim=4, linear_key_head_dim=8, linear_value_head_dim=8,
        linear_num_key_heads=2, linear_num_value_heads=4, partial_rotary_factor=0.25)
    m = Qwen3_5CompatTextModel(cfg).eval()
    with torch.no_grad():                    # non-trivial norms / decay so bugs show up
        for name, p in m.named_parameters():
            if 'norm' in name and p.dim() == 1:
                p.normal_(0, 0.2)
            if name.endswith('A_log'):
                p.uniform_(-2, 1)
    return m


@pytest.fixture(scope='module')
def model():
    return tiny_model()


@pytest.fixture(scope='module', params=[('split', 'matmul'), ('concat', 'mul')], ids=['v4', 'v3'])
def ir_dir(model, tmp_path_factory, request):
    d = tmp_path_factory.mktemp('thinker_ir')
    head = torch.nn.Linear(64, 97, bias=False)
    torch.manual_seed(1)
    head.weight.data.normal_(0, 0.1)
    export_thinker(model, head, str(d), lens=(1, 10), max_len=M, log=lambda *_: None,
                   attn_impl=request.param[0], delta_impl=request.param[1])
    return str(d), head


# Lengths exercise: prompt prefill (>10), 10, 9 (padded), 1s, odd remainders, and > M total (wrap).
SCHEDULE = [13, 10, 1, 1, 9, 1, 3, 10, 1, 1, 1, 10, 9, 2, 1, 10, 1, 7, 10, 1, 1]


def _ref_runner(model):
    return Qwen3_5StaticRunner(model, max_len=M, graph_lens=(), ring=True)


def test_recurrent_matches_transformers():
    from transformers.models.qwen3_next import modeling_qwen3_next as qn
    torch.manual_seed(0)
    q, k = torch.randn(1, 5, 4, 8), torch.randn(1, 5, 4, 8)
    v, g, b = torch.randn(1, 5, 4, 8), -torch.rand(1, 5, 4), torch.rand(1, 5, 4)
    s0 = torch.randn(1, 4, 8, 8)
    ref, rs = qn.torch_recurrent_gated_delta_rule(q, k, v, g=g, beta=b, initial_state=s0,
                                                  output_final_state=True, use_qk_l2norm_in_kernel=True)
    for impl in ('mul', 'matmul'):
        out, s = recurrent_delta_rule(q, k, v, g, b, s0, impl)
        torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(s, rs, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize('impl', [('concat', 'mul'), ('split', 'matmul'), ('split', 'mul'), ('concat', 'matmul')])
def test_torch_step_with_bank_matches_upstream(model, impl):
    """The export wrapper + CPU StateBank, executed in torch, equals upstream static runner."""
    from export.export_thinker import build_meta
    step = ThinkerStepOV(model, M, attn_impl=impl[0], delta_impl=impl[1]).eval()
    bank = StateBank(build_meta(model, M, (1, 10)))
    ref = _ref_runner(model)
    torch.manual_seed(2)
    for n in SCHEDULE:
        x = torch.randn(1, n, 64) * 0.5
        want = ref(x).clone()
        got = []
        for s in range(0, n, 10):
            xs = x[:, s:s + 10]
            nv = xs.shape[1]
            L = 10 if nv > 1 else 1
            feeds = bank.step_inputs(L, nv)
            if nv < L:
                xs = torch.cat([xs, torch.zeros(1, L - nv, 64)], 1)
            args = [xs, torch.from_numpy(feeds['cos']), torch.from_numpy(feeds['sin']),
                    torch.from_numpy(feeds['mask']), torch.from_numpy(feeds['valid']),
                    torch.from_numpy(feeds['conv_idx'])]
            st = bank.state_inputs()
            args += [torch.from_numpy(st[k]) for k in step.input_names()[6:]]
            with torch.no_grad():
                outs = step(*args)
            outs = {k: v.numpy() for k, v in zip(step.output_names(), outs)}
            bank.commit(outs, nv)
            got.append(torch.from_numpy(outs['hidden'][:, :nv]))
        torch.testing.assert_close(torch.cat(got, 1), want, atol=2e-4, rtol=2e-4)
    assert bank.pos == ref.pos > M


@pytest.mark.parametrize('pad_min', [4, 99])
def test_ov_cpu_matches_upstream(model, ir_dir, pad_min):
    d, _ = ir_dir
    th = OVStaticThinker(d, device='CPU', pad_min=pad_min, config={'INFERENCE_PRECISION_HINT': 'f32'})
    ref = _ref_runner(model)
    torch.manual_seed(3)
    worst = 0.0
    for n in SCHEDULE:
        x = torch.randn(1, n, 64) * 0.5
        want = ref(x).clone()
        got = th(x)
        worst = max(worst, (got - want).abs().max().item())
        torch.testing.assert_close(got, want, atol=2e-3, rtol=2e-3)
    assert th.pos == ref.pos > M
    if pad_min == 4:
        assert th.stats['padded'] > 0
    # reset returns to the initial state
    th.reset()
    ref.reset()
    x = torch.randn(1, 10, 64)
    torch.testing.assert_close(th(x), ref(x).clone(), atol=2e-3, rtol=2e-3)


def test_two_runners_share_compiled(model, ir_dir):
    """DualStatic needs two independent states on the same compiled models."""
    d, _ = ir_dir
    comp = compile_thinker(d, 'CPU', config={'INFERENCE_PRECISION_HINT': 'f32'})
    a, b = OVStaticThinker(compiled=comp), OVStaticThinker(compiled=comp)
    x = torch.randn(1, 10, 64)
    ha = a(x)
    b(torch.randn(1, 7, 64))
    b.reset()
    torch.testing.assert_close(b(x), ha, atol=1e-5, rtol=1e-5)
    assert a.pos == 10 and b.pos == 10


def test_lm_head(ir_dir):
    d, head = ir_dir
    lm = OVLmHead(d, 'CPU', config={'INFERENCE_PRECISION_HINT': 'f32'})
    h = torch.randn(64)
    torch.testing.assert_close(lm(h), head(h).detach(), atol=1e-3, rtol=1e-3)
