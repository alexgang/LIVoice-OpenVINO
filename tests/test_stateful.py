"""LIV-005: stateful Thinker graphs (KV scattered in-graph, all states as ReadValue/Assign) vs upstream."""
import json
import subprocess
import sys

import pytest
import torch

from export.export_thinker import export_thinker
from runtime.ov_thinker import OVStatefulThinker, compile_thinker, make_thinker
from test_thinker_tiny import M, ROOT_M, SCHEDULE, _ref_runner, tiny_model

F32 = {'INFERENCE_PRECISION_HINT': 'f32'}


@pytest.fixture(scope='module')
def model():
    return tiny_model()


@pytest.fixture(scope='module', params=[('split', 'matmul'), ('concat', 'mul')], ids=['v4', 'v3'])
def sf_dir(model, tmp_path_factory, request):
    d = tmp_path_factory.mktemp('thinker_sf')
    head = torch.nn.Linear(64, 97, bias=False)
    meta = export_thinker(model, head, str(d), lens=(1, 10), max_len=M, log=lambda *_: None, stateful=True,
                          attn_impl=request.param[0], delta_impl=request.param[1])
    assert meta['kv_mode'] == 'stateful' and meta['kv_slots'] == M + 1
    return str(d)


def test_stateful_graph_has_only_step_inputs(sf_dir):
    import openvino as ov
    m = ov.Core().read_model(f'{sf_dir}/thinker_L10.xml')
    names = {sorted(p.get_names())[0] for p in m.inputs}
    assert names == {'x', 'cos', 'sin', 'mask', 'valid', 'conv_idx', 'slots'}
    assert [sorted(p.get_names())[0] for p in m.outputs] == ['hidden']
    assert len(m.get_sinks()) > 0


@pytest.mark.parametrize('pad_min', [4, 99])
def test_stateful_matches_upstream(model, sf_dir, pad_min):
    comp = compile_thinker(sf_dir, 'CPU', config=F32)
    th = make_thinker(comp, pad_min=pad_min)
    assert isinstance(th, OVStatefulThinker)
    ref = _ref_runner(model)
    torch.manual_seed(3)
    for n in SCHEDULE:
        x = torch.randn(1, n, 64) * 0.5
        torch.testing.assert_close(th(x), ref(x).clone(), atol=2e-3, rtol=2e-3)
    assert th.pos == ref.pos > M
    assert th.stats['handoffs'] > 0
    if pad_min == 4:
        assert th.stats['padded'] > 0
    th.reset()
    ref.reset()
    x = torch.randn(1, 10, 64)
    torch.testing.assert_close(th(x), ref(x).clone(), atol=2e-3, rtol=2e-3)
    x = torch.randn(1, 1, 64)
    torch.testing.assert_close(th(x), ref(x).clone(), atol=2e-3, rtol=2e-3)


def test_stateful_runners_independent(sf_dir):
    comp = compile_thinker(sf_dir, 'CPU', config=F32)
    a, b = make_thinker(comp), make_thinker(comp)
    x = torch.randn(1, 10, 64)
    ha = a(x)
    b(torch.randn(1, 7, 64))
    b.reset()
    torch.testing.assert_close(b(x), ha, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(a(torch.ones(1, 1, 64)), b(torch.ones(1, 1, 64)), atol=1e-5, rtol=1e-5)


def test_profile_step_stateful(sf_dir, tmp_path):
    out = tmp_path / 'p.json'
    r = subprocess.run([sys.executable, '-m', 'bench.profile_step', '--ir_dir', sf_dir, '--device', 'CPU',
                        '--L', '1', '10', '--iters', '6', '--out', str(out)], cwd=ROOT_M, capture_output=True,
                       text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    j = json.loads(out.read_text(encoding='utf-8'))
    assert j['L']['1']['state_bytes'] == {'inputs': 0, 'outputs': 0}
