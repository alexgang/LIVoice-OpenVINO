"""LIV-016 unit tests (CPU-only):
1. bench.golden writes chunk_ms into g1_profile.json and g1_thinker treats 2560==2560 as non-synthetic.
2. export.export_talker supports int4_asym / int4_sym with group_size metadata (bridge kept at int8_asym) and runs
   finitely with high cosine vs torch CpuGraph.
"""
import inspect
import json

import pytest
import torch

from test_talker_tiny import D, M, CpuGraph, TinyTalker

from export.export_talker import export_talker
from runtime.ov_talker import OVTalkerDecodeGraph, compile_talker


def test_golden_writes_chunk_ms_and_g1_not_synthetic():
    from bench import golden
    from bench.g1_thinker import scale_steps_for_chunk

    src = inspect.getsource(golden.main)
    assert 'chunk_ms=int(a.chunk_ms)' in src

    steps = [dict(L=33, n1=16), dict(L=34, n1=24)]
    out, synth, note = scale_steps_for_chunk(steps, 2560, 2560)
    assert out == steps and synth is False and note is None


@pytest.mark.parametrize('mode', ['int4_asym', 'int4_sym'])
def test_export_talker_int4_parity(tmp_path, mode):
    talker = TinyTalker()
    out_dir = tmp_path / f'tk_{mode}'
    meta = export_talker(talker, str(out_dir), lens=(1, 4), max_len=M, bridge_len=4, weights=mode,
                         group_size=-1, log=lambda *_: None, dyn_len=5)
    saved = json.loads((out_dir / 'talker_meta.json').read_text(encoding='utf-8'))
    assert saved['weights']['mode'] == mode
    assert saved['weights']['group_size'] == -1
    assert saved['bridge']['weights'] == 'int8_asym'
    assert meta['weights'] == saved['weights']

    comp = compile_talker(str(out_dir), 'CPU', lens=('dyn',))
    ov = OVTalkerDecodeGraph(compiled=comp, ring=True, pin_sos=True, wrap_prefill='split2', on_nan='raise')
    ref = CpuGraph(talker, max_len=M, ring=True, pin_sos=True)
    torch.manual_seed(16)
    cos_vals = []
    with torch.inference_mode():
        for n in [4, 1, 1, 1, 3, 1, 1]:
            x = torch.randn(1, n, D)
            got = ov.step(x) if n == 1 else ov.prefill(x)
            want = (ref.step(x) if n == 1 else ref.prefill(x)).clone()
            assert torch.isfinite(got).all()
            c = torch.nn.functional.cosine_similarity(got.reshape(-1, D), want.reshape(-1, D), dim=-1)
            cos_vals.append(float(c.min()))
    assert min(cos_vals) > 0.90, f'{mode} cos_min={min(cos_vals):.4f}'
