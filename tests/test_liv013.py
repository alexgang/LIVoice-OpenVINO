"""LIV-013: Talker ring-wrap prefill in <= 2 pieces (wrap_prefill='split2') vs an unsplit reference, async HiFT in
the upstream-order speech chain (bit-identical audio), Talker max_len comparison helpers, HiFT Snake export
variants (f32 island / cos rewrite) vs torch."""
import json
import subprocess
import sys

import numpy as np
import pytest
import torch

from test_talker_tiny import D, M, CpuGraph, TinyTalker

from export.export_talker import export_talker
from runtime.ov_talker import OVTalkerDecodeGraph, compile_talker


@pytest.fixture(scope='module')
def talker():
    return TinyTalker()


@pytest.fixture(scope='module')
def tk_ir(talker, tmp_path_factory):
    d = tmp_path_factory.mktemp('tk13')
    export_talker(talker, str(d), lens=(1, 4), max_len=M, bridge_len=0, weights='fp16', log=lambda *_: None,
                  dyn_len=5)
    return str(d)


# ------------------------------------------------------------------ (2) ring-wrap prefill split2
SCHED13 = [5, 1, 1, 3, 1, 1, 6, 1, 1, 7, 1, 1, 2, 1, 1, 5, 1, 7, 1, 1, 1, 6, 1, 1, 7, 1]


def _ref_call(ref, x, pos, n, wrapped_piece):
    """Reference without a ring (max_len never reached): ring window = visible_start (see ov_talker module doc)."""
    last = pos + n - 1
    ref.visible_start.fill_(max(0, last - (M - 2)) if (n == 1 or wrapped_piece) else 0)
    return (ref.step(x) if n == 1 else ref.prefill(x)).clone()


@pytest.mark.parametrize('lens', [(1, 4), ('dyn',)], ids=['static', 'dyn'])
def test_split2_equals_unsplit_reference(talker, tk_ir, lens):
    comp = compile_talker(tk_ir, 'CPU', lens=lens)
    ov = OVTalkerDecodeGraph(compiled=comp, ring=True, pin_sos=True, wrap_prefill='split2', on_nan='raise')
    ref = CpuGraph(talker, max_len=256, ring=True, pin_sos=True)          # never wraps in this test
    torch.manual_seed(11)
    pieces = []
    with torch.inference_mode():
        for n in SCHED13:
            x = torch.randn(1, n, D)
            pos = ov.pos
            k0 = sum(ov.stats['steps'].values())
            got = ov.step(x) if n == 1 else ov.prefill(x)
            pieces.append(sum(ov.stats['steps'].values()) - k0)
            if n > 1 and ov.ring and pos + n > M:
                room = max(0, M - pos)
                want = []
                if room:
                    want.append(_ref_call(ref, x[:, :room], pos, room, False))
                rest = n - room
                want.append(_ref_call(ref, x[:, room:], pos + room, rest, True))
                want = torch.cat(want, 1)
            else:
                want = _ref_call(ref, x, pos, n, False)
            torch.testing.assert_close(got, want, atol=3e-3, rtol=3e-3)
            assert ov.pos == ref.pos
    assert ov.pos > 4 * M and ov.stats['wrap_windowed'] >= 5
    if lens == ('dyn',):                       # dyn_len 5: room piece + windowed piece of <= 7 -> at most 3 calls
        wraps = [k for n, k, p in zip(SCHED13, pieces, np.cumsum([0] + SCHED13[:-1])) if n > 1 and p + n > M]
        assert wraps and max(wraps) <= 3


def test_split2_kv_identical_to_steps(talker, tk_ir):
    """After a wrapping prefill both modes leave the same ring contents: every following step is identical."""
    comp = compile_talker(tk_ir, 'CPU', lens=('dyn',))
    a = OVTalkerDecodeGraph(compiled=comp, ring=True, pin_sos=True, wrap_prefill='split2')
    b = OVTalkerDecodeGraph(compiled=comp, ring=True, pin_sos=True, wrap_prefill='steps')
    ref = CpuGraph(talker, max_len=M, ring=True, pin_sos=True)              # upstream ring = 'steps'
    torch.manual_seed(12)
    with torch.inference_mode():
        for n in [4, 1, 1, 1, 1, 1, 1, 1, 1, 6, 1, 1, 1, 7, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]:
            x = torch.randn(1, n, D)
            ha = a.step(x) if n == 1 else a.prefill(x)
            hb = b.step(x) if n == 1 else b.prefill(x)
            hr = (ref.step(x) if n == 1 else ref.prefill(x)).clone()
            torch.testing.assert_close(hb, hr, atol=3e-3, rtol=3e-3)           # 'steps' = upstream, unchanged
            if n == 1:
                torch.testing.assert_close(ha, hb, atol=2e-4, rtol=2e-4)
            else:
                torch.testing.assert_close(ha[:, -1], hb[:, -1], atol=2e-4, rtol=2e-4)   # last query: same window
    assert a.stats['wrap_windowed'] >= 1 and b.stats['wrap_windowed'] == 0


def test_split2_default_from_compiled_and_fallbacks(tk_ir):
    comp = compile_talker(tk_ir, 'CPU', lens=('dyn',))
    assert OVTalkerDecodeGraph(compiled=comp, ring=True, pin_sos=True).wrap_prefill == 'steps'
    comp['wrap_prefill'] = 'split2'
    g = OVTalkerDecodeGraph(compiled=comp, ring=True, pin_sos=True)        # DualGraph standby inherits it
    assert g.wrap_prefill == 'split2'
    with pytest.raises(ValueError):
        OVTalkerDecodeGraph(compiled=comp, ring=True, pin_sos=True, wrap_prefill='bogus')
    g.prefill(torch.randn(1, M - 1, D))
    g.prefill(torch.randn(1, 3, D))                                        # room 1 + windowed 2
    assert g.stats['wrap_windowed'] == 1 and g.pos == M + 2
    g.prefill(torch.randn(1, M, D))                                        # longer than the window: single steps
    assert g.stats['wrap_windowed'] == 1 and g.stats['wrap_prefills'] == 2


def test_talker_worker_wrap_modes(tk_ir):
    import openvino as ov
    from bench import concurrency as cc
    core = ov.Core()
    f32 = {'INFERENCE_PRECISION_HINT': 'f32'}
    res = {}
    for mode in ('steps', 'split2', 'reset'):
        w = cc.TalkerWorker(tk_ir, 'CPU', f32, core, ['dyn'], prefill_every=4, cond_len=5, wrap=mode)
        for _ in range(40):
            w.one()
        res[mode] = w.take()['_prefill']
    assert res['steps']['wrap'] >= 1 and res['steps']['pieces_mean_wrap'] > 3
    assert res['split2']['wrap'] >= 1 and res['split2']['pieces_mean_wrap'] <= 2
    assert res['split2']['wrap_mode'] == 'split2' and res['split2']['resets'] == 0
    assert res['reset']['wrap'] == 0 and res['reset']['resets'] >= 1 and res['reset']['reset_at_wrap'] is True


# ------------------------------------------------------------------ isolated IR memory (HiFT / Flow)
def test_ir_mem_tool_cpu(tmp_path):
    from tiny_cosy import tiny_flow, tiny_hift
    from export.export_flow import export_flow
    from export.export_hift import export_hift
    from test_thinker_tiny import ROOT_M
    hd, fd = tmp_path / 'h', tmp_path / 'f'
    export_hift(tiny_hift(), str(hd), 'fp16', buckets=(64, 128), log=lambda *_: None)
    export_flow(tiny_flow(), str(fd), 'fp16', buckets=(64, 128), log=lambda *_: None)
    for comp, d in (('hift', hd), ('flow', fd)):
        out = tmp_path / f'{comp}.json'
        r = subprocess.run([sys.executable, 'tools/ir_mem.py', '--component', comp, '--ir_dir', str(d), '--devices',
                            'CPU', '--bucket', '64', '--warm', '1', '--out', str(out)], cwd=ROOT_M,
                           capture_output=True, text=True)
        assert r.returncode == 0, (r.stdout + r.stderr)[-3000:]
        j = json.loads(out.read_text(encoding='utf-8'))
        runs = {x['case']: x for x in j['runs']}
        assert set(runs) == {'single', 'all'} and all(x['ok'] for x in runs.values())
        for x in runs.values():
            assert set(x['points']) == {'import', 'plugin', 'read', 'compile', 'infer'} and x['infer_ms']
            assert x['torch_loaded'] is False                                    # OV only, no torch reference
            assert x['points']['compile']['rss_mb'] >= x['points']['import']['rss_mb'] - 50
        assert len(runs['all']['items']) == (2 if comp == 'hift' else 3)          # flow: 2 dit buckets + flow_pre
        assert runs['single']['items'] == ([f'hift_T64'] if comp == 'hift' else ['flow_dit_T64'])
