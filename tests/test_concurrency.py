"""LIV-009 bench.concurrency smoke on CPU: tiny Thinker + Talker(dyn) + Flow workers, solo vs concurrent."""
import json
import subprocess
import sys

import torch

from export.export_flow import export_flow
from export.export_talker import export_talker
from export.export_thinker import export_thinker
from test_talker_tiny import TinyTalker
from test_thinker_tiny import ROOT_M, tiny_model
from tiny_cosy import tiny_flow


def test_concurrency_cli(tmp_path):
    th, tk, fl = tmp_path / 'th', tmp_path / 'tk', tmp_path / 'fl'
    export_thinker(tiny_model(), torch.nn.Linear(64, 97, bias=False), str(th), lens=(1, 10), max_len=32,
                   log=lambda *_: None)
    export_talker(TinyTalker(), str(tk), lens=(1, 4), max_len=12, bridge_len=0, weights='fp16', log=lambda *_: None,
                  dyn_len=4)
    export_flow(tiny_flow(), str(fl), 'fp16', buckets=(256, 512, 768), log=lambda *_: None)
    out = tmp_path / 'c.json'
    r = subprocess.run([sys.executable, '-m', 'bench.concurrency', '--thinker_ir', str(th), '--thinker_device', 'CPU',
                        '--talker_ir', str(tk), '--talker_device', 'CPU', '--talker_lens', 'dyn', '--flow_ir', str(fl),
                        '--flow_device', 'CPU', '--seconds', '1', '--warmup', '0.5', '--n1', '3', '--out', str(out)],
                       cwd=ROOT_M, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    j = json.loads(out.read_text(encoding='utf-8'))
    assert set(j['solo']) == {'thinker', 'talker', 'flow'} and j['devices_used'] == dict(thinker='CPU', talker='CPU',
                                                                                          flow='CPU')
    for k in ('thinker.round_ms', 'talker.step_ms', 'flow.call_ms'):
        assert j['slowdown'][k]['factor_p95'] > 0
    assert 'handoff_ms' not in j['solo']['talker']                      # dyn graph: no handoff


def test_concurrency_paced_cli_with_encoder(tmp_path):
    """LIV-010: real-cadence arm (--paced, Talker 25 Hz, chunk-rate workers once per chunk) + encoder@CPU worker,
    per-chunk budget in the json."""
    from test_encoder_tiny import CHUNK_MS, tiny_backend
    from export.export_encoder import export_encoder
    th, tk, en = tmp_path / 'th', tmp_path / 'tk', tmp_path / 'en'
    export_thinker(tiny_model(), torch.nn.Linear(64, 97, bias=False), str(th), lens=(1, 10), max_len=32,
                   log=lambda *_: None)
    export_talker(TinyTalker(), str(tk), lens=(1, 4), max_len=12, bridge_len=0, weights='fp16', log=lambda *_: None,
                  dyn_len=4)
    be, proj = tiny_backend()
    export_encoder(be.encoder, be.adapter, proj, str(en), chunk_ms=CHUNK_MS, weights='fp16', log=lambda *_: None)
    out = tmp_path / 'p.json'
    r = subprocess.run([sys.executable, '-m', 'bench.concurrency', '--thinker_ir', str(th), '--thinker_device', 'CPU',
                        '--talker_ir', str(tk), '--talker_device', 'CPU', '--talker_lens', 'dyn',
                        '--encoder_ir', str(en), '--encoder_device', 'CPU', '--paced', '--chunk_ms', '400',
                        '--allow_chunk_mismatch',
                        '--talker_period_ms', '20', '--seconds', '1.2', '--warmup', '0.3', '--n1', '2',
                        '--out', str(out)], cwd=ROOT_M, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    j = json.loads(out.read_text(encoding='utf-8'))
    assert j['mode'] == 'paced' and j['devices_used']['encoder'] == 'CPU' and j['talker_max_len'] == 12
    assert j['pacing']['talker']['period_ms'] == 20 and j['pacing']['encoder']['period_ms'] == 400
    assert j['pacing']['thinker']['offset_ms'] == 0 and j['pacing']['encoder']['offset_ms'] == 200
    tp = j['solo']['talker']['_pace']
    assert 30 <= tp['calls'] <= 62 and 15 < tp['rate_hz'] <= 51, tp          # paced at 50 Hz, not full speed
    assert j['solo']['encoder']['_pace']['calls'] in (2, 3)                     # 1.2 s at 400 ms, offset 200 ms
    b = j['budget']['concurrent']
    assert b['tokens_per_chunk'] == 10 and set(b['stages']) == {'thinker', 'talker', 'encoder'}
    assert b['device_serial']['CPU']['workers'] == ['thinker', 'talker', 'encoder']
    assert 'encoder.chunk_ms' in j['slowdown'] and 'solo_p50' in j['slowdown']['talker.step_ms']


def test_hift_worker_and_budget(tmp_path):
    """HiftWorker (OVHiFT under BoundedCausalHiFT, here with the tiny torch HiFT) paced, and chunk_budget maths."""
    from bench import concurrency as cc
    from export.export_hift import export_hift
    from tiny_cosy import tiny_hift
    import openvino as ov
    h = tiny_hift()
    d = tmp_path / 'hift'
    export_hift(h, str(d), 'fp16', buckets=(256,), log=lambda *_: None)
    w = cc.HiftWorker(str(d), 'CPU', {'INFERENCE_PRECISION_HINT': 'f32'}, ov.Core(), h, buckets='dyn')
    w.device, w.period = 'CPU', 0.2
    ph = cc.run_phase([w], 0.7)
    assert ph['hift']['feed_ms']['n'] in (3, 4) and ph['hift']['_pace']['period_ms'] == 200
    tk = type('T', (), dict(name='talker', device='GPU.0', prefill_every=40))()
    fl = type('F', (), dict(name='flow', device='GPU.0'))()
    w.device = 'GPU.0'
    phase = dict(talker=dict(step_ms=dict(p95=20.0), prefill_ms=dict(p95=80.0)), flow=dict(call_ms=dict(p95=500.0)),
                 hift=dict(feed_ms=dict(p95=300.0)))
    b = cc.chunk_budget(phase, [tk, fl, w], 1920, 48)
    assert b['stages']['talker']['cost_ms'] == round(48 * 20 + 1.2 * 80, 1)
    assert b['device_serial']['GPU.0']['cost_ms'] == round(960 + 96 + 500 + 300, 1)
    assert b['all_stages_fit'] and b['all_devices_serial_fit']
    b = cc.chunk_budget(phase, [tk, fl, w], 1500, 48)
    assert b['all_stages_fit'] and not b['all_devices_serial_fit']
