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
