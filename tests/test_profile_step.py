"""LIV-003c: bench.profile_step runs end to end on a tiny IR (CPU)."""
import json
import subprocess
import sys

import torch

from export.export_thinker import export_thinker
from test_thinker_tiny import ROOT_M, tiny_model  # noqa: F401


def test_profile_step_cpu(tmp_path):
    m = tiny_model()
    head = torch.nn.Linear(64, 97, bias=False)
    ir = tmp_path / 'ir'
    export_thinker(m, head, str(ir), lens=(1, 10), max_len=32, log=lambda *_: None)
    out = tmp_path / 'p.json'
    r = subprocess.run([sys.executable, '-m', 'bench.profile_step', '--ir_dir', str(ir), '--device', 'CPU',
                        '--L', '1', '10', '--iters', '8', '--out', str(out)], cwd=ROOT_M, capture_output=True,
                       text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    j = json.loads(out.read_text(encoding='utf-8'))
    for L in ('1', '10'):
        d = j['L'][L]
        assert d['infer_feeds_ms']['n'] == 8 and d['infer_preset_ms']['n'] == 8
        assert d['state_bytes']['inputs'] > 0 and d['state_bytes']['outputs'] > 0
        assert 'perf_by_type' in d['perf'] and d['perf']['perf_total_ms_per_step'] > 0
