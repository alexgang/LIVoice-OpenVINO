"""Smoke: quantize the tiny Thinker IR and run bench.g1_thinker on CPU against a fake golden."""
import json
import subprocess
import sys

import numpy as np
import torch

from model.qwen3_5_static import Qwen3_5StaticRunner

from bench.golden import g1_profile
from export.export_thinker import export_thinker
from export.quantize import quantize_thinker
from test_thinker_tiny import ROOT_M, tiny_model  # noqa: F401


def test_g1_profile():
    lens = [40, 10, 1, 1, 1, 9, 10, 1, 5, 10, 1, 1]
    steps = g1_profile(lens, resets=[0, 8])
    assert steps == [dict(L=10, n1=3), dict(L=9, n1=0), dict(L=10, n1=1), dict(L=10, n1=2)]


def test_quantize_and_g1(tmp_path):
    m = tiny_model()
    head = torch.nn.Linear(64, 97, bias=False)
    src, dst, gold = tmp_path / 'fp16', tmp_path / 'int8', tmp_path / 'golden'
    export_thinker(m, head, str(src), lens=(1, 10), max_len=32, log=lambda *_: None)
    quantize_thinker(str(src), str(dst), mode='int8_asym', head='int8_asym')
    # fake golden in the LIV-002 format
    gold.mkdir()
    ref = Qwen3_5StaticRunner(m, max_len=32, graph_lens=(), ring=True)
    torch.manual_seed(0)
    d, idx = {}, []
    for i, n in enumerate([12, 10, 1, 1, 9, 1, 10, 1]):
        x = torch.randn(1, n, 64) * 0.5
        h = ref(x).clone()
        d[f'x_{i:04d}'], d[f'h_{i:04d}'] = x.numpy(), h.numpy()
        idx.append(head(h[0, -1]).detach().topk(20).indices.numpy())
    d['resets'] = np.array([0])
    np.savez(gold / 'thinker_t1.npz', **d)
    np.savez(gold / 'lmhead_t1.npz', idx=np.stack(idx), val=np.zeros((len(idx), 20), np.float32))
    (gold / 'g1_profile.json').write_text(json.dumps(dict(n1_per_step=dict(p50=1, p95=2))))
    out = tmp_path / 'g1.json'
    r = subprocess.run([sys.executable, '-m', 'bench.g1_thinker', '--ir_dir', str(dst), '--device', 'CPU',
                        '--golden', str(gold), '--out', str(out), '--rounds', '5'],
                       cwd=ROOT_M, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    res = json.loads(out.read_text())
    assert res['g1_estimate']['G1'] in ('PASS', 'FAIL')
    assert res['speed']['wrapped']
    acc = res['accuracy']['t1']
    assert acc['cos_min'] > 0.99, acc
    assert acc['top1_agree'] >= 0.75, acc


def test_export_in_memory_int8(tmp_path):
    """LIV-004 --weights: compressed IR straight from export, no FP16 intermediate; still matches upstream."""
    from runtime.ov_thinker import OVStaticThinker
    m = tiny_model()
    head = torch.nn.Linear(64, 97, bias=False)
    d = tmp_path / 'int8'
    meta = export_thinker(m, head, str(d), lens=(1, 10), max_len=32, log=lambda *_: None, weights='int8_asym')
    assert meta['weights']['in_memory'] and meta['attn_impl'] == 'split'
    th = OVStaticThinker(str(d), device='CPU', config={'INFERENCE_PRECISION_HINT': 'f32'})
    ref = Qwen3_5StaticRunner(m, max_len=32, graph_lens=(), ring=True)
    torch.manual_seed(5)
    for n in [12, 10, 1, 1, 9]:
        x = torch.randn(1, n, 64) * 0.5
        a, b = th(x), ref(x).clone()
        c = torch.nn.functional.cosine_similarity(a.reshape(-1, 64), b.reshape(-1, 64)).min().item()
        assert c > 0.99, c
