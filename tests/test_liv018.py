"""LIV-018 unit tests (CPU-only):
1. GPUKeepAlive deadline guard skips pings when remaining sleep <= guard_ms and reports
   per-ping latency percentiles, pings_gt_50ms, overshoots, and compile_config.
2. bench/concurrency.py exposes --gpu_keepalive_guard_ms and gap_pings trace field, and
   dummy Worker pacing reports idle_gap_ms, _keepalive percentiles, and zero overshoots.
"""
import inspect
import time

from bench.concurrency import SpeechChainWorker, Worker, run_phase
from runtime.gpu_keepalive import GPUKeepAlive


def test_gpu_keepalive_guard_prevents_late_pings_and_records_percentiles():
    ka = GPUKeepAlive(device='CPU', interval_ms=15.0, guard_ms=60.0, rows=4, dim=16)
    assert ka.sleep(0.05) is False
    assert ka.pings == 0

    assert ka.sleep(0.14) is False
    assert ka.pings >= 3

    st = ka.take_stats()
    assert st['guard_ms'] == 60.0
    assert st['compile_config']
    assert st['ping_p50_ms'] is not None
    assert st['ping_p95_ms'] is not None
    assert st['ping_max_ms'] is not None
    assert 'pings_gt_50ms' in st
    assert 'overshoots' in st
    assert 'overshoot_max_ms' in st
    assert ka.pings == 0 and ka._ping_dts == [] and ka.overshoots == 0


def test_concurrency_guard_cli_and_gap_pings():
    from bench import concurrency

    c_src = inspect.getsource(concurrency.main)
    assert '--gpu_keepalive_guard_ms' in c_src
    sp_src = inspect.getsource(SpeechChainWorker.one)
    assert 'gap_pings' in sp_src

    class DummyWorker(Worker):
        name = 'dummy'
        device = 'CPU'

        def one(self):
            time.sleep(0.01)

    w = DummyWorker()
    w.period = 0.14
    w.keepalive = GPUKeepAlive(device='CPU', interval_ms=15.0, guard_ms=50.0, rows=4, dim=16)
    out = run_phase([w], 0.35)['dummy']
    assert out['idle_gap_ms']['n'] >= 1
    ka = out['_keepalive']
    assert ka['pings'] >= 2
    assert ka['overshoots'] == 0
    assert ka['ping_p95_ms'] is not None
