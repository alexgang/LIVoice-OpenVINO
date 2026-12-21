"""LIV-017 unit tests (CPU-only):
1. GPUKeepAlive compiles & pings on CPU, sleeps with periodic pings, respects stop event, resets stats.
2. Worker integrates idle_gap_ms, keepalive pings during pacing waits, and record_trace cleanup in take().
3. CLI flags exist in bench/concurrency.py and bench/talker_prefill_diag.py.
4. tools/asr_roundtrip.py handles Japanese character CER and mmx-cli backend JSON parsing.
"""
import inspect
import json
import subprocess
import threading
import time
from types import SimpleNamespace

from bench.concurrency import Worker, run_phase
from runtime.gpu_keepalive import GPUKeepAlive
from tools.asr_roundtrip import error_rate, transcribe_mmx, units


def test_gpu_keepalive_cpu_ping_and_sleep():
    ka = GPUKeepAlive(device='CPU', interval_ms=25.0, rows=4, dim=16)
    dt = ka.ping()
    assert dt > 0
    assert ka.pings == 1

    stopped = ka.sleep(0.11)
    assert stopped is False
    assert ka.pings >= 3

    ev = threading.Event()
    ev.set()
    t0 = time.perf_counter()
    assert ka.sleep(1.0, stop=ev) is True
    assert time.perf_counter() - t0 < 0.1

    st = ka.take_stats()
    assert st['device'] == 'CPU'
    assert st['pings'] >= 3
    assert st['ping_ms_mean'] is not None and st['ping_ms_mean'] > 0
    assert ka.pings == 0 and ka.ping_sec == 0.0


def test_worker_idle_gap_keepalive_and_trace():
    class DummyWorker(Worker):
        name = 'dummy'
        device = 'CPU'

        def one(self):
            time.sleep(0.01)

    w = DummyWorker()
    w.period = 0.10
    w.keepalive = GPUKeepAlive(device='CPU', interval_ms=25.0, rows=4, dim=16)
    w.record_trace = True
    out = run_phase([w], 0.33)['dummy']
    assert out['idle_gap_ms']['n'] >= 2
    assert out['_keepalive']['pings'] >= 2
    assert out['_trace'] == []
    assert w._last_end is None
    assert w._last_gap_s is None


def test_cli_flags_liv017():
    from bench import concurrency, talker_prefill_diag

    c_src = inspect.getsource(concurrency.main)
    for tok in ('--gpu_keepalive_ms', '--gpu_keepalive_dim', '--trace', 'encoder_compiled_properties'):
        assert tok in c_src, f'missing {tok} in concurrency.main'

    d_src = inspect.getsource(talker_prefill_diag.main)
    for tok in ('--keepalive_ms', '--keepalive_dim', '--config'):
        assert tok in d_src, f'missing {tok} in talker_prefill_diag.main'


def test_asr_roundtrip_ja_units_and_mmx_backend(monkeypatch):
    assert units('日本語テスト', 'ja') == ['日', '本', '語', 'テ', 'ス', 'ト']
    assert error_rate('日本語テスト', '日本語テスト', 'ja') == 0.0
    assert error_rate('日本語テスx', '日本語テスト', 'ja') == round(1 / 6, 4)

    seen = {}

    def fake_run(cmd, capture_output, text, encoding, timeout):
        seen['cmd'] = cmd
        return SimpleNamespace(returncode=0, stdout=json.dumps({'text': 'hello world'}), stderr='')

    monkeypatch.setattr(subprocess, 'run', fake_run)
    assert transcribe_mmx('dummy.wav', 'en') == 'hello world'
    assert 'transcribe' in seen['cmd']
    assert '--language' in seen['cmd']
    assert 'en' in seen['cmd']
