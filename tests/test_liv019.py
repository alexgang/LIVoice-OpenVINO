"""LIV-019 unit tests (CPU-only):
1. GPUKeepAlive defaults to async non-blocking pings (`start_async` + `wait_for`)
   and reports `async_ping`, `deferred`, and zero overshoots.
2. When an async ping stalls past the deadline, `sleep_until` returns right on
   time (`overshoots == 0`, `deferred >= 1`) and harvests it in the next gap.
3. bench/concurrency.py defaults `--gpu_keepalive_guard_ms` to 25.0, exposes
   `--gpu_keepalive_sync`, and records `hift_compiled_properties`.
"""
import inspect
import time

from runtime.gpu_keepalive import GPUKeepAlive


def test_gpu_keepalive_async_default_and_stats():
    ka = GPUKeepAlive(device='CPU', interval_ms=15.0, guard_ms=25.0, rows=4, dim=16)
    try:
        assert ka.async_ping is True
        assert ka.sleep(0.12) is False
        st = ka.take_stats()
        assert st['async_ping'] is True
        assert st['pings'] >= 3
        assert st['overshoots'] == 0
        assert st['deferred'] == 0
        assert ka.deferred == 0
    finally:
        ka.close()


def test_gpu_keepalive_async_never_overshoots_on_stalled_ping():
    ka = GPUKeepAlive(device='CPU', interval_ms=15.0, guard_ms=25.0, rows=4, dim=16)

    class _StalledReq:
        def __init__(self):
            self.t0 = 0.0
            self.stall_s = 0.25

        def start_async(self):
            self.t0 = time.perf_counter()

        def wait_for(self, ms):
            rem = (self.t0 + self.stall_s) - time.perf_counter()
            if rem <= 0:
                return True
            if ms > 0:
                time.sleep(min(rem, ms / 1000.0))
            return (time.perf_counter() - self.t0) >= self.stall_s

        def wait(self):
            rem = (self.t0 + self.stall_s) - time.perf_counter()
            if rem > 0:
                time.sleep(rem)

        def infer(self):
            self.start_async()
            self.wait()

    ka.req = _StalledReq()
    t0 = time.perf_counter()
    assert ka.sleep(0.08) is False
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 140.0, f'async keepalive blocked for {elapsed_ms:.1f} ms'
    st1 = ka.take_stats()
    assert st1['overshoots'] == 0
    assert st1['deferred'] >= 1
    assert ka._inflight is True

    # Next idle window harvests the deferred ping cleanly.
    ka.req.stall_s = 0.01
    assert ka.sleep(0.26) is False
    st2 = ka.take_stats()
    assert st2['pings'] >= 1
    assert st2['overshoots'] == 0
    ka.close()


def test_concurrency_liv019_cli_defaults_and_hift_props():
    from bench import concurrency

    src = inspect.getsource(concurrency.main)
    assert "'--gpu_keepalive_guard_ms', type=float, default=25.0" in src
    assert "'--gpu_keepalive_sync'" in src
    assert 'hift_compiled_properties' in src
