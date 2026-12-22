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


def test_background_gpu_keepalive_idle_busy_and_stalled_nonblocking():
    from runtime.gpu_keepalive import BackgroundGPUKeepAlive

    ka = GPUKeepAlive(device='CPU', interval_ms=15.0, guard_ms=25.0, rows=4, dim=16)
    bg = BackgroundGPUKeepAlive(ka)
    try:
        bg.start()
        assert bg.is_running is True
        time.sleep(0.08)
        assert ka.pings >= 2

        with bg.busy():
            time.sleep(0.02)
            p0 = ka.pings
            time.sleep(0.08)
            assert ka.pings == p0

        time.sleep(0.08)
        assert ka.pings > p0

        class _StalledReq:
            def __init__(self):
                self.t0 = 0.0
                self.stall_s = 0.20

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
        time.sleep(0.04)
        t0 = time.perf_counter()
        with bg.busy():
            dt_ms = (time.perf_counter() - t0) * 1000.0
        assert dt_ms < 30.0, f'enter_busy blocked for {dt_ms:.1f} ms'
    finally:
        bg.stop()

    assert bg.is_running is False
    st = ka.take_stats()
    assert st['overshoots'] == 0


def test_device_config_and_live_host_keepalive_wiring():
    from runtime import device_config as dc
    from runtime.patch import _OVHostSI

    cfg_ptl = dc.default_config(['CPU', 'GPU.0', 'NPU'])
    assert cfg_ptl['gpu_keepalive_ms'] == 25.0
    assert cfg_ptl['gpu_keepalive_guard_ms'] == 25.0

    cfg_cpu = dc.default_config(['CPU'])
    assert cfg_cpu['gpu_keepalive_ms'] == 0.0

    applied_ptl = dc.apply_preset(cfg_cpu, 'panther_lake_optimal')
    assert applied_ptl['gpu_keepalive_ms'] == 25.0
    applied_cpu = dc.apply_preset(cfg_ptl, 'cpu_only')
    assert applied_cpu['gpu_keepalive_ms'] == 0.0

    disabled, _ = dc.validate_config(
        {'gpu_keepalive_ms': 0.0}, available_ids=['CPU', 'GPU.0', 'NPU'],
    )
    assert disabled['gpu_keepalive_ms'] == 0.0

    events = []

    class _Keeper:
        def busy(self):
            from contextlib import contextmanager

            @contextmanager
            def _cm():
                events.append('enter')
                try:
                    yield
                finally:
                    events.append('exit')

            return _cm()

    class _DummySI:
        def _flow_infer(self, *args, **kwargs):
            events.append('infer')
            return 'ok'

    host = object.__new__(_OVHostSI)
    host._gpu_keeper = _Keeper()
    host._SI = _DummySI()
    res = host._flow_infer(None, None, None, None, None, None, None, None, True, False)
    assert res == 'ok'
    assert events == ['enter', 'infer', 'exit']
