"""Idle-only GPU keepalive helper (LIV-017 / LIV-018).

On Intel iGPU (Panther Lake GPU.0), idle gaps >= ~100-200 ms between Talker
prefills/steps allow the device to enter a deep idle / low-clock state, causing
the next cond prefill to pay a ~450-520 ms wakeup penalty (LIV-013
`gap_factor = 7.24x`; LIV-015 K2560 & LIV-016 L2 outlier spikes).

LIV-018 fixes:
- High-priority GPU compile defaults (`GPU_HOST_TASK_PRIORITY=HIGH`,
  `GPU_QUEUE_THROTTLE=HIGH`) with fallback to `PERFORMANCE_HINT=LATENCY` if a
  device rejects either property.
- Deadline guard (`guard_ms`): stop issuing synchronous pings within `guard_ms`
  of the next deadline so a stalled driver wakeup ping cannot overshoot and
  delay the upcoming WRITE.
- Per-ping latency percentiles (`ping_p50_ms`, `ping_p95_ms`, `ping_max_ms`,
  `pings_gt_50ms`) and deadline overshoot counters (`overshoots`,
  `overshoot_max_ms`).
"""
import threading
import time
from contextlib import contextmanager


class GPUKeepAlive:
    def __init__(self, device='GPU.0', core=None, interval_ms=50.0, config=None, rows=16, dim=512,
                 guard_ms=0.0, async_ping=True):
        import numpy as np
        import openvino as ov
        from openvino import opset13 as ops

        self.device = device
        self.interval_ms = float(interval_ms)
        self.interval_s = max(0.005, float(interval_ms) / 1000.0)
        self.guard_ms = max(0.0, float(guard_ms))
        self.guard_s = self.guard_ms / 1000.0
        self._eff_guard_s = max(0.002, self.guard_s)
        self.async_ping = bool(async_ping)
        self._inflight = False
        self._inflight_t0 = 0.0
        self.deferred = 0
        self.rows = int(rows)
        self.dim = int(dim)
        self.pings = 0
        self.ping_sec = 0.0
        self._ping_dts = []
        self.overshoots = 0
        self.overshoot_max_s = 0.0

        p = ops.parameter([self.rows, self.dim], ov.Type.f32, name='x')
        w = ops.constant((np.ones((self.dim, self.dim), dtype=np.float32) * (1.0 / self.dim)))
        mm = ops.matmul(p, w, False, False)
        rl = ops.relu(mm)
        res = ops.result(rl, name='y')
        model = ov.Model([res], [p], 'gpu_keepalive')

        core = core or ov.Core()
        if config is None:
            if str(device).upper().startswith('GPU'):
                cfg = {
                    'PERFORMANCE_HINT': 'LATENCY',
                    'GPU_HOST_TASK_PRIORITY': 'HIGH',
                    'GPU_QUEUE_THROTTLE': 'HIGH',
                }
            else:
                cfg = {'PERFORMANCE_HINT': 'LATENCY'}
        else:
            cfg = dict(config)
        t0 = time.perf_counter()
        try:
            self.compiled = core.compile_model(model, device, cfg)
        except Exception:                                   # noqa: BLE001
            cfg = {'PERFORMANCE_HINT': 'LATENCY'}
            self.compiled = core.compile_model(model, device, cfg)
        self.compile_config = {k: str(v) for k, v in cfg.items()}
        self.compile_sec = round(time.perf_counter() - t0, 2)
        self.req = self.compiled.create_infer_request()
        self._tensor = ov.Tensor(np.ones((self.rows, self.dim), dtype=np.float32) * 0.01)
        self.req.set_input_tensor(self._tensor)

    def _record_ping_dt(self, dt):
        self.pings += 1
        self.ping_sec += dt
        self._ping_dts.append(dt)

    def _poll_inflight(self, timeout_s, stop=None):
        """Poll an in-flight async ping up to timeout_s. Returns True if completed."""
        if not self._inflight:
            return True
        t_end = time.perf_counter() + max(0.0, float(timeout_s))
        while self._inflight:
            if stop is not None and stop.is_set():
                return False
            rem_s = t_end - time.perf_counter()
            if rem_s <= 0:
                if self.req.wait_for(0):
                    dt = time.perf_counter() - self._inflight_t0
                    self._inflight = False
                    self._record_ping_dt(dt)
                    return True
                return False
            step_ms = max(1, min(20, int(rem_s * 1000.0) or 1))
            if self.req.wait_for(step_ms):
                dt = time.perf_counter() - self._inflight_t0
                self._inflight = False
                self._record_ping_dt(dt)
                return True
        return True

    def ping(self):
        if self._inflight:
            try:
                self.req.wait()
                self._record_ping_dt(time.perf_counter() - self._inflight_t0)
            finally:
                self._inflight = False
        t0 = time.perf_counter()
        self.req.infer()
        dt = time.perf_counter() - t0
        self._record_ping_dt(dt)
        return dt

    def sleep_until(self, deadline, stop=None):
        """Sleep until perf_counter() reaches deadline, pinging during idle intervals.

        In async mode (`async_ping=True`, default), pings use `start_async()` +
        bounded `wait_for()` so a stalled driver wakeup can never overshoot the
        deadline — unfinished pings are deferred to the next idle gap.
        Returns True if stop event was set before deadline, else False.
        """
        g = self._eff_guard_s
        if self._inflight:
            rem0 = deadline - time.perf_counter()
            if rem0 <= 0 or not self._poll_inflight(max(0.0, rem0), stop=stop):
                if stop is not None and stop.is_set():
                    return True
                self.deferred += 1
                return False
        while True:
            if stop is not None and stop.is_set():
                return True
            rem = deadline - time.perf_counter()
            if rem <= 0:
                return False
            if rem <= g or rem <= self.interval_s:
                if stop is not None:
                    return bool(stop.wait(rem))
                time.sleep(rem)
                return False
            wait_s = min(self.interval_s, rem - g)
            if wait_s > 0:
                if stop is not None:
                    if stop.wait(wait_s):
                        return True
                else:
                    time.sleep(wait_s)
            if time.perf_counter() < deadline - g:
                if self.async_ping:
                    self._inflight_t0 = time.perf_counter()
                    self.req.start_async()
                    self._inflight = True
                    rem_after = max(0.0, deadline - time.perf_counter())
                    if not self._poll_inflight(rem_after, stop=stop):
                        if stop is not None and stop.is_set():
                            return True
                        self.deferred += 1
                        return False
                else:
                    self.ping()
                    ov = time.perf_counter() - deadline
                    if ov > 0:
                        self.overshoots += 1
                        if ov > self.overshoot_max_s:
                            self.overshoot_max_s = ov

    def sleep(self, seconds, stop=None):
        return self.sleep_until(time.perf_counter() + float(seconds), stop=stop)

    def close(self):
        if self._inflight:
            try:
                self.req.wait()
                self._record_ping_dt(time.perf_counter() - self._inflight_t0)
            except Exception:                               # noqa: BLE001
                pass
            finally:
                self._inflight = False

    stop = close

    def take_stats(self):
        import numpy as np

        n, sec = self.pings, self.ping_sec
        dts = self._ping_dts
        ovs, ov_max = self.overshoots, self.overshoot_max_s
        deferred = self.deferred
        self.pings = 0
        self.ping_sec = 0.0
        self._ping_dts = []
        self.overshoots = 0
        self.overshoot_max_s = 0.0
        self.deferred = 0
        arr = np.asarray(dts, dtype=np.float64) * 1000.0 if dts else None
        return dict(
            device=self.device,
            interval_ms=round(self.interval_ms, 2),
            guard_ms=round(self.guard_ms, 2),
            async_ping=self.async_ping,
            deferred=int(deferred),
            rows=self.rows,
            dim=self.dim,
            compile_config=self.compile_config,
            pings=n,
            ping_sec=round(sec, 4),
            ping_ms_mean=round(sec * 1000.0 / n, 3) if n else None,
            ping_p50_ms=round(float(np.percentile(arr, 50)), 3) if arr is not None else None,
            ping_p95_ms=round(float(np.percentile(arr, 95)), 3) if arr is not None else None,
            ping_max_ms=round(float(arr.max()), 3) if arr is not None else None,
            pings_gt_50ms=int(sum(1 for x in dts if x > 0.050)),
            overshoots=int(ovs),
            overshoot_max_ms=round(ov_max * 1000.0, 2) if ovs else 0.0,
        )


class BackgroundGPUKeepAlive:
    """Idle-only background wrapper around GPUKeepAlive for live streaming sessions.

    - `enter_busy()` never blocks on driver pings (only increments depth under a lock).
    - While idle (`busy_depth == 0`), sleeps `interval_s` then submits a non-blocking
      async ping (`start_async` + short `wait_for` poll); unfinished pings stay
      in-flight and are harvested on the next idle tick or `close()`.
    """

    def __init__(self, keepalive: GPUKeepAlive):
        self.ka = keepalive
        self._cond = threading.Condition()
        self._running = False
        self._busy_depth = 0
        self._thread = None

    @property
    def is_running(self) -> bool:
        t = self._thread
        return self._running and t is not None and t.is_alive()

    def start(self):
        with self._cond:
            if self._running and self._thread is not None and self._thread.is_alive():
                return
            self._running = True
            self._thread = threading.Thread(
                target=self._loop, name='gpu-keepalive', daemon=True,
            )
            self._thread.start()

    def stop(self, timeout: float = 2.0):
        with self._cond:
            self._running = False
            self._cond.notify_all()
            t = self._thread
        if t is not None and t is not threading.current_thread():
            t.join(timeout=timeout)
        with self._cond:
            alive = self._thread is not None and self._thread.is_alive()
            if not alive:
                self._thread = None
        if not alive:
            try:
                self.ka.close()
            except Exception:                               # noqa: BLE001
                pass

    close = stop

    def enter_busy(self):
        with self._cond:
            self._busy_depth += 1

    def exit_busy(self):
        with self._cond:
            if self._busy_depth > 0:
                self._busy_depth -= 1
            if self._busy_depth == 0:
                self._cond.notify_all()

    @contextmanager
    def busy(self):
        self.enter_busy()
        try:
            yield
        finally:
            self.exit_busy()

    def _loop(self):
        ka = self.ka
        try:
            while True:
                with self._cond:
                    while self._running and self._busy_depth > 0:
                        self._cond.wait()
                    if not self._running:
                        return
                    self._cond.wait(timeout=ka.interval_s)
                    if not self._running or self._busy_depth > 0:
                        continue
                if ka._inflight:
                    try:
                        ka._poll_inflight(0.0)
                    except Exception:                       # noqa: BLE001
                        pass
                    continue
                if ka.async_ping:
                    try:
                        ka._inflight_t0 = time.perf_counter()
                        ka.req.start_async()
                        ka._inflight = True
                        poll_s = min(0.005, max(0.001, ka.interval_s * 0.25))
                        if not ka._poll_inflight(poll_s):
                            ka.deferred += 1
                    except Exception:                       # noqa: BLE001
                        ka._inflight = False
                else:
                    try:
                        ka.ping()
                    except Exception:                       # noqa: BLE001
                        pass
        finally:
            try:
                ka.close()
            except Exception:                               # noqa: BLE001
                pass
