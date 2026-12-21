"""Idle-only GPU keepalive helper (LIV-017).

On Intel iGPU (Panther Lake GPU.0), idle gaps >= ~100-200 ms between Talker
prefills/steps allow the device to enter a deep idle / low-clock state, causing
the next cond prefill to pay a ~450-520 ms wakeup penalty (LIV-013
`gap_factor = 7.24x`; LIV-015 K2560 & LIV-016 L2 outlier spikes).

`GPUKeepAlive` compiles a minimal in-memory OpenVINO MatMul+Relu graph on the
target device and pings it ONLY while a worker is idle-sleeping between paced
deadlines (never during active inference).
"""
import time


class GPUKeepAlive:
    def __init__(self, device='GPU.0', core=None, interval_ms=50.0, config=None, rows=16, dim=512):
        import numpy as np
        import openvino as ov
        from openvino import opset13 as ops

        self.device = device
        self.interval_ms = float(interval_ms)
        self.interval_s = max(0.005, float(interval_ms) / 1000.0)
        self.rows = int(rows)
        self.dim = int(dim)
        self.pings = 0
        self.ping_sec = 0.0

        p = ops.parameter([self.rows, self.dim], ov.Type.f32, name='x')
        w = ops.constant((np.ones((self.dim, self.dim), dtype=np.float32) * (1.0 / self.dim)))
        mm = ops.matmul(p, w, False, False)
        rl = ops.relu(mm)
        res = ops.result(rl, name='y')
        model = ov.Model([res], [p], 'gpu_keepalive')

        core = core or ov.Core()
        cfg = dict(config or {'PERFORMANCE_HINT': 'LATENCY'})
        t0 = time.perf_counter()
        self.compiled = core.compile_model(model, device, cfg)
        self.compile_sec = round(time.perf_counter() - t0, 2)
        self.req = self.compiled.create_infer_request()
        self._tensor = ov.Tensor(np.ones((self.rows, self.dim), dtype=np.float32) * 0.01)
        self.req.set_input_tensor(self._tensor)

    def ping(self):
        t0 = time.perf_counter()
        self.req.infer()
        dt = time.perf_counter() - t0
        self.pings += 1
        self.ping_sec += dt
        return dt

    def sleep_until(self, deadline, stop=None):
        """Sleep until perf_counter() reaches deadline, pinging during idle intervals.

        Returns True if stop event was set before deadline, else False.
        """
        while True:
            if stop is not None and stop.is_set():
                return True
            rem = deadline - time.perf_counter()
            if rem <= 0:
                return False
            if rem <= self.interval_s:
                if stop is not None:
                    return bool(stop.wait(rem))
                time.sleep(rem)
                return False
            if stop is not None:
                if stop.wait(self.interval_s):
                    return True
            else:
                time.sleep(self.interval_s)
            if time.perf_counter() < deadline - 0.002:
                self.ping()

    def sleep(self, seconds, stop=None):
        return self.sleep_until(time.perf_counter() + float(seconds), stop=stop)

    def take_stats(self):
        n, sec = self.pings, self.ping_sec
        self.pings = 0
        self.ping_sec = 0.0
        return dict(
            device=self.device,
            interval_ms=round(self.interval_ms, 2),
            rows=self.rows,
            dim=self.dim,
            pings=n,
            ping_sec=round(sec, 4),
            ping_ms_mean=round(sec * 1000.0 / n, 3) if n else None,
        )
