"""Streaming background/vocals separation for LIVoice-Simul ("keep background audio").

Pipeline (all on a dedicated worker thread, never on the WS loop or inference thread):
    48 kHz stereo s16 uplink -> 44.1 kHz -> htdemucs OpenVINO core (7.8 s window,
    25% overlap, triangular cross-fade) -> background (drums+bass+other) -> 48 kHz
    stereo blocks (1.0 s each, tagged with t_start_sec)
    -> vocals -> 16 kHz mono (optional clean feed to engine)

Reuses the pre-converted OpenVINO IR (`models/bgsep/htdemucs_core.{xml,bin}`); STFT,
iSTFT, and complex-as-channels packing are pure numpy (no torch dependency required).

Time base: sample i of the 48 kHz uplink is at t = i / 48000 s, sharing the same
origin as the 16 kHz engine uplink.
"""
from __future__ import annotations

import logging
import math
import os
import queue
import threading
import time
from typing import Callable, List, Optional

import numpy as np

log = logging.getLogger('livoice_ov.bg_separator')

SR_IN = 48000          # uplink / player rate
SR_MODEL = 44100       # htdemucs rate
SR_SPK = 16000         # vocals output rate
SEG = 343980           # int(7.8 * 44100): static htdemucs IR length
NFFT = 4096
HOP = NFFT // 4
SOURCES = ('drums', 'bass', 'other', 'vocals')
OVERLAP = 0.25
STRIDE = int((1 - OVERLAP) * SEG)
MIN_AVAIL_MB_GPU = 3500.0
MIN_AVAIL_MB_CPU = 1600.0


def _sys_avail_mb() -> Optional[float]:
    try:
        import psutil
        return float(psutil.virtual_memory().available) / 1048576.0
    except Exception:                                       # noqa: BLE001
        return None

# Periodic Hann window matching torch.hann_window(NFFT)
_WIN = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(NFFT) / NFFT)).astype(np.float64)


def _log(msg: str) -> None:
    log.info('[bg_sep] %s', msg)


# ───────────────────────── numpy STFT matching torch.stft / istft ─────────────────────────
def _stft(x: np.ndarray) -> np.ndarray:
    """torch.stft(x, NFFT, HOP, hann, normalized=True, center=True, pad_mode='reflect') for x [..., T]."""
    pad = NFFT // 2
    xp = np.pad(x, [(0, 0)] * (x.ndim - 1) + [(pad, pad)], mode='reflect')
    n_frames = 1 + (xp.shape[-1] - NFFT) // HOP
    idx = np.arange(NFFT)[None, :] + HOP * np.arange(n_frames)[:, None]
    frames = xp[..., idx] * _WIN
    z = np.fft.rfft(frames, axis=-1) / math.sqrt(NFFT)
    return np.swapaxes(z, -1, -2)


def _istft(z: np.ndarray, length: int) -> np.ndarray:
    """torch.istft(z, NFFT, HOP, hann, normalized=True, center=True, length=length)."""
    frames = np.fft.irfft(np.swapaxes(z, -1, -2) * math.sqrt(NFFT), n=NFFT, axis=-1)
    n_frames = frames.shape[-2]
    full = HOP * (n_frames - 1) + NFFT
    out = np.zeros(frames.shape[:-2] + (full,), dtype=np.float64)
    env = np.zeros(full, dtype=np.float64)
    w2 = _WIN ** 2
    for f in range(n_frames):
        s = f * HOP
        out[..., s:s + NFFT] += frames[..., f, :] * _WIN
        env[s:s + NFFT] += w2
    pad = NFFT // 2
    out = out[..., pad:pad + length]
    env = env[pad:pad + length]
    return out / np.where(env > 1e-11, env, 1.0)


def _spec(x: np.ndarray) -> np.ndarray:
    """HTDemucs._spec: x [C, T] -> complex [C, NFFT/2, T/HOP]."""
    le = int(math.ceil(x.shape[-1] / HOP))
    pad = HOP // 2 * 3
    xp = np.pad(x, [(0, 0), (pad, pad + le * HOP - x.shape[-1])], mode='reflect')
    z = _stft(xp)[..., :-1, :]
    return z[..., 2:2 + le]


def _ispec(z: np.ndarray, length: int) -> np.ndarray:
    """HTDemucs._ispec: z [..., NFFT/2, frames] -> [..., length]."""
    z = np.pad(z, [(0, 0)] * (z.ndim - 2) + [(0, 1), (0, 0)])
    z = np.pad(z, [(0, 0)] * (z.ndim - 1) + [(2, 2)])
    pad = HOP // 2 * 3
    le = HOP * int(math.ceil(length / HOP)) + 2 * pad
    x = _istft(z, le)
    return x[..., pad:pad + length]


def _magnitude(z: np.ndarray) -> np.ndarray:
    """Complex-as-channels packing: complex [C, F, T] -> real [C*2, F, T]."""
    C, F, T = z.shape
    m = np.stack([z.real, z.imag], axis=1)
    return m.reshape(C * 2, F, T)


def _mask(m: np.ndarray) -> np.ndarray:
    """Complex-as-channels unpacking: real [S, C*2, F, T] -> complex [S, C, F, T]."""
    S, C2, F, T = m.shape
    m = m.reshape(S, C2 // 2, 2, F, T)
    return m[:, :, 0] + 1j * m[:, :, 1]


# ───────────────────────── chunked resampler ─────────────────────────
class BlockResampler:
    """Streaming rational resampler with symmetric context blocks to prevent seam artifacts."""

    def __init__(self, sr_in: int, sr_out: int, channels: int, block_in: int, ctx_blocks: int = 2):
        g = math.gcd(sr_in, sr_out)
        self.up, self.down = sr_out // g, sr_in // g
        assert block_in % self.down == 0, (block_in, self.down)
        self.block_in = block_in
        self.block_out = block_in * self.up // self.down
        self.ctx = ctx_blocks
        self.ch = channels
        self._buf = np.zeros((channels, 0), np.float32)
        self._started = False
        self.n_out = 0
        try:
            from scipy.signal import resample_poly
            self._rp = resample_poly
        except Exception:                                   # noqa: BLE001
            self._rp = None

    def _resample(self, x: np.ndarray) -> np.ndarray:
        if self._rp is not None:
            return self._rp(x, self.up, self.down, axis=-1).astype(np.float32)
        n = x.shape[-1] * self.up // self.down
        src = np.arange(n) * (self.down / self.up)
        return np.stack([np.interp(src, np.arange(x.shape[-1]), c) for c in x]).astype(np.float32)

    def push(self, x: np.ndarray, final: bool = False) -> np.ndarray:
        """x [C, n] float32. Returns newly finalized output [C, m]."""
        if not self._started:
            self._buf = np.zeros((self.ch, self.ctx * self.block_in), np.float32)
            self._started = True
        if x.size:
            self._buf = np.concatenate([self._buf, x.astype(np.float32)], axis=1)
        outs = []
        B, K = self.block_in, self.ctx
        while self._buf.shape[1] >= (2 * K + 1) * B:
            y = self._resample(self._buf[:, :(2 * K + 1) * B])
            outs.append(y[:, K * self.block_out:(K + 1) * self.block_out])
            self._buf = self._buf[:, B:]
        if final:
            tail = self._buf.shape[1] - K * B
            if tail > 0:
                pad_to = int(math.ceil(tail / B)) * B + 2 * K * B
                buf = np.concatenate(
                    [self._buf, np.zeros((self.ch, pad_to - self._buf.shape[1]), np.float32)],
                    axis=1,
                )
                y = self._resample(buf)
                n_out = int(math.ceil(tail * self.up / self.down))
                outs.append(y[:, K * self.block_out:K * self.block_out + n_out])
            self._buf = self._buf[:, :0]
        out = np.concatenate(outs, axis=1) if outs else np.zeros((self.ch, 0), np.float32)
        self.n_out += out.shape[1]
        return out


# ───────────────────────── model lookup & cores ─────────────────────────
def default_model_path(base_dir: Optional[str] = None) -> Optional[str]:
    """Locate htdemucs_core.xml via env override, base_dir/models/bgsep, or LIVOICE_MODELS_DIR sibling."""
    for env_key in ('LIVOICE_BGSEP_MODEL', 'EXT_BG_MODEL'):
        env_val = os.environ.get(env_key)
        if env_val and os.path.isfile(env_val):
            return os.path.abspath(env_val)

    cands: List[str] = []
    if base_dir:
        cands.append(os.path.join(base_dir, 'models', 'bgsep', 'htdemucs_core.xml'))
    here = os.path.dirname(os.path.abspath(__file__))
    cands.append(os.path.join(here, '..', 'models', 'bgsep', 'htdemucs_core.xml'))
    env_models = os.environ.get('LIVOICE_MODELS_DIR')
    if env_models and str(env_models).strip():
        parent = os.path.dirname(os.path.abspath(str(env_models).strip()))
        cands.append(os.path.join(parent, 'bgsep', 'htdemucs_core.xml'))

    for c in cands:
        if os.path.isfile(c):
            return os.path.abspath(c)
    return None


class DemucsCore:
    """OpenVINO htdemucs core (always f32; never FP16)."""

    def __init__(self, xml: str, device: str = 'CPU', *,
                 core_type: str = 'ANY_CORE', threads: int = 0,
                 cache_dir: Optional[str] = None, core=None):
        import openvino as ov

        ov_core = core if core is not None else ov.Core()
        m = ov_core.read_model(xml)
        T = int(math.ceil(SEG / HOP))
        m.reshape({
            m.inputs[0].any_name: [1, 2, SEG],
            m.inputs[1].any_name: [1, 4, NFFT // 2, T],
        })
        cfg = {
            'PERFORMANCE_HINT': 'LATENCY',
            'INFERENCE_PRECISION_HINT': 'f32',
        }
        du = str(device or 'CPU').upper()
        if du == 'CPU':
            try:
                cpu_props = set(ov_core.get_property('CPU', 'SUPPORTED_PROPERTIES'))
            except Exception:                               # noqa: BLE001
                cpu_props = set()
            ct = str(core_type or 'ANY_CORE').upper()
            if ct in ('ECORE_ONLY', 'PCORE_ONLY') and ('SCHEDULING_CORE_TYPE' in cpu_props):
                cfg['SCHEDULING_CORE_TYPE'] = ct
            nt = int(threads or 0)
            if nt > 0:
                cfg['INFERENCE_NUM_THREADS'] = nt
        cdir = cache_dir or os.environ.get('EXT_BG_CACHE_DIR')
        if cdir:
            cfg['CACHE_DIR'] = cdir
        t0 = time.perf_counter()
        self.compiled = ov_core.compile_model(m, device, cfg)
        self.compile_s = time.perf_counter() - t0
        self.req = self.compiled.create_infer_request()
        self.device = device
        self.core_type = str(core_type or 'ANY_CORE').upper() if du == 'CPU' else 'N/A'
        self.threads = int(threads or 0) if du == 'CPU' else 0

    def separate(self, mix: np.ndarray) -> np.ndarray:
        """mix [2, SEG] float32 at 44.1 kHz -> sources [4, 2, SEG] (drums, bass, other, vocals)."""
        z = _spec(mix.astype(np.float64))
        mag = _magnitude(z)[None].astype(np.float32)
        r = self.req.infer({0: mix[None].astype(np.float32), 1: mag})
        x = np.asarray(r[0])[0].astype(np.float64)
        xt = np.asarray(r[1])[0].astype(np.float64)
        spec_out = _ispec(_mask(x), SEG)
        return (xt + spec_out).astype(np.float32)


class MockDemucsCore:
    """Zero-weight stand-in core for --mock mode and fast unit tests."""

    def __init__(self, device: str = 'MOCK'):
        self.compile_s = 0.01
        self.device = device

    def separate(self, mix: np.ndarray) -> np.ndarray:
        m = np.asarray(mix, dtype=np.float32)
        out = np.zeros((4, m.shape[0], m.shape[1]), dtype=np.float32)
        out[2] = m * 0.5   # other (BGM)
        out[3] = m * 0.5   # vocals
        return out


# ───────────────────────── streaming separator ─────────────────────────
class StreamingSeparator:
    """Feed 48 kHz stereo int16 frames with sample index; emits 48 kHz stereo BGM blocks & 16 kHz vocals.

    on_bg(t_start_sec, pcm_s16_interleaved_bytes, n_frames)
    on_vocals(t_start_sec, float32_16k_mono)
    """

    BLOCK_OUT_SEC = 1.0

    def __init__(self, on_bg: Callable, on_vocals: Optional[Callable] = None, *,
                 model_path: Optional[str] = None, device: Optional[str] = None,
                 core_type: str = 'ANY_CORE', threads: int = 0,
                 cache_dir: Optional[str] = None, core=None,
                 base_dir: Optional[str] = None,
                 core_factory: Optional[Callable] = None,
                 mock: bool = False):
        self.on_bg = on_bg
        self.on_vocals = on_vocals
        self.model_path = model_path if model_path is not None else default_model_path(base_dir)
        req_dev = (
            device
            or os.environ.get('LIVOICE_BG_DEVICE')
            or os.environ.get('EXT_BG_DEVICE')
            or 'CPU'
        ).strip()
        self.requested_device = req_dev
        self.device = req_dev
        self.core_type = str(core_type or 'ANY_CORE').upper()
        self.threads = max(0, int(threads or 0))
        self.cache_dir = cache_dir
        self._ov_core = core
        self._mock = bool(mock)
        if core_factory is not None:
            self._core_factory = core_factory
        elif self._mock:
            self._core_factory = lambda _xml, _dev: MockDemucsCore()
        else:
            self._core_factory = None

        self.state = 'starting'
        self.reason = ''
        self._q: 'queue.Queue' = queue.Queue(maxsize=4000)
        self._stop = threading.Event()
        self._flush = threading.Event()
        self._th = threading.Thread(target=self._run, name='liv-bg-separator', daemon=True)
        # stats
        self.n_up_frames = 0
        self.up_gaps = 0
        self.n_chunks = 0
        self.chunk_wall: List[float] = []
        self.blocks_sent = 0
        self.emitted_until_sec = 0.0
        self.input_until_sec = 0.0
        self.compile_s: Optional[float] = None
        self._next_idx: Optional[int] = None
        self._origin = 0

    def start(self) -> 'StreamingSeparator':
        self._th.start()
        return self

    def push(self, sample_index: int, pcm_s16: bytes, channels: int = 2, rate: int = SR_IN) -> None:
        if self.state in ('unavailable', 'stopped'):
            return
        if rate != SR_IN or channels != 2:
            self._fail(f'unsupported uplink format {rate} Hz / {channels} ch')
            return
        try:
            self._q.put_nowait((int(sample_index), pcm_s16))
            self.n_up_frames += 1
        except queue.Full:
            self._fail('separator input queue overflow (separation slower than real time)')

    def flush(self) -> None:
        self._flush.set()

    def stop(self) -> None:
        self._stop.set()
        if self.state != 'unavailable':
            self.state = 'stopped'

    def join(self, timeout: float = 5.0) -> None:
        if self._th.is_alive() and self._th is not threading.current_thread():
            self._th.join(timeout=timeout)

    def lead_sec(self) -> float:
        return round(self.emitted_until_sec - self.input_until_sec, 3)

    def status(self) -> dict:
        w = sorted(self.chunk_wall)
        pct = (lambda q: round(w[min(len(w) - 1, int(len(w) * q))] / (STRIDE / SR_MODEL), 3) if w else None)
        return {
            'state': self.state,
            'device': self.device,
            'core_type': self.core_type if str(self.device).upper() == 'CPU' else None,
            'threads': self.threads if str(self.device).upper() == 'CPU' else None,
            'reason': self.reason,
            'rtf': pct(0.5),
            'rtf_p90': pct(0.9),
            'lead_sec': self.lead_sec(),
            'chunks': self.n_chunks,
            'bg_blocks_sent': self.blocks_sent,
            'bg_up_gaps': self.up_gaps,
            'compile_s': self.compile_s,
            'model_available': bool(self._core_factory is not None or self.model_path),
        }

    def _fail(self, why: str) -> None:
        if self.state != 'unavailable':
            _log(f'unavailable: {why}')
        self.state = 'unavailable'
        self.reason = why

    def _load(self):
        if self._core_factory is not None:
            dev = self.device
            if dev.upper().startswith('NPU'):
                dev = 'CPU'
                self.reason = 'htdemucs 暂不支持 NPU，已自动回退至 CPU'
            core = self._core_factory(self.model_path, dev)
            self.device = getattr(core, 'device', dev)
            self.compile_s = round(float(getattr(core, 'compile_s', 0.0)), 2)
            return core

        if not self.model_path:
            raise RuntimeError('背景分离模型缺失（models/bgsep/htdemucs_core.xml）')

        req = self.device
        avail = _sys_avail_mb()
        if req.upper().startswith('NPU'):
            _log('NPU is not supported for htdemucs; falling back to CPU')
            self.reason = 'htdemucs 暂不支持 NPU，已自动回退至 CPU'
            order = ['CPU']
        elif req.upper().startswith('GPU') and avail is not None and avail < MIN_AVAIL_MB_GPU:
            _log(f'low memory for GPU BGM ({avail:.0f} MB < {MIN_AVAIL_MB_GPU:.0f} MB); using CPU')
            self.reason = f'系统可用内存 {avail:.0f} MB < 3500 MB，为防 OOM 已自动改用 CPU 执行 BGM 分离'
            order = ['CPU']
        else:
            order = [req] + (['CPU'] if req.upper() != 'CPU' else [])

        last = None
        for dev in order:
            if dev.upper() == 'CPU':
                avail_cpu = _sys_avail_mb()
                if avail_cpu is not None and avail_cpu < MIN_AVAIL_MB_CPU:
                    raise RuntimeError(f'系统可用内存不足 ({avail_cpu:.0f} MB < 1600 MB)，已安全跳过 BGM 分离')
            try:
                core = DemucsCore(
                    self.model_path,
                    dev,
                    core_type=self.core_type,
                    threads=self.threads,
                    cache_dir=self.cache_dir,
                    core=self._ov_core,
                )
                if dev != req and not req.upper().startswith('NPU'):
                    _log(f'{req} failed ({last}); using {dev}')
                    self.reason = f'{req} 不可用，已回退至 {dev}'
                self.device = dev
                self.compile_s = round(core.compile_s, 2)
                return core
            except Exception as e:                          # noqa: BLE001
                last = f'{type(e).__name__}: {e}'[:200]
        raise RuntimeError(f'cannot compile background model: {last}')

    def _run(self) -> None:
        core = None
        try:
            try:
                core = self._load()
            except Exception as e:                          # noqa: BLE001
                self._fail(str(e))
                return
            self.state = 'ok'
            rs_in = BlockResampler(SR_IN, SR_MODEL, 2, block_in=4800)
            rs_out = BlockResampler(SR_MODEL, SR_IN, 2, block_in=4410)
            rs_voc = BlockResampler(SR_MODEL, SR_SPK, 1, block_in=4410)
            mix = np.zeros((2, 0), np.float32)
            mix_base = 0
            acc = np.zeros((4, 2, 0), np.float32)
            wsum = np.zeros((0,), np.float32)
            acc_base = 0
            chunk_k = 0
            weight = np.concatenate(
                [np.arange(1, SEG // 2 + 1), np.arange(SEG - SEG // 2, 0, -1)]
            ).astype(np.float32)
            weight /= weight.max()
            out48 = np.zeros((2, 0), np.float32)
            out48_t = 0
            voc_t = 0
            final = False

            def emit_bg(force: bool = False):
                nonlocal out48, out48_t
                blk = int(self.BLOCK_OUT_SEC * SR_IN)
                while out48.shape[1] >= blk or (force and out48.shape[1] > 0):
                    n = min(blk, out48.shape[1])
                    part = np.clip(out48[:, :n], -1.0, 1.0)
                    pcm = (part.T.reshape(-1) * 32767.0).astype('<i2').tobytes()
                    try:
                        self.on_bg((out48_t + self._origin) / SR_IN, pcm, n)
                        self.blocks_sent += 1
                    except Exception as e:                  # noqa: BLE001
                        _log(f'on_bg failed: {e}')
                    out48 = out48[:, n:]
                    out48_t += n
                    self.emitted_until_sec = (out48_t + self._origin) / SR_IN

            def finalize(upto: int):
                nonlocal acc, wsum, acc_base, out48, voc_t
                n = upto - acc_base
                if n <= 0:
                    return
                src = acc[:, :, :n] / np.maximum(wsum[:n], 1e-8)
                acc, wsum, acc_base = acc[:, :, n:], wsum[n:], upto
                bg = src[0] + src[1] + src[2]
                out48 = np.concatenate([out48, rs_out.push(bg)], axis=1)
                if self.on_vocals is not None:
                    v16 = rs_voc.push(src[3].mean(0, keepdims=True))
                    if v16.shape[1]:
                        try:
                            self.on_vocals(voc_t / SR_SPK + self._origin / SR_IN, v16[0])
                        except Exception as e:              # noqa: BLE001
                            _log(f'on_vocals failed: {e}')
                        voc_t += v16.shape[1]
                emit_bg()

            while not self._stop.is_set():
                got = False
                try:
                    idx, raw = self._q.get(timeout=0.2)
                    got = True
                except queue.Empty:
                    pass
                if got:
                    a = np.frombuffer(raw, dtype='<i2').astype(np.float32).reshape(-1, 2).T / 32768.0
                    if self._next_idx is not None and idx != self._next_idx:
                        if idx > self._next_idx:
                            self.up_gaps += 1
                            gap = np.zeros((2, idx - self._next_idx), np.float32)
                            mix = np.concatenate([mix, rs_in.push(gap)], axis=1)
                        else:
                            drop = self._next_idx - idx
                            if drop >= a.shape[1]:
                                continue
                            a = a[:, drop:]
                            idx = self._next_idx
                    if self._next_idx is None:
                        self._origin = idx - idx % 4800
                        self.emitted_until_sec = self._origin / SR_IN
                        if idx > self._origin:
                            mix = np.concatenate(
                                [mix, rs_in.push(np.zeros((2, idx - self._origin), np.float32))],
                                axis=1,
                            )
                    self._next_idx = idx + a.shape[1]
                    self.input_until_sec = self._next_idx / SR_IN
                    mix = np.concatenate([mix, rs_in.push(a)], axis=1)
                if self._flush.is_set() and not final and not got and self._q.empty():
                    final = True
                    mix = np.concatenate([mix, rs_in.push(np.zeros((2, 0), np.float32), final=True)], axis=1)
                while True:
                    start = chunk_k * STRIDE
                    have = mix_base + mix.shape[1]
                    if have < start + SEG and not (final and have > start):
                        break
                    seg = mix[:, start - mix_base:start - mix_base + SEG]
                    n_real = seg.shape[1]
                    lead = 0
                    if n_real < SEG:
                        delta = SEG - n_real
                        lead = min(delta // 2, start - mix_base)
                        left = mix[:, start - mix_base - lead:start - mix_base]
                        seg = np.concatenate([
                            np.zeros((2, delta // 2 - lead), np.float32),
                            left,
                            seg,
                            np.zeros((2, delta - delta // 2), np.float32),
                        ], axis=1)
                        lead = delta // 2
                    t0 = time.perf_counter()
                    try:
                        out = core.separate(seg)
                    except Exception as e:                  # noqa: BLE001
                        self._fail(f'inference failed: {type(e).__name__}: {e}'[:200])
                        return
                    if lead:
                        out = out[:, :, lead:lead + n_real]
                    self.chunk_wall.append(time.perf_counter() - t0)
                    self.chunk_wall = self.chunk_wall[-200:]
                    self.n_chunks += 1
                    need = start + n_real - acc_base
                    if acc.shape[2] < need:
                        acc = np.concatenate(
                            [acc, np.zeros((4, 2, need - acc.shape[2]), np.float32)],
                            axis=2,
                        )
                        wsum = np.concatenate([wsum, np.zeros(need - wsum.shape[0], np.float32)])
                    o = start - acc_base
                    acc[:, :, o:o + n_real] += out[:, :, :n_real] * weight[:n_real]
                    wsum[o:o + n_real] += weight[:n_real]
                    chunk_k += 1
                    last = final and (mix_base + mix.shape[1]) <= start + SEG
                    finalize(start + n_real if last else chunk_k * STRIDE)
                    keep_from = chunk_k * STRIDE - SEG // 2 - mix_base
                    if keep_from > 0:
                        mix = mix[:, keep_from:]
                        mix_base += keep_from
                    if last:
                        break
                if final:
                    tail = rs_out.push(np.zeros((2, 0), np.float32), final=True)
                    out48 = np.concatenate([out48, tail], axis=1)
                    emit_bg(force=True)
                    self.state = 'stopped'
                    return
        finally:
            # Release compiled OV model (~1.4-2.4 GB) promptly when separator stops
            core = None
