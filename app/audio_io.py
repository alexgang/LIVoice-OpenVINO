"""Zero-dependency Windows audio I/O helpers for LIVoice-Simul Desktop GUI.

Uses pure Python `ctypes` over `winmm.dll` (`waveIn` / `waveOut`) for real-time
16 kHz microphone capture and 24 kHz PCM playback — no PyAudio or sounddevice
install required. File playback uses `soundfile` (with stdlib `wave` fallback)
and `scipy.signal.resample_poly`.
"""
from __future__ import annotations

import ctypes
import math
import queue
import sys
import threading
import time
import wave
from typing import Callable, List, Optional

import numpy as np


# ------------------------------------------------------------------ WinMM structs
class _WAVEFORMATEX(ctypes.Structure):
    _fields_ = [
        ('wFormatTag', ctypes.c_uint16),
        ('nChannels', ctypes.c_uint16),
        ('nSamplesPerSec', ctypes.c_uint32),
        ('nAvgBytesPerSec', ctypes.c_uint32),
        ('nBlockAlign', ctypes.c_uint16),
        ('wBitsPerSample', ctypes.c_uint16),
        ('cbSize', ctypes.c_uint16),
    ]


class _WAVEHDR(ctypes.Structure):
    _fields_ = [
        ('lpData', ctypes.c_void_p),
        ('dwBufferLength', ctypes.c_uint32),
        ('dwBytesRecorded', ctypes.c_uint32),
        ('dwUser', ctypes.c_size_t),
        ('dwFlags', ctypes.c_uint32),
        ('dwLoops', ctypes.c_uint32),
        ('lpNext', ctypes.c_void_p),
        ('reserved', ctypes.c_size_t),
    ]


class _WAVEINCAPSW(ctypes.Structure):
    _fields_ = [
        ('wMid', ctypes.c_uint16),
        ('wPid', ctypes.c_uint16),
        ('vDriverVersion', ctypes.c_uint32),
        ('szPname', ctypes.c_wchar * 32),
        ('dwFormats', ctypes.c_uint32),
        ('wChannels', ctypes.c_uint16),
        ('wReserved1', ctypes.c_uint16),
    ]


WAVE_FORMAT_PCM = 1
WAVE_MAPPER = 0xFFFFFFFF
WHDR_DONE = 0x00000001
CALLBACK_NULL = 0x00000000

_WINMM_CONFIGURED = False


def _configure_winmm(winmm):
    """Declare explicit ctypes signatures for 64-bit pointer safety."""
    global _WINMM_CONFIGURED
    if _WINMM_CONFIGURED:
        return
    u32 = ctypes.c_uint32
    vp = ctypes.c_void_p
    size_t = ctypes.c_size_t
    p_hdr = ctypes.POINTER(_WAVEHDR)
    p_fmt = ctypes.POINTER(_WAVEFORMATEX)
    winmm.waveInGetNumDevs.argtypes = []
    winmm.waveInGetNumDevs.restype = u32
    winmm.waveInGetDevCapsW.argtypes = [size_t, ctypes.POINTER(_WAVEINCAPSW), u32]
    winmm.waveInGetDevCapsW.restype = u32
    winmm.waveInOpen.argtypes = [ctypes.POINTER(vp), u32, p_fmt, size_t, size_t, u32]
    winmm.waveInOpen.restype = u32
    winmm.waveInPrepareHeader.argtypes = [vp, p_hdr, u32]
    winmm.waveInPrepareHeader.restype = u32
    winmm.waveInAddBuffer.argtypes = [vp, p_hdr, u32]
    winmm.waveInAddBuffer.restype = u32
    winmm.waveInStart.argtypes = [vp]
    winmm.waveInStart.restype = u32
    winmm.waveInStop.argtypes = [vp]
    winmm.waveInStop.restype = u32
    winmm.waveInReset.argtypes = [vp]
    winmm.waveInReset.restype = u32
    winmm.waveInUnprepareHeader.argtypes = [vp, p_hdr, u32]
    winmm.waveInUnprepareHeader.restype = u32
    winmm.waveInClose.argtypes = [vp]
    winmm.waveInClose.restype = u32
    winmm.waveOutOpen.argtypes = [ctypes.POINTER(vp), u32, p_fmt, size_t, size_t, u32]
    winmm.waveOutOpen.restype = u32
    winmm.waveOutPrepareHeader.argtypes = [vp, p_hdr, u32]
    winmm.waveOutPrepareHeader.restype = u32
    winmm.waveOutWrite.argtypes = [vp, p_hdr, u32]
    winmm.waveOutWrite.restype = u32
    winmm.waveOutReset.argtypes = [vp]
    winmm.waveOutReset.restype = u32
    winmm.waveOutUnprepareHeader.argtypes = [vp, p_hdr, u32]
    winmm.waveOutUnprepareHeader.restype = u32
    winmm.waveOutClose.argtypes = [vp]
    winmm.waveOutClose.restype = u32
    _WINMM_CONFIGURED = True


def _make_pcm_fmt(sr: int, channels: int = 1, bits: int = 16) -> _WAVEFORMATEX:
    block_align = channels * (bits // 8)
    return _WAVEFORMATEX(
        wFormatTag=WAVE_FORMAT_PCM,
        nChannels=channels,
        nSamplesPerSec=sr,
        nAvgBytesPerSec=sr * block_align,
        nBlockAlign=block_align,
        wBitsPerSample=bits,
        cbSize=0,
    )


def has_wasapi_loopback() -> bool:
    try:
        import pyaudiowpatch  # noqa: F401
        return True
    except Exception:                                       # noqa: BLE001
        return False


def list_input_devices() -> List[dict]:
    """Enumerate Windows audio input devices (zero external packages)."""
    out: List[dict] = [{'id': -1, 'name': '系统默认麦克风'}]
    if sys.platform != 'win32':
        return out
    try:
        winmm = ctypes.windll.winmm
        _configure_winmm(winmm)
        n = int(winmm.waveInGetNumDevs())
        caps = _WAVEINCAPSW()
        for i in range(n):
            rc = winmm.waveInGetDevCapsW(i, ctypes.byref(caps), ctypes.sizeof(caps))
            if rc == 0:
                out.append({'id': i, 'name': f'{i}: {caps.szPname}'})
    except Exception:                                       # noqa: BLE001
        pass
    return out


class WinMMMicCapture:
    """Streaming 16 kHz mono float32 microphone capture via Windows winmm.dll."""

    def __init__(self, callback: Callable[[np.ndarray], None], device_id: int = -1,
                 sample_rate: int = 16000, chunk_ms: int = 100, num_buffers: int = 8):
        self.callback = callback
        self.device_id = int(device_id)
        self.sample_rate = int(sample_rate)
        self.chunk_samples = int(self.sample_rate * chunk_ms / 1000)
        self.buf_bytes = self.chunk_samples * 2
        self.num_buffers = int(num_buffers)
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._hwi = ctypes.c_void_p()

    def start(self):
        if sys.platform != 'win32':
            raise RuntimeError('WinMMMicCapture 仅支持 Windows')
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name='liv-mic-in', daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None

    def _run(self):
        winmm = ctypes.windll.winmm
        _configure_winmm(winmm)
        fmt = _make_pcm_fmt(self.sample_rate, 1, 16)
        dev = WAVE_MAPPER if self.device_id < 0 else self.device_id
        hwi = ctypes.c_void_p()
        rc = winmm.waveInOpen(ctypes.byref(hwi), dev, ctypes.byref(fmt), 0, 0, CALLBACK_NULL)
        if rc != 0:
            raise RuntimeError(f'waveInOpen failed rc={rc}')
        self._hwi = hwi
        raw_bufs = [ctypes.create_string_buffer(self.buf_bytes) for _ in range(self.num_buffers)]
        hdrs = []
        for b in raw_bufs:
            h = _WAVEHDR()
            h.lpData = ctypes.addressof(b)
            h.dwBufferLength = self.buf_bytes
            winmm.waveInPrepareHeader(hwi, ctypes.byref(h), ctypes.sizeof(h))
            winmm.waveInAddBuffer(hwi, ctypes.byref(h), ctypes.sizeof(h))
            hdrs.append(h)
        winmm.waveInStart(hwi)
        try:
            idx = 0
            while not self._stop.is_set():
                h = hdrs[idx]
                if h.dwFlags & WHDR_DONE:
                    n_bytes = int(h.dwBytesRecorded)
                    if n_bytes >= 2:
                        raw = ctypes.string_at(raw_bufs[idx], (n_bytes // 2) * 2)
                        samples = np.frombuffer(raw, dtype='<i2').astype(np.float32) / 32768.0
                        try:
                            self.callback(samples)
                        except Exception:                   # noqa: BLE001
                            pass
                    h.dwBytesRecorded = 0
                    h.dwFlags &= ~WHDR_DONE
                    winmm.waveInAddBuffer(hwi, ctypes.byref(h), ctypes.sizeof(h))
                    idx = (idx + 1) % self.num_buffers
                else:
                    time.sleep(0.01)
        finally:
            winmm.waveInStop(hwi)
            winmm.waveInReset(hwi)
            for h in hdrs:
                winmm.waveInUnprepareHeader(hwi, ctypes.byref(h), ctypes.sizeof(h))
            winmm.waveInClose(hwi)


class WinMMPCMPlayer:
    """Streaming 24 kHz mono PCM player with software gain and optional WAV dump."""

    def __init__(self, sample_rate: int = 24000, volume: float = 1.0, muted: bool = False,
                 wav_path: Optional[str] = None):
        self.sample_rate = int(sample_rate)
        self.volume = max(0.0, min(2.0, float(volume)))
        self.muted = bool(muted)
        self.wav_path = wav_path
        self._q: 'queue.Queue[Optional[bytes]]' = queue.Queue(maxsize=256)
        self._thread: Optional[threading.Thread] = None
        self._wav: Optional[wave.Wave_write] = None
        self._running = False
        self._drain_on_stop = True
        self._max_drain_sec = 30.0
        self._abort_evt = threading.Event()

    def set_volume(self, volume: float):
        self.volume = max(0.0, min(2.0, float(volume)))

    def set_muted(self, muted: bool):
        self.muted = bool(muted)

    def abort(self):
        """Interrupt any in-progress tail drain immediately."""
        self._drain_on_stop = False
        self._abort_evt.set()

    def start(self):
        if self._running:
            return
        self._abort_evt.clear()
        self._drain_on_stop = True
        self._running = True
        if self.wav_path:
            wf = wave.open(self.wav_path, 'wb')
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(self.sample_rate)
            self._wav = wf
        if sys.platform == 'win32':
            self._thread = threading.Thread(target=self._run, name='liv-pcm-out', daemon=True)
            self._thread.start()

    def write(self, samples: np.ndarray):
        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        if not arr.size:
            return
        scaled = np.clip(arr * self.volume, -1.0, 1.0)
        pcm16 = (scaled * 32767.0).astype('<i2').tobytes()
        if self._wav is not None:
            try:
                self._wav.writeframes(pcm16)
            except Exception:                               # noqa: BLE001
                pass
        if not self.muted and self._running and sys.platform == 'win32':
            try:
                self._q.put_nowait(pcm16)
            except queue.Full:
                pass

    def stop(self, drain: bool = True, max_drain_sec: float = 30.0):
        if not self._running and self._thread is None and self._wav is None:
            return
        self._running = False
        self._drain_on_stop = bool(drain)
        self._max_drain_sec = max(1.0, float(max_drain_sec))
        if not drain:
            self._abort_evt.set()
            while True:
                try:
                    self._q.get_nowait()
                except queue.Empty:
                    break
        if self._thread is not None:
            try:
                self._q.put(None, timeout=2.0)
            except Exception:                               # noqa: BLE001
                pass
            join_timeout = (self._max_drain_sec + 3.0) if drain else 3.0
            self._thread.join(timeout=join_timeout)
            self._thread = None
        if self._wav is not None:
            try:
                self._wav.close()
            except Exception:                               # noqa: BLE001
                pass
            self._wav = None

    def _run(self):
        winmm = ctypes.windll.winmm
        _configure_winmm(winmm)
        fmt = _make_pcm_fmt(self.sample_rate, 1, 16)
        hwo = ctypes.c_void_p()
        rc = winmm.waveOutOpen(ctypes.byref(hwo), WAVE_MAPPER, ctypes.byref(fmt), 0, 0, CALLBACK_NULL)
        if rc != 0:
            return
        inflight = []
        try:
            while True:
                item = self._q.get()
                still = []
                for h, b, n in inflight:
                    if h.dwFlags & WHDR_DONE:
                        winmm.waveOutUnprepareHeader(hwo, ctypes.byref(h), ctypes.sizeof(h))
                    else:
                        still.append((h, b, n))
                inflight = still
                if item is None:
                    break
                if self._abort_evt.is_set():
                    continue
                b = ctypes.create_string_buffer(item, len(item))
                h = _WAVEHDR()
                h.lpData = ctypes.addressof(b)
                h.dwBufferLength = len(item)
                winmm.waveOutPrepareHeader(hwo, ctypes.byref(h), ctypes.sizeof(h))
                winmm.waveOutWrite(hwo, ctypes.byref(h), ctypes.sizeof(h))
                inflight.append((h, b, len(item)))
            # Drain all queued tail audio naturally on EOF unless aborted.
            if self._drain_on_stop and not self._abort_evt.is_set() and inflight:
                inflight_sec = sum(n for _h, _b, n in inflight) / float(self.sample_rate * 2)
                wait_sec = min(self._max_drain_sec, max(2.0, inflight_sec + 2.0))
                t_end = time.perf_counter() + wait_sec
                while inflight and not self._abort_evt.is_set() and time.perf_counter() < t_end:
                    still = []
                    for h, b, n in inflight:
                        if h.dwFlags & WHDR_DONE:
                            winmm.waveOutUnprepareHeader(hwo, ctypes.byref(h), ctypes.sizeof(h))
                        else:
                            still.append((h, b, n))
                    inflight = still
                    if inflight:
                        time.sleep(0.02)
        finally:
            if inflight or self._abort_evt.is_set():
                winmm.waveOutReset(hwo)
            for h, _b, _n in inflight:
                winmm.waveOutUnprepareHeader(hwo, ctypes.byref(h), ctypes.sizeof(h))
            winmm.waveOutClose(hwo)


def load_audio_16k(path: str) -> np.ndarray:
    """Load wav/flac audio file as mono float32 at 16 kHz."""
    try:
        import soundfile as sf
        data, sr = sf.read(path, dtype='float32', always_2d=False)
    except ImportError:
        with wave.open(path, 'rb') as wf:
            sr = wf.getframerate()
            ch = wf.getnchannels()
            raw = wf.readframes(wf.getnframes())
            data = np.frombuffer(raw, dtype='<i2').astype(np.float32) / 32768.0
            if ch > 1:
                data = data.reshape(-1, ch)
    if data.ndim > 1:
        data = data.mean(axis=1)
    data = np.asarray(data, dtype=np.float32)
    if int(sr) != 16000 and data.size:
        g = math.gcd(int(sr), 16000)
        from scipy.signal import resample_poly
        data = resample_poly(data, 16000 // g, int(sr) // g).astype(np.float32)
    return data


class WavFileStreamer:
    """Streams a local audio file as 16 kHz float32 chunks (realtime 1x or fast batch)."""

    def __init__(self, path: str, callback: Callable[[np.ndarray], None],
                 on_done: Optional[Callable[[], None]] = None,
                 step_ms: int = 160, realtime: bool = True):
        self.path = path
        self.callback = callback
        self.on_done = on_done
        self.step_samples = max(160, int(16000 * step_ms / 1000))
        self.realtime = bool(realtime)
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self):
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name='liv-wav-in', daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None

    def _run(self):
        wav = load_audio_16k(self.path)
        t0 = time.perf_counter()
        idx = 0
        while idx < wav.size and not self._stop.is_set():
            end = min(wav.size, idx + self.step_samples)
            if self.realtime:
                target = t0 + end / 16000.0
                rem = target - time.perf_counter()
                if rem > 0 and self._stop.wait(rem):
                    break
            self.callback(wav[idx:end])
            idx = end
        if self.on_done and not self._stop.is_set():
            self.on_done()
