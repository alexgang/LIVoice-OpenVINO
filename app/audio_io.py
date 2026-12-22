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
import uuid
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


# ------------------------------------------------------------------ WASAPI COM
class _GUID(ctypes.Structure):
    _fields_ = [
        ('Data1', ctypes.c_uint32),
        ('Data2', ctypes.c_uint16),
        ('Data3', ctypes.c_uint16),
        ('Data4', ctypes.c_ubyte * 8),
    ]

    @classmethod
    def from_str(cls, text: str) -> '_GUID':
        u = uuid.UUID(text)
        d4 = (ctypes.c_ubyte * 8)(*u.bytes[8:])
        return cls(u.time_low, u.time_mid, u.time_hi_version, d4)


class _WAVEFORMATEX_PACKED(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ('wFormatTag', ctypes.c_uint16),
        ('nChannels', ctypes.c_uint16),
        ('nSamplesPerSec', ctypes.c_uint32),
        ('nAvgBytesPerSec', ctypes.c_uint32),
        ('nBlockAlign', ctypes.c_uint16),
        ('wBitsPerSample', ctypes.c_uint16),
        ('cbSize', ctypes.c_uint16),
    ]


class _WAVEFORMATEXTENSIBLE(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ('Format', _WAVEFORMATEX_PACKED),
        ('wValidBitsPerSample', ctypes.c_uint16),
        ('dwChannelMask', ctypes.c_uint32),
        ('SubFormat', _GUID),
    ]


_CLSID_MM_DEVICE_ENUMERATOR = '{BCDE0395-E52F-467C-8E3D-C4579291692E}'
_IID_IMM_DEVICE_ENUMERATOR = '{A95664D2-9614-4F35-A746-DE8DB63617E6}'
_IID_IAUDIO_CLIENT = '{1CB9AD4C-DBFA-4C32-B178-C2F568A703B2}'
_IID_IAUDIO_CAPTURE_CLIENT = '{C8ADBD64-E71E-48A0-A4DE-185C395CD317}'
_SUBTYPE_PCM_DATA1 = 0x00000001
_SUBTYPE_IEEE_FLOAT_DATA1 = 0x00000003

_CLSCTX_ALL = 0x17
_AUDCLNT_SHAREMODE_SHARED = 0
_AUDCLNT_STREAMFLAGS_LOOPBACK = 0x00020000
_AUDCLNT_BUFFERFLAGS_SILENT = 0x2
_WAVE_FORMAT_IEEE_FLOAT = 3
_WAVE_FORMAT_EXTENSIBLE = 0xFFFE
_RPC_E_CHANGED_MODE = 0x80010106
_OLE32_CONFIGURED = False


def _configure_ole32(ole32):
    global _OLE32_CONFIGURED
    if _OLE32_CONFIGURED:
        return
    ole32.CoInitializeEx.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    ole32.CoInitializeEx.restype = ctypes.c_long
    ole32.CoCreateInstance.argtypes = [
        ctypes.POINTER(_GUID), ctypes.c_void_p, ctypes.c_uint32,
        ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_void_p),
    ]
    ole32.CoCreateInstance.restype = ctypes.c_long
    ole32.CoTaskMemFree.argtypes = [ctypes.c_void_p]
    ole32.CoTaskMemFree.restype = None
    ole32.CoUninitialize.argtypes = []
    ole32.CoUninitialize.restype = None
    _OLE32_CONFIGURED = True


def _com_vt_fn(ptr: ctypes.c_void_p, idx: int, restype, *argtypes):
    vtbl = ctypes.cast(ptr, ctypes.POINTER(ctypes.c_void_p)).contents.value
    fn_addr = ctypes.cast(vtbl, ctypes.POINTER(ctypes.c_void_p))[idx]
    return ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *argtypes)(fn_addr)


def _com_release(ptr: ctypes.c_void_p):
    if ptr and ptr.value:
        _com_vt_fn(ptr, 2, ctypes.c_ulong)(ptr)
        ptr.value = None


def _parse_wasapi_mix_format(fmt_p: ctypes.c_void_p) -> tuple:
    """Return (channels, sample_rate, bits_per_sample, is_float, block_align)."""
    wfx = ctypes.cast(fmt_p, ctypes.POINTER(_WAVEFORMATEX_PACKED)).contents
    tag = int(wfx.wFormatTag)
    ch = int(wfx.nChannels)
    sr = int(wfx.nSamplesPerSec)
    bits = int(wfx.wBitsPerSample)
    block_align = int(wfx.nBlockAlign)
    if tag == _WAVE_FORMAT_IEEE_FLOAT:
        is_float = True
    elif tag == WAVE_FORMAT_PCM:
        is_float = False
    elif tag == _WAVE_FORMAT_EXTENSIBLE:
        wfxe = ctypes.cast(fmt_p, ctypes.POINTER(_WAVEFORMATEXTENSIBLE)).contents
        sub1 = int(wfxe.SubFormat.Data1)
        if sub1 == _SUBTYPE_IEEE_FLOAT_DATA1:
            is_float = True
        elif sub1 == _SUBTYPE_PCM_DATA1:
            is_float = False
        else:
            raise RuntimeError(f'不支持的 WASAPI 子格式: 0x{sub1:08x}')
    else:
        raise RuntimeError(f'不支持的 WASAPI 音频格式: tag=0x{tag:04x}')
    return ch, sr, bits, is_float, block_align


def _decode_wasapi_buffer(raw: bytes, channels: int, bits: int, is_float: bool) -> np.ndarray:
    """Decode raw WASAPI PCM/float bytes into mono float32 samples in [-1, 1]."""
    channels = max(1, int(channels))
    if not raw:
        return np.empty(0, dtype=np.float32)
    if is_float and bits == 32:
        data = np.frombuffer(raw, dtype='<f4').astype(np.float32)
    elif (not is_float) and bits == 16:
        data = np.frombuffer(raw, dtype='<i2').astype(np.float32) / 32768.0
    elif (not is_float) and bits == 24:
        b = np.frombuffer(raw, dtype=np.uint8)
        n = (b.size // 3) * 3
        b = b[:n].reshape(-1, 3)
        val = (
            b[:, 0].astype(np.int32)
            | (b[:, 1].astype(np.int32) << 8)
            | (b[:, 2].astype(np.int32) << 16)
        )
        val = np.where(val & 0x800000, val - 0x1000000, val)
        data = val.astype(np.float32) / 8388608.0
    elif (not is_float) and bits == 32:
        data = np.frombuffer(raw, dtype='<i4').astype(np.float32) / 2147483648.0
    else:
        raise RuntimeError(f'不支持的 WASAPI 位深: bits={bits}, is_float={is_float}')
    if channels > 1:
        usable = (data.size // channels) * channels
        data = data[:usable].reshape(-1, channels).mean(axis=1)
    return np.ascontiguousarray(data, dtype=np.float32)


def has_wasapi_loopback() -> bool:
    """Check whether native Windows WASAPI loopback capture is available (zero pip deps)."""
    if sys.platform != 'win32':
        return False
    ole32 = ctypes.windll.ole32
    _configure_ole32(ole32)
    hr_init = ole32.CoInitializeEx(None, 0)
    own_com = hr_init >= 0
    if not own_com and (hr_init & 0xFFFFFFFF) != _RPC_E_CHANGED_MODE:
        return False
    enum_p = ctypes.c_void_p()
    dev_p = ctypes.c_void_p()
    try:
        clsid = _GUID.from_str(_CLSID_MM_DEVICE_ENUMERATOR)
        iid_enum = _GUID.from_str(_IID_IMM_DEVICE_ENUMERATOR)
        hr = ole32.CoCreateInstance(
            ctypes.byref(clsid), None, _CLSCTX_ALL, ctypes.byref(iid_enum), ctypes.byref(enum_p)
        )
        if hr < 0 or not enum_p.value:
            return False
        get_def = _com_vt_fn(
            enum_p, 4, ctypes.c_long, ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p)
        )
        hr = get_def(enum_p, 0, 0, ctypes.byref(dev_p))
        return hr >= 0 and bool(dev_p.value)
    except Exception:                                       # noqa: BLE001
        return False
    finally:
        _com_release(dev_p)
        _com_release(enum_p)
        if own_com:
            ole32.CoUninitialize()


class WasapiLoopbackCapture:
    """Zero-dependency native Windows WASAPI loopback capture resampled to 16 kHz mono float32."""

    def __init__(self, callback: Callable[[np.ndarray], None], sample_rate: int = 16000,
                 chunk_ms: int = 100, on_error: Optional[Callable[[Exception], None]] = None):
        self.callback = callback
        self.sample_rate = int(sample_rate)
        self.chunk_ms = max(20, int(chunk_ms))
        self.on_error = on_error
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._init_err: Optional[Exception] = None
        self._thread: Optional[threading.Thread] = None

    def start(self):
        if sys.platform != 'win32':
            raise RuntimeError('WasapiLoopbackCapture 仅支持 Windows')
        self._stop.clear()
        self._ready.clear()
        self._init_err = None
        self._thread = threading.Thread(target=self._run, name='liv-wasapi-in', daemon=True)
        self._thread.start()
        if not self._ready.wait(timeout=3.0):
            self._stop.set()
            raise RuntimeError('WASAPI 系统声音初始化超时')
        if self._init_err is not None:
            err = self._init_err
            self._thread.join(timeout=2.0)
            self._thread = None
            raise err

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None

    def _emit_block(self, block: np.ndarray, src_sr: int):
        out = block
        if src_sr != self.sample_rate and out.size:
            g = math.gcd(src_sr, self.sample_rate)
            from scipy.signal import resample_poly
            out = resample_poly(out, self.sample_rate // g, src_sr // g).astype(np.float32)
        if out.size:
            try:
                self.callback(out)
            except Exception:                               # noqa: BLE001
                pass

    def _run(self):
        ole32 = ctypes.windll.ole32
        _configure_ole32(ole32)
        hr_init = ole32.CoInitializeEx(None, 0)
        own_com = hr_init >= 0
        enum_p = ctypes.c_void_p()
        dev_p = ctypes.c_void_p()
        ac_p = ctypes.c_void_p()
        cap_p = ctypes.c_void_p()
        fmt_p = ctypes.c_void_p()
        started = False
        try:
            if not own_com and (hr_init & 0xFFFFFFFF) != _RPC_E_CHANGED_MODE:
                raise RuntimeError(f'CoInitializeEx failed: 0x{hr_init & 0xFFFFFFFF:08x}')
            clsid = _GUID.from_str(_CLSID_MM_DEVICE_ENUMERATOR)
            iid_enum = _GUID.from_str(_IID_IMM_DEVICE_ENUMERATOR)
            iid_ac = _GUID.from_str(_IID_IAUDIO_CLIENT)
            iid_cap = _GUID.from_str(_IID_IAUDIO_CAPTURE_CLIENT)

            hr = ole32.CoCreateInstance(
                ctypes.byref(clsid), None, _CLSCTX_ALL, ctypes.byref(iid_enum), ctypes.byref(enum_p)
            )
            if hr < 0 or not enum_p.value:
                raise RuntimeError(f'CoCreateInstance(MMDeviceEnumerator) failed: 0x{hr & 0xFFFFFFFF:08x}')

            get_def = _com_vt_fn(
                enum_p, 4, ctypes.c_long, ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p)
            )
            hr = get_def(enum_p, 0, 0, ctypes.byref(dev_p))
            if hr < 0 or not dev_p.value:
                raise RuntimeError(f'未找到默认播放设备 (GetDefaultAudioEndpoint): 0x{hr & 0xFFFFFFFF:08x}')

            activate = _com_vt_fn(
                dev_p, 3, ctypes.c_long,
                ctypes.POINTER(_GUID), ctypes.c_uint32, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p),
            )
            hr = activate(dev_p, ctypes.byref(iid_ac), _CLSCTX_ALL, None, ctypes.byref(ac_p))
            if hr < 0 or not ac_p.value:
                raise RuntimeError(f'Activate(IAudioClient) failed: 0x{hr & 0xFFFFFFFF:08x}')

            get_mix = _com_vt_fn(ac_p, 8, ctypes.c_long, ctypes.POINTER(ctypes.c_void_p))
            hr = get_mix(ac_p, ctypes.byref(fmt_p))
            if hr < 0 or not fmt_p.value:
                raise RuntimeError(f'GetMixFormat failed: 0x{hr & 0xFFFFFFFF:08x}')

            channels, src_sr, bits, is_float, block_align = _parse_wasapi_mix_format(fmt_p)

            init_fn = _com_vt_fn(
                ac_p, 3, ctypes.c_long,
                ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int64, ctypes.c_int64,
                ctypes.c_void_p, ctypes.c_void_p,
            )
            hr = init_fn(ac_p, _AUDCLNT_SHAREMODE_SHARED, _AUDCLNT_STREAMFLAGS_LOOPBACK, 10_000_000, 0, fmt_p, None)
            if hr < 0:
                raise RuntimeError(f'IAudioClient::Initialize(LOOPBACK) failed: 0x{hr & 0xFFFFFFFF:08x}')

            get_svc = _com_vt_fn(ac_p, 14, ctypes.c_long, ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_void_p))
            hr = get_svc(ac_p, ctypes.byref(iid_cap), ctypes.byref(cap_p))
            if hr < 0 or not cap_p.value:
                raise RuntimeError(f'GetService(IAudioCaptureClient) failed: 0x{hr & 0xFFFFFFFF:08x}')

            start_fn = _com_vt_fn(ac_p, 10, ctypes.c_long)
            hr = start_fn(ac_p)
            if hr < 0:
                raise RuntimeError(f'IAudioClient::Start failed: 0x{hr & 0xFFFFFFFF:08x}')
            started = True
            self._ready.set()

            next_pkt = _com_vt_fn(cap_p, 5, ctypes.c_long, ctypes.POINTER(ctypes.c_uint32))
            get_buf = _com_vt_fn(
                cap_p, 3, ctypes.c_long,
                ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_uint32),
                ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_uint64),
            )
            rel_buf = _com_vt_fn(cap_p, 4, ctypes.c_long, ctypes.c_uint32)

            src_chunk = max(1, int(round(src_sr * self.chunk_ms / 1000.0)))
            dst_chunk = max(1, int(round(self.sample_rate * self.chunk_ms / 1000.0)))
            chunk_sec = self.chunk_ms / 1000.0
            acc = np.empty(0, dtype=np.float32)
            last_emit = time.perf_counter()

            while not self._stop.is_set():
                pkt_frames = ctypes.c_uint32(0)
                hr = next_pkt(cap_p, ctypes.byref(pkt_frames))
                if hr < 0:
                    raise RuntimeError(f'GetNextPacketSize failed: 0x{hr & 0xFFFFFFFF:08x}')
                got_any = False
                while pkt_frames.value > 0 and not self._stop.is_set():
                    got_any = True
                    data_p = ctypes.c_void_p()
                    n_frames = ctypes.c_uint32(0)
                    flags = ctypes.c_uint32(0)
                    dev_pos = ctypes.c_uint64(0)
                    qpc_pos = ctypes.c_uint64(0)
                    hr = get_buf(
                        cap_p, ctypes.byref(data_p), ctypes.byref(n_frames),
                        ctypes.byref(flags), ctypes.byref(dev_pos), ctypes.byref(qpc_pos),
                    )
                    if hr < 0:
                        raise RuntimeError(f'GetBuffer failed: 0x{hr & 0xFFFFFFFF:08x}')
                    nf = int(n_frames.value)
                    try:
                        if nf > 0:
                            if flags.value & _AUDCLNT_BUFFERFLAGS_SILENT or not data_p.value:
                                mono = np.zeros(nf, dtype=np.float32)
                            else:
                                raw = ctypes.string_at(data_p.value, nf * block_align)
                                mono = _decode_wasapi_buffer(raw, channels, bits, is_float)
                            if mono.size:
                                acc = np.concatenate([acc, mono]) if acc.size else mono
                    finally:
                        rel_buf(cap_p, n_frames.value)
                    hr = next_pkt(cap_p, ctypes.byref(pkt_frames))
                    if hr < 0:
                        raise RuntimeError(f'GetNextPacketSize failed: 0x{hr & 0xFFFFFFFF:08x}')

                while acc.size >= src_chunk and not self._stop.is_set():
                    blk = acc[:src_chunk]
                    acc = acc[src_chunk:]
                    self._emit_block(blk, src_sr)
                    last_emit = time.perf_counter()

                if not got_any:
                    now = time.perf_counter()
                    if now - last_emit >= chunk_sec:
                        last_emit = now
                        try:
                            self.callback(np.zeros(dst_chunk, dtype=np.float32))
                        except Exception:                   # noqa: BLE001
                            pass
                    else:
                        time.sleep(0.01)
        except Exception as exc:                            # noqa: BLE001
            if not self._ready.is_set():
                self._init_err = exc
            elif self.on_error is not None:
                try:
                    self.on_error(exc)
                except Exception:                           # noqa: BLE001
                    pass
        finally:
            self._ready.set()
            if started and ac_p.value:
                try:
                    _com_vt_fn(ac_p, 11, ctypes.c_long)(ac_p)
                except Exception:                           # noqa: BLE001
                    pass
            if fmt_p.value:
                ole32.CoTaskMemFree(fmt_p)
            _com_release(cap_p)
            _com_release(ac_p)
            _com_release(dev_p)
            _com_release(enum_p)
            if own_com:
                ole32.CoUninitialize()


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
