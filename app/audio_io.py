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
from typing import Callable, List, Optional, Tuple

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


class _WAVEOUTCAPSW(ctypes.Structure):
    _fields_ = [
        ('wMid', ctypes.c_uint16),
        ('wPid', ctypes.c_uint16),
        ('vDriverVersion', ctypes.c_uint32),
        ('szPname', ctypes.c_wchar * 32),
        ('dwFormats', ctypes.c_uint32),
        ('wChannels', ctypes.c_uint16),
        ('wReserved1', ctypes.c_uint16),
        ('dwSupport', ctypes.c_uint32),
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
    winmm.waveOutGetNumDevs.argtypes = []
    winmm.waveOutGetNumDevs.restype = u32
    winmm.waveOutGetDevCapsW.argtypes = [size_t, ctypes.POINTER(_WAVEOUTCAPSW), u32]
    winmm.waveOutGetDevCapsW.restype = u32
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


def _decode_wasapi_buffer(raw: bytes, channels: int, bits: int, is_float: bool,
                          capture_channel: str = 'mix') -> np.ndarray:
    """Decode raw WASAPI PCM/float bytes into mono float32 samples in [-1, 1].

    capture_channel:
      - 'mix': average all channels (default, backward compatible)
      - 'left': extract channel 0 only (isolates from right-channel dubbing)
      - 'right': extract channel 1 only (or ch 0 if mono)
    """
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
        frames = data[:usable].reshape(-1, channels)
        cc = str(capture_channel or 'mix').lower()
        if cc == 'left':
            data = frames[:, 0]
        elif cc == 'right':
            data = frames[:, 1]
        else:
            data = frames.mean(axis=1)
    return np.ascontiguousarray(data, dtype=np.float32)


def _decode_wasapi_stereo(raw: bytes, channels: int, bits: int, is_float: bool) -> np.ndarray:
    """Decode raw WASAPI PCM/float bytes into stereo float32 array of shape (N, 2)."""
    channels = max(1, int(channels))
    if not raw:
        return np.zeros((0, 2), dtype=np.float32)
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
    usable = (data.size // channels) * channels
    frames = data[:usable].reshape(-1, channels)
    if channels == 1:
        stereo = np.repeat(frames, 2, axis=1)
    else:
        stereo = frames[:, :2]
    return np.ascontiguousarray(stereo, dtype=np.float32)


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
                 chunk_ms: int = 100, on_error: Optional[Callable[[Exception], None]] = None,
                 capture_channel: str = 'mix',
                 bg_callback: Optional[Callable[[int, bytes, int, int], None]] = None):
        self.callback = callback
        self.bg_callback = bg_callback
        self.sample_rate = int(sample_rate)
        self.chunk_ms = max(20, int(chunk_ms))
        self.on_error = on_error
        cc = str(capture_channel or 'mix').lower()
        self.capture_channel = cc if cc in ('left', 'right', 'mix') else 'mix'
        self._bg_sample_index = 0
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

    def _emit_bg_block(self, stereo_block: np.ndarray, src_sr: int):
        if self.bg_callback is None or not stereo_block.size:
            return
        out = stereo_block
        if src_sr != 48000:
            g = math.gcd(src_sr, 48000)
            from scipy.signal import resample_poly
            out = resample_poly(out, 48000 // g, src_sr // g, axis=0).astype(np.float32)
        if out.shape[0] > 0:
            pcm = (np.clip(out, -1.0, 1.0) * 32767.0).astype('<i2').tobytes()
            idx = self._bg_sample_index
            self._bg_sample_index += int(out.shape[0])
            try:
                self.bg_callback(idx, pcm, 48000, 2)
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
            bg_chunk_48k = max(1, int(round(48000 * self.chunk_ms / 1000.0)))
            chunk_sec = self.chunk_ms / 1000.0
            acc = np.empty(0, dtype=np.float32)
            acc_bg = np.zeros((0, 2), dtype=np.float32)
            self._bg_sample_index = 0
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
                                stereo = np.zeros((nf, 2), dtype=np.float32) if self.bg_callback is not None else None
                            else:
                                raw = ctypes.string_at(data_p.value, nf * block_align)
                                mono = _decode_wasapi_buffer(
                                    raw, channels, bits, is_float,
                                    capture_channel=self.capture_channel,
                                )
                                stereo = (
                                    _decode_wasapi_stereo(raw, channels, bits, is_float)
                                    if self.bg_callback is not None else None
                                )
                            if mono.size:
                                acc = np.concatenate([acc, mono]) if acc.size else mono
                            if stereo is not None and stereo.shape[0] > 0:
                                acc_bg = np.concatenate([acc_bg, stereo], axis=0) if acc_bg.shape[0] else stereo
                    finally:
                        rel_buf(cap_p, n_frames.value)
                    hr = next_pkt(cap_p, ctypes.byref(pkt_frames))
                    if hr < 0:
                        raise RuntimeError(f'GetNextPacketSize failed: 0x{hr & 0xFFFFFFFF:08x}')

                while acc.size >= src_chunk and not self._stop.is_set():
                    blk = acc[:src_chunk]
                    acc = acc[src_chunk:]
                    self._emit_block(blk, src_sr)
                    if self.bg_callback is not None and acc_bg.shape[0] >= src_chunk:
                        bg_blk = acc_bg[:src_chunk]
                        acc_bg = acc_bg[src_chunk:]
                        self._emit_bg_block(bg_blk, src_sr)
                    last_emit = time.perf_counter()

                if not got_any:
                    now = time.perf_counter()
                    if now - last_emit >= chunk_sec:
                        last_emit = now
                        try:
                            self.callback(np.zeros(dst_chunk, dtype=np.float32))
                        except Exception:                   # noqa: BLE001
                            pass
                        if self.bg_callback is not None:
                            z_pcm = np.zeros((bg_chunk_48k, 2), dtype='<i2').tobytes()
                            idx = self._bg_sample_index
                            self._bg_sample_index += bg_chunk_48k
                            try:
                                self.bg_callback(idx, z_pcm, 48000, 2)
                            except Exception:               # noqa: BLE001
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


_HEADPHONE_KEYWORDS = (
    '耳机', '头戴', '耳麦', 'headphone', 'headset', 'earphone', 'earbud',
    'airpods', 'buds', 'plantronics', 'jabra', 'poly', 'bose', 'sennheiser',
    'bluetooth', 'hands-free', 'usb audio',
)


def _is_headphone_name(name: str) -> bool:
    low = (name or '').lower()
    return any(kw in low for kw in _HEADPHONE_KEYWORDS)


def list_output_devices() -> List[dict]:
    """Enumerate Windows audio output devices (zero external packages)."""
    out: List[dict] = []
    if sys.platform == 'win32':
        try:
            winmm = ctypes.windll.winmm
            _configure_winmm(winmm)
            n = int(winmm.waveOutGetNumDevs())
            caps = _WAVEOUTCAPSW()
            for i in range(n):
                rc = winmm.waveOutGetDevCapsW(i, ctypes.byref(caps), ctypes.sizeof(caps))
                if rc == 0:
                    raw = caps.szPname
                    out.append({
                        'id': i,
                        'name': f'{i}: {raw}',
                        'raw_name': raw,
                        'is_headphone': _is_headphone_name(raw),
                    })
        except Exception:                                   # noqa: BLE001
            pass
    out.append({
        'id': -1,
        'name': '系统默认输出设备',
        'raw_name': '',
        'is_headphone': False,
    })
    return out


def pick_default_output_device(devices: Optional[List[dict]] = None) -> dict:
    """Prefer a headphone/headset output device to prevent echo loop; else system default."""
    devs = devices if devices is not None else list_output_devices()
    for d in devs:
        if d.get('is_headphone'):
            return d
    for d in devs:
        if int(d.get('id', -1)) == -1:
            return d
    return devs[0] if devs else {'id': -1, 'name': '系统默认输出设备', 'raw_name': '', 'is_headphone': False}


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
    """Jitter-smoothed streaming 24 kHz mono PCM player with device selection, adaptive catch-up, and WAV dump.

    Buffers ~450 ms initially (250 ms on underrun recovery) and streams continuous 40 ms
    multi-buffered WinMM frames with 15 ms linear fade-out/fade-in. In live catch-up mode,
    gently accelerates playback (1.00x–1.18x) when buffer > 2.0 s, compresses silence pauses
    at 2.0x when buffer > 2.5 s, and caps the buffer at 8.0 s to prevent runaway lag.
    """

    def __init__(self, sample_rate: int = 24000, volume: float = 1.0, muted: bool = False,
                 wav_path: Optional[str] = None, device_id: int = -1, prebuffer_ms: int = 450,
                 channel_mode: str = 'both', catchup: bool = True,
                 max_buffer_sec: Optional[float] = None, recover_ms: Optional[int] = None):
        self.sample_rate = int(sample_rate)
        self.volume = max(0.0, min(2.0, float(volume)))
        self.muted = bool(muted)
        self.channel_mode = self._normalize_channel_mode(channel_mode)
        self.wav_path = wav_path
        self.device_id = int(device_id)
        self.prebuffer_ms = max(80, min(2000, int(prebuffer_ms)))
        self.prebuffer_samples = int(round(self.sample_rate * (self.prebuffer_ms / 1000.0)))
        rec_ms = min(self.prebuffer_ms, 250) if recover_ms is None else max(40, int(recover_ms))
        self.recover_samples = int(round(self.sample_rate * (rec_ms / 1000.0)))
        self.frame_samples = max(240, int(round(self.sample_rate * 0.04)))
        self.fade_samples = max(48, int(round(self.sample_rate * 0.015)))
        self.catchup = bool(catchup)
        cap_s = float(max_buffer_sec) if max_buffer_sec is not None else (8.0 if self.catchup else 30.0)
        self.max_buffer_samples = max(self.sample_rate * 2, int(round(self.sample_rate * cap_s)))
        self._buf_lock = threading.Lock()
        self._buf_chunks: List[np.ndarray] = []
        self._buf_samples = 0
        self._buf_offset = 0
        self._eof = False
        self._primed = False
        self._was_playing = False
        self._need_fade_in = False
        self._last_sample = 0.0
        self._cur_rate = 1.0
        self.dropped_samples = 0
        self._thread: Optional[threading.Thread] = None
        self._wav: Optional[wave.Wave_write] = None
        self._running = False
        self._drain_on_stop = True
        self._max_drain_sec = 30.0
        self._abort_evt = threading.Event()
        self._data_evt = threading.Event()
        self.underruns = 0

    @property
    def buffered_ms(self) -> float:
        with self._buf_lock:
            return round((self._buf_samples / self.sample_rate) * 1000.0, 1)

    @property
    def playback_rate(self) -> float:
        return round(float(self._cur_rate), 2)

    @staticmethod
    def _normalize_channel_mode(mode: str) -> str:
        m = str(mode or 'both').lower()
        return m if m in ('both', 'left', 'right') else 'both'

    @staticmethod
    def _pack_stereo_pcm16(frame: np.ndarray, channel_mode: str = 'both') -> bytes:
        arr = np.asarray(frame, dtype=np.float32).reshape(-1)
        if not arr.size:
            return b''
        pcm = (np.clip(arr, -1.0, 1.0) * 32767.0).astype('<i2')
        stereo = np.zeros((arr.size, 2), dtype='<i2')
        mode = WinMMPCMPlayer._normalize_channel_mode(channel_mode)
        if mode == 'right':
            stereo[:, 1] = pcm
        elif mode == 'left':
            stereo[:, 0] = pcm
        else:
            stereo[:, 0] = pcm
            stereo[:, 1] = pcm
        return stereo.tobytes()

    def set_volume(self, volume: float):
        self.volume = max(0.0, min(2.0, float(volume)))

    def set_muted(self, muted: bool):
        self.muted = bool(muted)

    def set_channel_mode(self, mode: str):
        self.channel_mode = self._normalize_channel_mode(mode)

    def abort(self):
        """Interrupt any in-progress tail drain immediately."""
        self._drain_on_stop = False
        self._abort_evt.set()
        self._data_evt.set()

    def start(self):
        if self._running:
            return
        self._abort_evt.clear()
        self._data_evt.clear()
        self._drain_on_stop = True
        self._running = True
        with self._buf_lock:
            self._buf_chunks.clear()
            self._buf_samples = 0
            self._buf_offset = 0
            self._eof = False
            self._primed = False
            self._was_playing = False
            self._need_fade_in = False
            self._last_sample = 0.0
            self._cur_rate = 1.0
        self.dropped_samples = 0
        self.underruns = 0
        if self.wav_path:
            wf = wave.open(self.wav_path, 'wb')
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(self.sample_rate)
            self._wav = wf
        if sys.platform == 'win32':
            self._thread = threading.Thread(target=self._run, name='liv-pcm-out', daemon=True)
            self._thread.start()

    def _consume_locked(self, count: int) -> np.ndarray:
        """Consume up to count samples from the internal chunk list (caller holds _buf_lock)."""
        take_total = min(count, self._buf_samples)
        buf = np.zeros(take_total, dtype=np.float32)
        got = 0
        while got < take_total and self._buf_chunks:
            head = self._buf_chunks[0]
            avail = head.size - self._buf_offset
            take = min(take_total - got, avail)
            buf[got:got + take] = head[self._buf_offset:self._buf_offset + take]
            got += take
            self._buf_offset += take
            self._buf_samples -= take
            if self._buf_offset >= head.size:
                self._buf_chunks.pop(0)
                self._buf_offset = 0
        return buf[:got]

    def _peek_max_abs_locked(self, count: int) -> float:
        rem = min(count, self._buf_samples)
        max_abs = 0.0
        offset = self._buf_offset
        for ch in self._buf_chunks:
            if rem <= 0:
                break
            seg = ch[offset:offset + rem]
            if seg.size:
                m = float(np.max(np.abs(seg)))
                if m > max_abs:
                    max_abs = m
                rem -= int(seg.size)
            offset = 0
        return max_abs

    def _pop_frame(self, n: int) -> Tuple[np.ndarray, bool]:
        """Pop up to n samples under jitter-buffer state machine. Returns (frame, has_audio)."""
        with self._buf_lock:
            if not self._primed:
                target = self.prebuffer_samples if not self._was_playing else self.recover_samples
                if self._buf_samples < target and not (self._eof and self._buf_samples > 0):
                    return np.zeros(n, dtype=np.float32), False
                self._primed = True
                self._need_fade_in = True
                self._was_playing = True
            if self._buf_samples <= 0:
                self._primed = False
                self._cur_rate = 1.0
                if not self._eof:
                    self.underruns += 1
                return np.zeros(n, dtype=np.float32), False

            buf_sec = self._buf_samples / self.sample_rate
            if self.catchup and not self._eof and buf_sec > 2.0:
                if buf_sec <= 5.0:
                    target_rate = 1.0 + 0.12 * ((buf_sec - 2.0) / 3.0)
                else:
                    target_rate = min(1.18, 1.12 + 0.06 * ((buf_sec - 5.0) / 3.0))
                self._cur_rate += (target_rate - self._cur_rate) * 0.25
                eff_rate = self._cur_rate
                if buf_sec > 2.5 and self._peek_max_abs_locked(min(n, self._buf_samples)) < 0.008:
                    eff_rate = max(eff_rate, 2.0)
                consume_n = min(self._buf_samples, max(n, int(round(n * eff_rate))))
                raw = self._consume_locked(consume_n)
                if raw.size > n and raw.size >= 2:
                    idx = np.linspace(0.0, raw.size - 1, n, dtype=np.float32)
                    out = np.interp(idx, np.arange(raw.size, dtype=np.float32), raw).astype(np.float32)
                    got = n
                else:
                    out = np.zeros(n, dtype=np.float32)
                    got = int(raw.size)
                    out[:got] = raw
            else:
                self._cur_rate += (1.0 - self._cur_rate) * 0.25
                if abs(self._cur_rate - 1.0) < 0.005:
                    self._cur_rate = 1.0
                raw = self._consume_locked(n)
                out = np.zeros(n, dtype=np.float32)
                got = int(raw.size)
                out[:got] = raw

            if self._need_fade_in and got > 0:
                fn = min(self.fade_samples, got)
                out[:fn] *= np.linspace(0.0, 1.0, fn, dtype=np.float32)
                self._need_fade_in = False

            if got < n:
                # Ran dry mid-frame: smooth fade-out to avoid click/pop
                self._primed = False
                if not self._eof:
                    self.underruns += 1
                if got > 0:
                    fn = min(self.fade_samples, got)
                    out[got - fn:got] *= np.linspace(1.0, 0.0, fn, dtype=np.float32)
            return out, True

    def write(self, samples: np.ndarray):
        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        if not arr.size:
            return
        if self._wav is not None:
            scaled_wav = np.clip(arr * self.volume, -1.0, 1.0)
            try:
                self._wav.writeframes((scaled_wav * 32767.0).astype('<i2').tobytes())
            except Exception:                               # noqa: BLE001
                pass
        if not self.muted and self._running:
            chunk = arr.copy()
            overflowed = False
            with self._buf_lock:
                self._buf_chunks.append(chunk)
                self._buf_samples += int(chunk.size)
                while self._buf_samples > self.max_buffer_samples and self._buf_chunks:
                    overflowed = True
                    drop = self._buf_chunks[0].size - self._buf_offset
                    if self._buf_samples - drop >= self.max_buffer_samples:
                        self._buf_chunks.pop(0)
                        self._buf_offset = 0
                        self._buf_samples -= drop
                        self.dropped_samples += int(drop)
                    else:
                        excess = self._buf_samples - self.max_buffer_samples
                        self._buf_offset += excess
                        self._buf_samples -= excess
                        self.dropped_samples += int(excess)
                if overflowed and self._primed:
                    self._need_fade_in = True
            self._data_evt.set()

    def stop(self, drain: bool = True, max_drain_sec: float = 30.0):
        if not self._running and self._thread is None and self._wav is None:
            return
        self._running = False
        self._drain_on_stop = bool(drain)
        self._max_drain_sec = max(1.0, float(max_drain_sec))
        with self._buf_lock:
            self._eof = True
            if not drain:
                self._buf_chunks.clear()
                self._buf_samples = 0
                self._buf_offset = 0
        if not drain:
            self._abort_evt.set()
        self._data_evt.set()
        if self._thread is not None:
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
        fmt = _make_pcm_fmt(self.sample_rate, 2, 16)
        hwo = ctypes.c_void_p()
        dev = WAVE_MAPPER if self.device_id < 0 else int(self.device_id)
        rc = winmm.waveOutOpen(ctypes.byref(hwo), dev, ctypes.byref(fmt), 0, 0, CALLBACK_NULL)
        if rc != 0 and dev != WAVE_MAPPER:
            rc = winmm.waveOutOpen(ctypes.byref(hwo), WAVE_MAPPER, ctypes.byref(fmt), 0, 0, CALLBACK_NULL)
        if rc != 0:
            return

        num_bufs = 8
        frame_bytes = self.frame_samples * 4
        raw_bufs = [ctypes.create_string_buffer(frame_bytes) for _ in range(num_bufs)]
        hdrs = []
        in_flight = [False] * num_bufs
        for b in raw_bufs:
            h = _WAVEHDR()
            h.lpData = ctypes.addressof(b)
            h.dwBufferLength = frame_bytes
            hdrs.append(h)

        drain_deadline: Optional[float] = None
        try:
            while not self._abort_evt.is_set():
                # Reclaim completed buffers
                for i in range(num_bufs):
                    if in_flight[i] and (hdrs[i].dwFlags & WHDR_DONE):
                        winmm.waveOutUnprepareHeader(hwo, ctypes.byref(hdrs[i]), ctypes.sizeof(hdrs[i]))
                        in_flight[i] = False

                with self._buf_lock:
                    eof = self._eof
                    rem = self._buf_samples
                if eof and rem <= 0:
                    if not any(in_flight):
                        break
                    if drain_deadline is None:
                        drain_deadline = time.perf_counter() + min(self._max_drain_sec, 4.0)
                    elif time.perf_counter() >= drain_deadline:
                        break
                    time.sleep(0.015)
                    continue

                queued_any = False
                for i in range(num_bufs):
                    if in_flight[i]:
                        continue
                    frame, has_audio = self._pop_frame(self.frame_samples)
                    if not has_audio:
                        if not any(in_flight):
                            break
                        # Keep hardware stream smooth with quiet zero frame while draining/underrun
                        if self._abort_evt.is_set():
                            break
                    if self.muted:
                        frame = np.zeros(self.frame_samples, dtype=np.float32)
                    scaled = np.clip(frame * self.volume, -1.0, 1.0)
                    pcm_bytes = self._pack_stereo_pcm16(scaled, self.channel_mode)
                    ctypes.memmove(raw_bufs[i], pcm_bytes, frame_bytes)
                    hdrs[i].dwFlags = 0
                    hdrs[i].dwBufferLength = frame_bytes
                    winmm.waveOutPrepareHeader(hwo, ctypes.byref(hdrs[i]), ctypes.sizeof(hdrs[i]))
                    winmm.waveOutWrite(hwo, ctypes.byref(hdrs[i]), ctypes.sizeof(hdrs[i]))
                    in_flight[i] = True
                    queued_any = True
                    if not has_audio:
                        break

                if not queued_any and not any(in_flight):
                    self._data_evt.wait(0.025)
                    self._data_evt.clear()
                else:
                    time.sleep(0.01)
        finally:
            if any(in_flight) or self._abort_evt.is_set():
                winmm.waveOutReset(hwo)
            for i in range(num_bufs):
                if in_flight[i]:
                    winmm.waveOutUnprepareHeader(hwo, ctypes.byref(hdrs[i]), ctypes.sizeof(hdrs[i]))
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


def load_audio_stereo_48k(path: str) -> np.ndarray:
    """Load wav/flac audio file as stereo float32 (N, 2) at 48 kHz."""
    try:
        import soundfile as sf
        data, sr = sf.read(path, dtype='float32', always_2d=True)
    except ImportError:
        with wave.open(path, 'rb') as wf:
            sr = wf.getframerate()
            ch = wf.getnchannels()
            raw = wf.readframes(wf.getnframes())
            arr = np.frombuffer(raw, dtype='<i2').astype(np.float32) / 32768.0
            data = arr.reshape(-1, max(1, ch))
    if data.shape[1] == 1:
        stereo = np.repeat(data, 2, axis=1)
    else:
        stereo = data[:, :2]
    stereo = np.asarray(stereo, dtype=np.float32)
    if int(sr) != 48000 and stereo.shape[0] > 0:
        g = math.gcd(int(sr), 48000)
        from scipy.signal import resample_poly
        stereo = resample_poly(stereo, 48000 // g, int(sr) // g, axis=0).astype(np.float32)
    return stereo


class BGMMixerPlayer:
    """Timestamp-aligned 48 kHz stereo mixer & WinMM player for BGM + dubbing Phase 1.

    Pure-Python render_frame(n_frames) is deterministic and directly unit-testable without
    opening Windows audio hardware.
    """

    SR = 48000
    XFADE_FRAMES = 576   # 12 ms linear crossfade between fallback orig and separated BGM

    def __init__(self, *, delay_sec: float = 12.0, bg_duck_db: float = -4.0,
                 orig_duck_db: float = -15.0, use_orig_fallback: bool = True,
                 volume: float = 1.0, muted: bool = False,
                 wav_path: Optional[str] = None, device_id: int = -1):
        self.delay_sec = max(0.0, float(delay_sec))
        self.delay_frames = int(round(self.delay_sec * self.SR))
        self.bg_duck_gain = float(10.0 ** (float(bg_duck_db) / 20.0)) if bg_duck_db > -55.0 else 0.0
        self.orig_duck_gain = float(10.0 ** (float(orig_duck_db) / 20.0)) if orig_duck_db > -55.0 else 0.0
        self.use_orig_fallback = bool(use_orig_fallback)
        self.volume = max(0.0, min(2.0, float(volume)))
        self.muted = bool(muted)
        self.wav_path = wav_path
        self.device_id = int(device_id)
        self.frame_samples = 1920  # 40 ms @ 48 kHz

        self._lock = threading.Lock()
        self._base_frame = 0
        self._play_frame = 0
        self._input_frame = 0
        self._dub_cursor = 0
        self._last_write_id = -1
        self._orig_buf = np.zeros((0, 2), dtype=np.float32)
        self._bgm_buf = np.zeros((0, 2), dtype=np.float32)
        self._bgm_mask = np.zeros(0, dtype=bool)
        self._dub_buf = np.zeros(0, dtype=np.float32)
        self._dub_mask = np.zeros(0, dtype=bool)
        self._cur_duck_env = 1.0
        self._cur_bgm_blend = 0.0
        self._eof = False
        self._running = False
        self._abort_evt = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._wav: Optional[wave.Wave_write] = None
        self.bg_blocks = 0
        self.dub_blocks = 0

    @property
    def buffered_ms(self) -> float:
        with self._lock:
            lead = max(0, self._input_frame - self._play_frame)
            return round((lead / self.SR) * 1000.0, 1)

    @property
    def playback_rate(self) -> float:
        return 1.0

    def set_volume(self, volume: float):
        self.volume = max(0.0, min(2.0, float(volume)))

    def set_muted(self, muted: bool):
        self.muted = bool(muted)

    def set_channel_mode(self, _mode: str):
        pass

    def _ensure_capacity_locked(self, end_frame: int):
        need = int(end_frame) - self._base_frame
        cur = self._orig_buf.shape[0]
        if need <= cur:
            return
        grow = max(need - cur, self.SR * 4)
        self._orig_buf = np.concatenate([self._orig_buf, np.zeros((grow, 2), dtype=np.float32)], axis=0)
        self._bgm_buf = np.concatenate([self._bgm_buf, np.zeros((grow, 2), dtype=np.float32)], axis=0)
        self._bgm_mask = np.concatenate([self._bgm_mask, np.zeros(grow, dtype=bool)], axis=0)
        self._dub_buf = np.concatenate([self._dub_buf, np.zeros(grow, dtype=np.float32)], axis=0)
        self._dub_mask = np.concatenate([self._dub_mask, np.zeros(grow, dtype=bool)], axis=0)

    def _trim_locked(self):
        consumed = self._play_frame - self._base_frame
        if consumed >= self.SR:
            self._orig_buf = self._orig_buf[consumed:].copy()
            self._bgm_buf = self._bgm_buf[consumed:].copy()
            self._bgm_mask = self._bgm_mask[consumed:].copy()
            self._dub_buf = self._dub_buf[consumed:].copy()
            self._dub_mask = self._dub_mask[consumed:].copy()
            self._base_frame = self._play_frame

    def push_orig_48k(self, sample_index: int, stereo_f32: np.ndarray):
        arr = np.asarray(stereo_f32, dtype=np.float32)
        if arr.ndim == 1:
            arr = np.stack([arr, arr], axis=1)
        n = int(arr.shape[0])
        if n <= 0:
            return
        with self._lock:
            idx = int(sample_index)
            if idx + n > self._input_frame:
                self._input_frame = idx + n
            if not self.use_orig_fallback:
                return
            if idx < self._play_frame:
                skip = self._play_frame - idx
                if skip >= n:
                    return
                arr = arr[skip:]
                idx = self._play_frame
                n = int(arr.shape[0])
            self._ensure_capacity_locked(idx + n)
            rel = idx - self._base_frame
            self._orig_buf[rel:rel + n] = arr[:n, :2]

    def push_bgm_48k(self, t_start: float, stereo_f32: np.ndarray):
        arr = np.asarray(stereo_f32, dtype=np.float32)
        if arr.ndim == 1:
            arr = np.stack([arr, arr], axis=1)
        n = int(arr.shape[0])
        if n <= 0:
            return
        idx = int(round(float(t_start) * self.SR))
        with self._lock:
            if idx < self._play_frame:
                skip = self._play_frame - idx
                if skip >= n:
                    return
                arr = arr[skip:]
                idx = self._play_frame
                n = int(arr.shape[0])
            self._ensure_capacity_locked(idx + n)
            rel = idx - self._base_frame
            self._bgm_buf[rel:rel + n] = arr[:n, :2]
            self._bgm_mask[rel:rel + n] = True
            self.bg_blocks += 1

    def push_dub_24k(self, pcm_24k: np.ndarray, t_start: float, write_id: int = 0, sub_idx: int = 0):
        arr = np.asarray(pcm_24k, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return
        # Fast 2x linear upsample 24 kHz -> 48 kHz
        n48 = arr.size * 2
        up = np.empty(n48, dtype=np.float32)
        up[0::2] = arr
        if arr.size > 1:
            up[1:-1:2] = 0.5 * (arr[:-1] + arr[1:])
        up[-1] = arr[-1]
        with self._lock:
            if int(sub_idx) == 0 or int(write_id) != self._last_write_id:
                want = int(round(float(t_start) * self.SR))
                idx = max(self._play_frame + 1440, want, self._dub_cursor)
                self._last_write_id = int(write_id)
            else:
                idx = max(self._play_frame + 960, self._dub_cursor)
            self._ensure_capacity_locked(idx + n48)
            rel = idx - self._base_frame
            self._dub_buf[rel:rel + n48] += up
            self._dub_mask[rel:rel + n48] = True
            self._dub_cursor = idx + n48
            self.dub_blocks += 1

    def mark_eof(self):
        with self._lock:
            self._eof = True

    def render_frame(self, n_frames: int) -> Tuple[np.ndarray, bool]:
        """Render next n_frames stereo float32 (N, 2) once delay buffer is primed."""
        n = int(n_frames)
        with self._lock:
            if not self._eof and self._input_frame < self.delay_frames:
                return np.zeros((n, 2), dtype=np.float32), False
            if self._eof and self._play_frame >= max(self._input_frame, self._dub_cursor):
                return np.zeros((n, 2), dtype=np.float32), False
            self._ensure_capacity_locked(self._play_frame + n)
            rel = self._play_frame - self._base_frame
            orig = self._orig_buf[rel:rel + n]
            bgm = self._bgm_buf[rel:rel + n]
            bmask = self._bgm_mask[rel:rel + n]
            dub = self._dub_buf[rel:rel + n]
            dmask = self._dub_mask[rel:rel + n]

            # Smooth 12 ms crossfade between fallback orig and separated BGM
            blend = np.empty(n, dtype=np.float32)
            cur_b = self._cur_bgm_blend
            step_b = 1.0 / float(self.XFADE_FRAMES)
            for i in range(n):
                if bmask[i]:
                    cur_b = min(1.0, cur_b + step_b)
                else:
                    cur_b = max(0.0, cur_b - step_b)
                blend[i] = cur_b
            self._cur_bgm_blend = cur_b

            # Smooth duck envelope (30 ms attack / 100 ms release)
            duck = np.empty(n, dtype=np.float32)
            cur_d = self._cur_duck_env
            att = 1.0 / (0.03 * self.SR)
            rel_c = 1.0 / (0.10 * self.SR)
            dg = self.bg_duck_gain
            for i in range(n):
                tgt = dg if dmask[i] else 1.0
                if tgt < cur_d:
                    cur_d = max(tgt, cur_d - att)
                else:
                    cur_d = min(tgt, cur_d + rel_c)
                duck[i] = cur_d
            self._cur_duck_env = cur_d

            bed = orig * (self.orig_duck_gain * (1.0 - blend[:, None])) + bgm * (duck[:, None] * blend[:, None])
            out = np.clip(bed + (dub * self.volume)[:, None], -1.0, 1.0)
            self._play_frame += n
            self._trim_locked()
            return out, True

    def stats(self) -> dict:
        with self._lock:
            return {
                'play_sec': round(self._play_frame / self.SR, 2),
                'input_sec': round(self._input_frame / self.SR, 2),
                'bg_blocks': self.bg_blocks,
                'dub_blocks': self.dub_blocks,
            }

    def abort(self):
        self._abort_evt.set()

    def start(self):
        if self._running:
            return
        self._abort_evt.clear()
        self._running = True
        if self.wav_path:
            wf = wave.open(self.wav_path, 'wb')
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(self.SR)
            self._wav = wf
        if sys.platform == 'win32':
            self._thread = threading.Thread(target=self._run, name='liv-bgm-out', daemon=True)
            self._thread.start()

    def stop(self, drain: bool = True, max_drain_sec: float = 20.0):
        if not self._running and self._thread is None and self._wav is None:
            return
        self._running = False
        with self._lock:
            self._eof = True
        if not drain:
            self._abort_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=(max_drain_sec + 2.0) if drain else 3.0)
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
        fmt = _make_pcm_fmt(self.SR, 2, 16)
        hwo = ctypes.c_void_p()
        dev = WAVE_MAPPER if self.device_id < 0 else int(self.device_id)
        rc = winmm.waveOutOpen(ctypes.byref(hwo), dev, ctypes.byref(fmt), 0, 0, CALLBACK_NULL)
        if rc != 0 and dev != WAVE_MAPPER:
            rc = winmm.waveOutOpen(ctypes.byref(hwo), WAVE_MAPPER, ctypes.byref(fmt), 0, 0, CALLBACK_NULL)
        if rc != 0:
            return
        num_bufs = 8
        frame_bytes = self.frame_samples * 4
        raw_bufs = [ctypes.create_string_buffer(frame_bytes) for _ in range(num_bufs)]
        hdrs = []
        in_flight = [False] * num_bufs
        for b in raw_bufs:
            h = _WAVEHDR()
            h.lpData = ctypes.addressof(b)
            h.dwBufferLength = frame_bytes
            hdrs.append(h)
        try:
            while not self._abort_evt.is_set():
                for i in range(num_bufs):
                    if in_flight[i] and (hdrs[i].dwFlags & WHDR_DONE):
                        winmm.waveOutUnprepareHeader(hwo, ctypes.byref(hdrs[i]), ctypes.sizeof(hdrs[i]))
                        in_flight[i] = False
                queued_any = False
                for i in range(num_bufs):
                    if in_flight[i]:
                        continue
                    frame, has_audio = self.render_frame(self.frame_samples)
                    if not has_audio:
                        with self._lock:
                            done = self._eof and self._play_frame >= max(self._input_frame, self._dub_cursor)
                        if done and not any(in_flight):
                            return
                        break
                    if self._wav is not None:
                        try:
                            self._wav.writeframes((np.clip(frame, -1.0, 1.0) * 32767.0).astype('<i2').tobytes())
                        except Exception:                   # noqa: BLE001
                            pass
                    if self.muted:
                        frame = np.zeros_like(frame)
                    pcm_bytes = (np.clip(frame, -1.0, 1.0) * 32767.0).astype('<i2').tobytes()
                    ctypes.memmove(raw_bufs[i], pcm_bytes, frame_bytes)
                    hdrs[i].dwFlags = 0
                    hdrs[i].dwBufferLength = frame_bytes
                    winmm.waveOutPrepareHeader(hwo, ctypes.byref(hdrs[i]), ctypes.sizeof(hdrs[i]))
                    winmm.waveOutWrite(hwo, ctypes.byref(hdrs[i]), ctypes.sizeof(hdrs[i]))
                    in_flight[i] = True
                    queued_any = True
                if not queued_any:
                    time.sleep(0.02)
                else:
                    time.sleep(0.01)
        finally:
            if any(in_flight) or self._abort_evt.is_set():
                winmm.waveOutReset(hwo)
            for i in range(num_bufs):
                if in_flight[i]:
                    winmm.waveOutUnprepareHeader(hwo, ctypes.byref(hdrs[i]), ctypes.sizeof(hdrs[i]))
            winmm.waveOutClose(hwo)


class WavFileStreamer:
    """Streams a local audio file as 16 kHz float32 chunks (realtime 1x or fast batch)."""

    def __init__(self, path: str, callback: Callable[[np.ndarray], None],
                 on_done: Optional[Callable[[], None]] = None,
                 step_ms: int = 160, realtime: bool = True,
                 bg_callback: Optional[Callable[[int, bytes, int, int], None]] = None):
        self.path = path
        self.callback = callback
        self.bg_callback = bg_callback
        self.on_done = on_done
        self.step_samples = max(160, int(16000 * step_ms / 1000))
        self.step_48k = self.step_samples * 3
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
        st48 = load_audio_stereo_48k(self.path) if self.bg_callback is not None else None
        t0 = time.perf_counter()
        idx = 0
        idx48 = 0
        while idx < wav.size and not self._stop.is_set():
            end = min(wav.size, idx + self.step_samples)
            if self.realtime:
                target = t0 + end / 16000.0
                rem = target - time.perf_counter()
                if rem > 0 and self._stop.wait(rem):
                    break
            if st48 is not None and idx48 < st48.shape[0]:
                end48 = min(st48.shape[0], idx48 + self.step_48k)
                pcm = (np.clip(st48[idx48:end48], -1.0, 1.0) * 32767.0).astype('<i2').tobytes()
                try:
                    self.bg_callback(idx48, pcm, 48000, 2)
                except Exception:                           # noqa: BLE001
                    pass
                idx48 = end48
            self.callback(wav[idx:end])
            idx = end
        if self.on_done and not self._stop.is_set():
            self.on_done()
