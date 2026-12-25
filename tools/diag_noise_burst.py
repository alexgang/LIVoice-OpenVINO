"""Real-engine diagnostic tool for opening broadband static noise bursts (v1.1.8+).

Non-invasively instruments an active OVLiveEngine / OVStreamHandle session to capture,
for each WRITE (especially the first few WRITEs):
  1. Talker inputs & outputs: cond stats, ref_snap stats (spk_emb / prompt_token / prompt_feat),
     generated speech token sequence, length, unique count, max run-length, stop/guard reason.
  2. Flow calls inside SlidingSpeechDecoder: input token/prompt lengths, output mel stats
     (min/max/mean/std/p01/p50/p99/abs_max/nonfinite/near_zero_frac/const_frame_frac),
     elapsed ms, and bucket delta (to detect cold bucket compilation).
  3. HiFT inputs & pre-guard PCM outputs: mel stats entering AsyncHiFT, raw pre-guard PCM
     RMS / peak / ZCR / clip_frac / noise_frame_frac / is_noise_burst verdict.
  4. Optional tensor dumps (.npy) and raw vs guarded WAV files for offline replay.

Zero edits to runtime/patch.py or third_party/. Does NOT log any transcript text.

Usage examples (run from livoice_ov once old Start_Bridge.bat is closed):
    python tools/diag_noise_burst.py --clip librispeech --max-sec 20 --max-writes 6 --dump-tensors --save-raw-wav
    python tools/diag_noise_burst.py --clip aishell --max-sec 20 --max-writes 6 --dump-tensors --save-raw-wav
    python tools/diag_noise_burst.py --clip librispeech --flow-device CPU --max-writes 4
    python tools/diag_noise_burst.py --mock   # lightweight self-test (no real engine loaded)
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import sys
import threading
import time
import wave
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from runtime.patch import is_noise_burst


PRESET_CLIPS: Dict[str, Dict[str, Any]] = {
    'librispeech': {
        'audio': r'C:\Users\Trekker-PTL\confucius4-openvino\test_data\sets\en_60min\audio.wav',
        'direction': 'en2zh',
    },
    'aishell': {
        'audio': r'C:\Users\Trekker-PTL\confucius4-openvino\test_data\sets\zh_60min\audio.wav',
        'direction': 'zh2en',
    },
    'spe': {
        'audio': r'C:\Users\Trekker-PTL\confucius4-openvino\test_audio\clip_10min_0_600.wav',
        'direction': 'en2zh',
    },
}


# ------------------------------------------------------------------ Helpers
def sys_avail_mb() -> float:
    """Return available physical system memory in MB (Windows / fallback)."""
    try:
        class _MemStat(ctypes.Structure):
            _fields_ = [
                ('dwLength', ctypes.c_ulong),
                ('dwMemoryLoad', ctypes.c_ulong),
                ('ullTotalPhys', ctypes.c_ulonglong),
                ('ullAvailPhys', ctypes.c_ulonglong),
                ('ullTotalPageFile', ctypes.c_ulonglong),
                ('ullAvailPageFile', ctypes.c_ulonglong),
                ('ullTotalVirtual', ctypes.c_ulonglong),
                ('ullAvailVirtual', ctypes.c_ulonglong),
                ('sullAvailExtendedVirtual', ctypes.c_ulonglong),
            ]
        st = _MemStat()
        st.dwLength = ctypes.sizeof(_MemStat)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            return round(st.ullAvailPhys / (1024.0 * 1024.0), 1)
    except Exception:
        pass
    try:
        import psutil
        return round(psutil.virtual_memory().available / (1024.0 * 1024.0), 1)
    except Exception:
        return -1.0


def _to_np(x: Any) -> Optional[np.ndarray]:
    if x is None:
        return None
    if hasattr(x, 'detach'):
        return x.detach().float().cpu().numpy()
    return np.asarray(x, dtype=np.float32)


def tensor_stats(x: Any, *, include_mel_checks: bool = False) -> Dict[str, Any]:
    """Compute compact numerical statistics for a tensor/array."""
    arr = _to_np(x)
    if arr is None:
        return {'is_none': True}
    shape = list(arr.shape)
    flat = arr.reshape(-1)
    if flat.size == 0:
        return {'shape': shape, 'size': 0}
    finite_mask = np.isfinite(flat)
    nonfinite = int(flat.size - int(finite_mask.sum()))
    vals = flat[finite_mask]
    if vals.size == 0:
        return {'shape': shape, 'size': int(flat.size), 'nonfinite': nonfinite, 'all_nonfinite': True}
    out: Dict[str, Any] = {
        'shape': shape,
        'size': int(flat.size),
        'nonfinite': nonfinite,
        'min': round(float(vals.min()), 5),
        'max': round(float(vals.max()), 5),
        'mean': round(float(vals.mean()), 5),
        'std': round(float(vals.std()), 5),
        'abs_max': round(float(np.abs(vals).max()), 5),
        'p01': round(float(np.percentile(vals, 1)), 5),
        'p50': round(float(np.percentile(vals, 50)), 5),
        'p99': round(float(np.percentile(vals, 99)), 5),
    }
    if include_mel_checks:
        out['near_zero_frac'] = round(float(np.mean(np.abs(vals) < 1e-3)), 4)
        # Expected mel shape: (1, 80, T) or (80, T)
        mel2d = arr[0] if arr.ndim == 3 else arr
        if mel2d.ndim == 2 and mel2d.shape[-1] > 0:
            frame_std = np.std(mel2d, axis=0)
            frame_abs_mean = np.mean(np.abs(mel2d), axis=0)
            out['const_frame_frac'] = round(float(np.mean(frame_std < 1e-3)), 4)
            out['zero_frame_frac'] = round(float(np.mean(frame_abs_mean < 1e-3)), 4)
            out['frame_std_min'] = round(float(np.nanmin(frame_std)), 5)
            out['frame_std_max'] = round(float(np.nanmax(frame_std)), 5)
    return out


def token_stats(tokens: Any) -> Dict[str, Any]:
    """Summarize a Talker speech token sequence."""
    if tokens is None:
        return {'len': 0, 'tokens': []}
    if hasattr(tokens, 'detach'):
        seq = [int(v) for v in tokens.detach().cpu().reshape(-1).tolist()]
    else:
        seq = [int(v) for v in list(tokens)]
    n = len(seq)
    if n == 0:
        return {'len': 0, 'tokens': []}
    cnt = Counter(seq)
    top_tok, top_cnt = cnt.most_common(1)[0]
    max_run = 1
    cur_run = 1
    for i in range(1, n):
        if seq[i] == seq[i - 1]:
            cur_run += 1
            if cur_run > max_run:
                max_run = cur_run
        else:
            cur_run = 1
    return {
        'len': n,
        'min': min(seq),
        'max': max(seq),
        'unique': len(cnt),
        'unique_frac': round(len(cnt) / float(n), 4),
        'top_token': top_tok,
        'top_token_frac': round(top_cnt / float(n), 4),
        'max_run_len': max_run,
        'head_24': seq[:24],
        'tail_16': seq[-16:],
        'tokens': seq,
    }


def pcm_chunk_stats(arr: np.ndarray, sr: int = 24000) -> Dict[str, Any]:
    """Compute broadband noise metrics on raw pre-guard PCM."""
    x = np.asarray(arr, dtype=np.float32).reshape(-1)
    n = int(x.size)
    if n == 0:
        return {'n_samples': 0, 'dur_s': 0.0, 'is_noise_burst': False}
    rms = float(np.sqrt(np.mean(x * x)))
    peak = float(np.max(np.abs(x)))
    zcr = float(np.mean((x[1:] * x[:-1]) < 0.0)) if n > 1 else 0.0
    clip_frac = float(np.mean(np.abs(x) > 0.98))
    frame = max(1, int(sr * 0.02))
    n_frames = n // frame
    noise_frac = 0.0
    if n_frames > 0:
        f = x[:n_frames * frame].reshape(n_frames, frame)
        f_rms = np.sqrt(np.mean(f * f, axis=1))
        f_zcr = np.mean((f[:, 1:] * f[:, :-1]) < 0.0, axis=1)
        noise_frac = float(np.mean((f_rms > 0.22) & (f_zcr > 0.30)))
    hit = bool(n >= 2400 and is_noise_burst(x, sr=sr))
    return {
        'n_samples': n,
        'dur_s': round(n / float(sr), 4),
        'rms': round(rms, 5),
        'peak': round(peak, 5),
        'zcr': round(zcr, 5),
        'clip_frac': round(clip_frac, 4),
        'noise_frame_frac': round(noise_frac, 4),
        'is_noise_burst': hit,
    }


def ref_snapshot_stats(ref_snap: Any) -> Dict[str, Any]:
    """Inspect a speaker reference snapshot (dict or tuple or object)."""
    if ref_snap is None:
        return {'is_none': True}
    if isinstance(ref_snap, dict):
        return {
            'is_none': False,
            'keys': sorted(str(k) for k in ref_snap.keys()),
            'spk_emb': tensor_stats(ref_snap.get('spk_emb') or ref_snap.get('embedding')),
            'prompt_speech_tokens': tensor_stats(ref_snap.get('prompt_speech_tokens') or ref_snap.get('prompt_token')),
            'prompt_feat': tensor_stats(ref_snap.get('prompt_feat'), include_mel_checks=True),
        }
    if isinstance(ref_snap, (tuple, list)):
        out: Dict[str, Any] = {'is_none': False, 'tuple_len': len(ref_snap)}
        names = ['spk_emb', 'prompt_speech_tokens', 'prompt_feat']
        for i, item in enumerate(ref_snap):
            key = names[i] if i < len(names) else f'item_{i}'
            out[key] = tensor_stats(item, include_mel_checks=(key == 'prompt_feat'))
        return out
    out = {'is_none': False, 'type': type(ref_snap).__name__}
    for attr in ('spk_emb', 'embedding', 'prompt_speech_tokens', 'prompt_token', 'prompt_feat'):
        if hasattr(ref_snap, attr):
            out[attr] = tensor_stats(getattr(ref_snap, attr), include_mel_checks=(attr == 'prompt_feat'))
    return out


def read_wav_16k_mono(path: str, max_sec: float = 20.0) -> np.ndarray:
    """Load WAV as float32 mono 16 kHz (linear resample if needed)."""
    with wave.open(path, 'rb') as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        n_frames = wf.getnframes()
        take = min(n_frames, int(sr * max_sec)) if max_sec > 0 else n_frames
        raw = wf.readframes(take)
    if sw == 2:
        pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 4:
        pcm = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f'Unsupported WAV sample width: {sw}')
    if ch > 1:
        pcm = pcm.reshape(-1, ch).mean(axis=1)
    if sr != 16000 and pcm.size > 1:
        n_out = int(round(pcm.size * 16000.0 / sr))
        x_old = np.linspace(0.0, 1.0, pcm.size, endpoint=False)
        x_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
        pcm = np.interp(x_new, x_old, pcm).astype(np.float32)
    return pcm.astype(np.float32, copy=False)


def write_wav_24k(path: Path, chunks: List[np.ndarray], sr: int = 24000) -> int:
    if not chunks:
        return 0
    arr = np.concatenate([np.asarray(c, dtype=np.float32).reshape(-1) for c in chunks])
    pcm16 = np.clip(np.round(arr * 32767.0), -32768, 32767).astype(np.int16)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())
    return int(pcm16.size)


# ------------------------------------------------------------------ Collector & Hooks
@dataclass
class NoiseDiagCollector:
    dump_dir: Optional[Path] = None
    dump_first_writes: int = 2
    save_raw_wav: bool = False
    _lock: threading.Lock = field(default_factory=threading.Lock)
    current_write_id: int = 0
    writes: List[Dict[str, Any]] = field(default_factory=list)
    flow_calls: List[Dict[str, Any]] = field(default_factory=list)
    hift_feeds: List[Dict[str, Any]] = field(default_factory=list)
    pcm_chunks: List[Dict[str, Any]] = field(default_factory=list)
    raw_pcm_buf: List[np.ndarray] = field(default_factory=list)
    guarded_pcm_buf: List[np.ndarray] = field(default_factory=list)
    _dumped_mels: Dict[int, List[np.ndarray]] = field(default_factory=dict)

    def _should_dump(self, wid: int, is_noise: bool = False) -> bool:
        return self.dump_dir is not None and (wid <= self.dump_first_writes or is_noise)

    def dump_array(self, name: str, arr: Any) -> Optional[str]:
        if self.dump_dir is None:
            return None
        np_arr = _to_np(arr) if not isinstance(arr, np.ndarray) else arr
        if np_arr is None:
            return None
        self.dump_dir.mkdir(parents=True, exist_ok=True)
        fp = self.dump_dir / f'{name}.npy'
        np.save(str(fp), np_arr)
        return str(fp)

    def record_write(self, entry: Dict[str, Any]):
        with self._lock:
            self.writes.append(entry)

    def record_flow(self, entry: Dict[str, Any], mel: Any = None):
        with self._lock:
            idx = len(self.flow_calls)
            entry['call_idx'] = idx
            wid = int(entry.get('write_id', self.current_write_id))
            if self._should_dump(wid) and mel is not None:
                entry['mel_npy'] = self.dump_array(f'w{wid:02d}_flow{idx:03d}_mel', mel)
            self.flow_calls.append(entry)

    def record_hift_feed(self, entry: Dict[str, Any], mel: Any = None):
        with self._lock:
            idx = len(self.hift_feeds)
            entry['hift_idx'] = idx
            wid = int(entry.get('write_id', self.current_write_id))
            if self._should_dump(wid) and mel is not None:
                entry['mel_npy'] = self.dump_array(f'w{wid:02d}_hift{idx:03d}_mel', mel)
            self.hift_feeds.append(entry)

    def record_raw_pcm(self, arr: np.ndarray, write_id: Optional[int] = None) -> Dict[str, Any]:
        st = pcm_chunk_stats(arr)
        with self._lock:
            wid = self.current_write_id if write_id is None else int(write_id)
            st['chunk_idx'] = len(self.pcm_chunks)
            st['write_id'] = wid
            self.pcm_chunks.append(st)
            if self.save_raw_wav:
                self.raw_pcm_buf.append(np.asarray(arr, dtype=np.float32).copy())
            if st['is_noise_burst'] and self.dump_dir is not None:
                st['pcm_npy'] = self.dump_array(f'w{wid:02d}_chunk{st["chunk_idx"]:03d}_noise_pcm', arr)
        return st

    def record_guarded_pcm(self, arr: np.ndarray):
        if self.save_raw_wav:
            with self._lock:
                self.guarded_pcm_buf.append(np.asarray(arr, dtype=np.float32).copy())

    def classify_root_cause(self) -> Dict[str, Any]:
        noise_chunks = [c for c in self.pcm_chunks if c.get('is_noise_burst')]
        bad_flows = []
        for fc in self.flow_calls:
            ms = fc.get('mel_stats') or {}
            if (
                ms.get('nonfinite', 0) > 0
                or ms.get('near_zero_frac', 0.0) >= 0.5
                or ms.get('const_frame_frac', 0.0) >= 0.5
                or ms.get('abs_max', 0.0) > 50.0
                or ms.get('std', 1.0) < 0.05
            ):
                bad_flows.append(fc['call_idx'])
        bad_talkers = []
        bad_refs = []
        for w in self.writes:
            ts = w.get('token_stats') or {}
            if ts.get('len', 0) >= 16 and (ts.get('max_run_len', 0) >= 16 or ts.get('unique_frac', 1.0) < 0.15):
                bad_talkers.append(w['write_id'])
            rs = w.get('ref_stats') or {}
            for k in ('spk_emb', 'prompt_feat'):
                sub = rs.get(k) or {}
                if sub.get('nonfinite', 0) > 0 or sub.get('abs_max', 0.0) > 1e3:
                    bad_refs.append((w['write_id'], k))

        if not noise_chunks:
            verdict = 'NO_NOISE_REPRODUCED'
        elif bad_refs:
            verdict = 'REF_SNAPSHOT_ABNORMAL'
        elif bad_talkers and bad_flows:
            verdict = 'TALKER_AND_FLOW_ABNORMAL'
        elif bad_flows:
            verdict = 'FLOW_ABNORMAL_MEL'
        elif bad_talkers:
            verdict = 'TALKER_DEGENERATE_TOKENS'
        else:
            verdict = 'HIFT_ONLY_ANOMALY'

        return {
            'verdict': verdict,
            'noise_chunk_count': len(noise_chunks),
            'noise_write_ids': sorted({c['write_id'] for c in noise_chunks}),
            'bad_flow_call_indices': bad_flows,
            'bad_talker_write_ids': bad_talkers,
            'bad_ref_entries': bad_refs,
            'total_writes': len(self.writes),
            'total_flow_calls': len(self.flow_calls),
            'total_hift_feeds': len(self.hift_feeds),
            'total_pcm_chunks': len(self.pcm_chunks),
        }


def _snapshot_flow_buckets(ov_flow: Any) -> Dict[str, int]:
    est = getattr(getattr(ov_flow, 'decoder', None), 'estimator', None)
    stats = getattr(est, 'stats', None)
    if isinstance(stats, dict):
        b = stats.get('buckets')
        if isinstance(b, dict):
            return {str(k): int(v) for k, v in b.items()}
    return {}


def install_stream_hooks(handle: Any, collector: NoiseDiagCollector):
    """Attach non-invasive diagnostic hooks to an open OVStreamHandle."""
    sess = getattr(handle, 'session', None)
    if sess is None:
        return

    # 1. Hook _run_speech_synth to track write_id, cond, ref_snap, and Talker tokens
    orig_synth = handle._run_speech_synth

    def _wrapped_synth(cond, piece, ref_snap, wid, src_sec, src_done, th_pos, emit, **kwargs):
        collector.current_write_id = int(wid)
        dec_hift = getattr(getattr(sess, 'decoder', None), 'hift', None)
        if dec_hift is not None and hasattr(dec_hift, 'tag'):
            dec_hift.tag = int(wid)

        # Capture tokens from talker.stream_generate for this WRITE
        captured_tokens: List[Any] = []
        talker = getattr(getattr(sess, 'model', None), 'talker', None)
        orig_gen = getattr(talker, 'stream_generate', None) if talker is not None else None

        def _wrapped_gen(*g_args, **g_kwargs):
            tok_list: List[int] = []
            captured_tokens.append(tok_list)
            for tok in orig_gen(*g_args, **g_kwargs):
                tok_list.append(int(tok))
                yield tok

        if talker is not None and orig_gen is not None:
            talker.stream_generate = _wrapped_gen
        t0 = time.perf_counter()
        try:
            return orig_synth(cond, piece, ref_snap, wid, src_sec, src_done, th_pos, emit, **kwargs)
        finally:
            if talker is not None and orig_gen is not None:
                talker.stream_generate = orig_gen
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            tok_seq = captured_tokens[0] if captured_tokens else []
            ts = token_stats(tok_seq)
            if collector._should_dump(int(wid)) and ts['len'] > 0:
                ts['tokens_npy'] = collector.dump_array(f'w{int(wid):02d}_tokens', np.asarray(ts['tokens'], dtype=np.int64))
            last_wl = handle.write_log[-1] if getattr(handle, 'write_log', None) else {}
            collector.record_write({
                'write_id': int(wid),
                'src_sec': round(float(src_sec), 3),
                'piece_len': len(piece) if piece else 0,
                'elapsed_ms': elapsed_ms,
                'cond_stats': tensor_stats(cond),
                'ref_stats': ref_snapshot_stats(ref_snap),
                'token_stats': ts,
                'stop_reason': last_wl.get('stop_reason'),
                'guard_reason': last_wl.get('guard_reason'),
                'talker_pos': last_wl.get('talker_pos'),
                'talker_reset': last_wl.get('talker_reset'),
                'thinker_pos': th_pos,
            })

    handle._run_speech_synth = _wrapped_synth

    # 2. Hook host._flow_infer to capture every Flow input/output mel & bucket delta
    model = getattr(sess, 'model', None)
    ov_flow = getattr(getattr(handle, 'engine', None), '_ov_flow', None)
    if model is not None and hasattr(model, '_flow_infer'):
        orig_flow_infer = model._flow_infer

        def _wrapped_flow_infer(flow, token, token_len, prompt_token, prompt_token_len,
                                prompt_feat, prompt_feat_len, embedding, streaming, finalize):
            b_before = _snapshot_flow_buckets(ov_flow)
            t0 = time.perf_counter()
            res = orig_flow_infer(
                flow, token, token_len, prompt_token, prompt_token_len,
                prompt_feat, prompt_feat_len, embedding, streaming, finalize,
            )
            dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            b_after = _snapshot_flow_buckets(ov_flow)
            b_delta = {
                k: b_after[k] - b_before.get(k, 0)
                for k in b_after
                if b_after[k] - b_before.get(k, 0) > 0
            }
            mel = res[0] if isinstance(res, tuple) else res
            emb_np = _to_np(embedding)
            emb_norm = round(float(np.linalg.norm(emb_np)), 4) if emb_np is not None else None
            collector.record_flow({
                'write_id': collector.current_write_id,
                'flow_ms': dt_ms,
                'token_len': int(token_len.reshape(-1)[0]) if hasattr(token_len, 'reshape') else int(token_len),
                'prompt_token_len': int(prompt_token_len.reshape(-1)[0]) if hasattr(prompt_token_len, 'reshape') else int(prompt_token_len),
                'prompt_feat_len': int(prompt_feat_len.reshape(-1)[0]) if hasattr(prompt_feat_len, 'reshape') else int(prompt_feat_len),
                'streaming': bool(streaming),
                'finalize': bool(finalize),
                'buckets_delta': b_delta,
                'embedding_norm': emb_norm,
                'prompt_feat_stats': tensor_stats(prompt_feat, include_mel_checks=True),
                'mel_stats': tensor_stats(mel, include_mel_checks=True),
            }, mel=mel)
            return res

        model._flow_infer = _wrapped_flow_infer

    # 3. Hook AsyncHiFT.feed & AsyncHiFT.emit (pre-guard PCM!)
    dec = getattr(sess, 'decoder', None)
    ah = getattr(dec, 'hift', None) if dec is not None else None
    if ah is not None and hasattr(ah, 'feed'):
        orig_hift_feed = ah.feed
        inner_hift = getattr(ah, 'inner', ah)
        ctx_frames = getattr(inner_hift, 'context_frames', None)

        def _wrapped_hift_feed(new_mel, finalize=False, *, flush_tail=False):
            collector.record_hift_feed({
                'write_id': collector.current_write_id,
                'finalize': bool(finalize),
                'flush_tail': bool(flush_tail),
                'context_frames': ctx_frames,
                'mel_stats': tensor_stats(new_mel, include_mel_checks=True),
            }, mel=new_mel)
            return orig_hift_feed(new_mel, finalize=finalize, flush_tail=flush_tail)

        ah.feed = _wrapped_hift_feed

        if hasattr(ah, 'emit') and callable(ah.emit):
            orig_emit = ah.emit

            def _wrapped_emit(chunk):
                if chunk is not None:
                    arr = _to_np(chunk)
                    if arr is not None and arr.size:
                        collector.record_raw_pcm(arr.reshape(-1), write_id=getattr(ah, 'tag', None))
                return orig_emit(chunk)

            ah.emit = _wrapped_emit


# ------------------------------------------------------------------ Runners
def run_mock_self_test(out_json: Path, dump_dir: Optional[Path], save_raw_wav: bool) -> Dict[str, Any]:
    """Exercise all collector / hook / verdict code paths without loading OVLiveEngine."""
    import torch

    collector = NoiseDiagCollector(dump_dir=dump_dir, dump_first_writes=2, save_raw_wav=save_raw_wav)

    class _FakeTalker:
        def stream_generate(self, state, cond_chunk, max_speech_tokens=300, top_k=25, top_p=0.8):
            return [42] * 32 if state.call_idx == 1 else list(range(100, 148))

    class _FakeHostModel:
        def __init__(self):
            self.talker = _FakeTalker()

        def _flow_infer(self, flow, token, token_len, prompt_token, prompt_token_len,
                        prompt_feat, prompt_feat_len, embedding, streaming, finalize):
            # Simulate WRITE #1 producing near-zero mel -> noise burst; WRITE #2 producing normal mel
            if collector.current_write_id == 1:
                return torch.zeros((1, 80, 64), dtype=torch.float32), None
            rng = np.random.default_rng(7)
            mel = torch.from_numpy(rng.normal(-4.0, 2.0, size=(1, 80, 96)).astype(np.float32))
            return mel, None

    class _FakeAsyncHiFT:
        def __init__(self, emit):
            self.emit = emit
            self.tag = None
            self.context_frames = 100
            self.inner = self

        def feed(self, new_mel, finalize=False, *, flush_tail=False):
            arr = _to_np(new_mel)
            rng = np.random.default_rng(123)
            if float(np.std(arr)) < 0.05:
                pcm = rng.uniform(-0.7, 0.7, size=12000).astype(np.float32)  # broadband static noise
            else:
                t = np.arange(12000, dtype=np.float32) / 24000.0
                pcm = (0.25 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
            self.emit(torch.from_numpy(pcm))
            return torch.zeros((1, 0))

    class _FakeDecoder:
        def __init__(self, model, emit):
            self.model = model
            self.hift = _FakeAsyncHiFT(emit)

        def feed(self, tokens, ref_snap, emit):
            tok_t = torch.tensor([tokens], dtype=torch.long)
            tlen = torch.tensor([len(tokens)], dtype=torch.long)
            ptok = torch.zeros((1, 0), dtype=torch.long)
            plen = torch.tensor([0], dtype=torch.long)
            pfeat = torch.zeros((1, 0, 80), dtype=torch.float32)
            pflen = torch.tensor([0], dtype=torch.long)
            emb = torch.ones((1, 192), dtype=torch.float32)
            mel, _ = self.model._flow_infer(None, tok_t, tlen, ptok, plen, pfeat, pflen, emb, True, False)
            self.hift.feed(mel, finalize=False)

    class _FakeState:
        call_idx = 0

    class _FakeSession:
        def __init__(self, emit):
            self.model = _FakeHostModel()
            self.decoder = _FakeDecoder(self.model, emit)
            self.talker = _FakeState()

    class _FakeHandle:
        def __init__(self):
            self.engine = None
            self.write_log: List[Dict[str, Any]] = []
            self.session = _FakeSession(self._handle_pcm)

        def _handle_pcm(self, chunk):
            arr = _to_np(chunk).reshape(-1)
            if arr.size >= 2400 and is_noise_burst(arr):
                arr = np.zeros_like(arr)
            collector.record_guarded_pcm(arr)

        def _run_speech_synth(self, cond, piece, ref_snap, wid, src_sec, src_done, th_pos, emit, **kwargs):
            self.session.talker.call_idx = wid
            toks = self.session.model.talker.stream_generate(self.session.talker, cond)
            self.session.decoder.feed(toks, ref_snap, emit)
            self.write_log.append({
                'write_id': wid, 'stop_reason': 'fill', 'guard_reason': None,
                'talker_pos': wid * 40, 'talker_reset': None,
            })

    h = _FakeHandle()
    install_stream_hooks(h, collector)
    for wid in (1, 2):
        cond = torch.randn((1, 12, 896), dtype=torch.float32)
        h._run_speech_synth(cond, 'x' * 8, None, wid, wid * 2.56, False, wid * 30, lambda _x: None)

    summary = collector.classify_root_cause()
    report = {
        'mode': 'mock',
        'summary': summary,
        'writes': collector.writes,
        'flow_calls': collector.flow_calls,
        'hift_feeds': collector.hift_feeds,
        'pcm_chunks': collector.pcm_chunks,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    if save_raw_wav and dump_dir is not None:
        write_wav_24k(dump_dir / 'raw_pre_guard.wav', collector.raw_pcm_buf)
        write_wav_24k(dump_dir / 'guarded_post_guard.wav', collector.guarded_pcm_buf)
    return report


def run_real_diag(args: argparse.Namespace, out_json: Path, dump_dir: Optional[Path]) -> Dict[str, Any]:
    avail = sys_avail_mb()
    if avail >= 0 and avail < args.min_avail_mb and not args.force:
        raise RuntimeError(
            f'当前系统可用内存仅 {avail:.1f} MB（低于安全阈值 {args.min_avail_mb} MB）。'
            f'请先关闭旧的 Start_Bridge.bat 进程后再运行，或加 --force 强制执行。'
        )

    from runtime.device_config import load_config
    from runtime.patch import OVLiveEngine

    cfg = load_config()
    if args.flow_device:
        cfg.setdefault('devices', {})['flow'] = args.flow_device
    if args.no_prewarm:
        cfg['prewarm_buckets'] = False
    if args.no_npu_cache:
        cfg['npu_cache_enabled'] = False

    pcm16k = read_wav_16k_mono(args.audio, max_sec=args.max_sec)
    print(f'[diag] audio={args.audio} ({pcm16k.size / 16000.0:.2f}s @ 16kHz), direction={args.direction}, avail_mb={avail}')
    print(f'[diag] devices={cfg.get("devices")} prewarm={cfg.get("prewarm_buckets", True)} npu_cache={cfg.get("npu_cache_enabled", True)}')

    t_load0 = time.perf_counter()
    engine = OVLiveEngine(cfg, on_log=lambda m: print(m, flush=True))
    engine.load()
    load_s = round(time.perf_counter() - t_load0, 2)
    print(f'[diag] OVLiveEngine loaded in {load_s}s, avail_mb={sys_avail_mb()}')

    collector = NoiseDiagCollector(
        dump_dir=dump_dir,
        dump_first_writes=args.dump_first_writes,
        save_raw_wav=args.save_raw_wav,
    )

    handle = engine.create_session(
        direction=args.direction,
        on_text=lambda _s: None,
        on_pcm=lambda arr: collector.record_guarded_pcm(arr),
    )
    install_stream_hooks(handle, collector)

    chunk_samples = int(16000 * 0.64)  # 640 ms pushes
    pos = 0
    try:
        while pos < pcm16k.size:
            if args.max_writes > 0 and len(collector.writes) >= args.max_writes:
                print(f'[diag] reached max_writes={args.max_writes}, stopping feed early')
                break
            end = min(pcm16k.size, pos + chunk_samples)
            chunk_n = end - pos
            handle.push_pcm(pcm16k[pos:end])
            pos = end
            if args.pace > 0:
                time.sleep(chunk_n / 16000.0 / args.pace)
        handle.finish()
    finally:
        handle.close()

    summary = collector.classify_root_cause()
    report = {
        'mode': 'real',
        'audio': args.audio,
        'direction': args.direction,
        'fed_sec': round(pos / 16000.0, 2),
        'load_s': load_s,
        'avail_mb_start': avail,
        'avail_mb_end': sys_avail_mb(),
        'devices': cfg.get('devices'),
        'prewarm_buckets': cfg.get('prewarm_buckets', True),
        'npu_cache_enabled': cfg.get('npu_cache_enabled', True),
        'noise_blocks_guard': getattr(handle, 'noise_blocks', 0),
        'dup_pieces_dropped': getattr(handle, 'dup_pieces_dropped', 0),
        'summary': summary,
        'writes': collector.writes,
        'flow_calls': collector.flow_calls,
        'hift_feeds': collector.hift_feeds,
        'pcm_chunks': collector.pcm_chunks,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    if args.save_raw_wav and dump_dir is not None:
        n_raw = write_wav_24k(dump_dir / 'raw_pre_guard.wav', collector.raw_pcm_buf)
        n_grd = write_wav_24k(dump_dir / 'guarded_post_guard.wav', collector.guarded_pcm_buf)
        print(f'[diag] saved WAVs in {dump_dir} (raw={n_raw} samples, guarded={n_grd} samples)')
    return report


def print_summary_table(report: Dict[str, Any]):
    s = report['summary']
    print('\n=== NOISE BURST DIAGNOSTIC SUMMARY ===')
    print(f"verdict={s['verdict']}  noise_chunks={s['noise_chunk_count']}  "
          f"noise_writes={s['noise_write_ids']}  bad_flows={s['bad_flow_call_indices']}  "
          f"bad_talkers={s['bad_talker_write_ids']}")
    print('-' * 108)
    print(f"{'wid':>3} {'src_s':>6} {'codes':>5} {'uniq':>5} {'run':>4} {'stop/guard':<14} "
          f"{'flows':>5} {'mel_range (std, zero%)':<32} {'pcm_rms/zcr':<16} {'noise':>5}")
    print('-' * 108)
    for w in report['writes']:
        wid = w['write_id']
        ts = w.get('token_stats') or {}
        fcs = [f for f in report['flow_calls'] if f.get('write_id') == wid]
        pcs = [p for p in report['pcm_chunks'] if p.get('write_id') == wid]
        if fcs:
            ms0 = fcs[0].get('mel_stats') or {}
            mel_str = f"[{ms0.get('min', 0):.2f},{ms0.get('max', 0):.2f}] s={ms0.get('std', 0):.2f} z={ms0.get('near_zero_frac', 0)*100:.0f}%"
        else:
            mel_str = '-'
        if pcs:
            max_rms = max(p.get('rms', 0.0) for p in pcs)
            max_zcr = max(p.get('zcr', 0.0) for p in pcs)
            pcm_str = f"{max_rms:.3f}/{max_zcr:.3f}"
            hit = 'YES' if any(p.get('is_noise_burst') for p in pcs) else 'no'
        else:
            pcm_str = '-'
            hit = '-'
        sg = f"{w.get('stop_reason') or '-'}/{w.get('guard_reason') or '-'}"
        print(f"{wid:>3} {w.get('src_sec', 0):>6.2f} {ts.get('len', 0):>5} {ts.get('unique', 0):>5} "
              f"{ts.get('max_run_len', 0):>4} {sg:<14} {len(fcs):>5} {mel_str:<32} {pcm_str:<16} {hit:>5}")
    print('-' * 108)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description='Diagnose opening static noise bursts in real OVLiveEngine.')
    ap.add_argument('--clip', choices=sorted(PRESET_CLIPS.keys()), default='librispeech',
                    help='Preset audio clip (default: librispeech)')
    ap.add_argument('--audio', default='', help='Custom WAV path (overrides --clip)')
    ap.add_argument('--direction', default='', help='Translation direction (overrides --clip default)')
    ap.add_argument('--max-sec', type=float, default=20.0, help='Max input audio seconds to feed (default: 20)')
    ap.add_argument('--max-writes', type=int, default=6, help='Stop feeding after N WRITEs (0 = no limit, default: 6)')
    ap.add_argument('--pace', type=float, default=0.0, help='Real-time pacing multiplier (0 = unpaced)')
    ap.add_argument('--flow-device', default='', help='Override Flow device (e.g. CPU or GPU.0)')
    ap.add_argument('--no-prewarm', action='store_true', help='Disable Flow/HiFT bucket prewarming')
    ap.add_argument('--no-npu-cache', action='store_true', help='Disable NPU/GPU/CPU compile cache')
    ap.add_argument('--dump-tensors', action='store_true', help='Dump .npy tokens & mel tensors for first N WRITEs')
    ap.add_argument('--dump-first-writes', type=int, default=2, help='Number of initial WRITEs to dump tensors for')
    ap.add_argument('--save-raw-wav', action='store_true', help='Save raw pre-guard & guarded 24kHz WAVs')
    ap.add_argument('--min-avail-mb', type=float, default=8192.0, help='Minimum free RAM (MB) before loading real engine')
    ap.add_argument('--force', action='store_true', help='Bypass low-memory safety check')
    ap.add_argument('--out', default='', help='Output JSON path (default: results/diag_noise_<clip>_<ts>.json)')
    ap.add_argument('--mock', action='store_true', help='Run fast offline mock self-test without loading OVLiveEngine')
    args = ap.parse_args(argv)

    preset = PRESET_CLIPS[args.clip]
    if not args.audio:
        args.audio = preset['audio']
    if not args.direction:
        args.direction = preset['direction']

    ts_str = time.strftime('%Y%m%d_%H%M%S')
    tag = 'mock' if args.mock else args.clip
    out_json = Path(args.out) if args.out else (ROOT / 'results' / f'diag_noise_{tag}_{ts_str}.json')
    dump_dir = (out_json.parent / (out_json.stem + '_dumps')) if (args.dump_tensors or args.save_raw_wav) else None

    if args.mock:
        report = run_mock_self_test(out_json, dump_dir, args.save_raw_wav)
    else:
        report = run_real_diag(args, out_json, dump_dir)

    print_summary_table(report)
    print(f'[diag] report written to: {out_json}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
