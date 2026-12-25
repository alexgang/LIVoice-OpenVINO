"""LIV-021: E2E MVP benchmark on LiveCaption's exact test sets.

Measures:
  1. Performance: wall RTF, x_realtime, per-stage p50/p95/max (encoder, thinker,
     stage1, Talker+Flow write, HiFT, queue waits), misses over chunk_ms,
     DualThinker handoffs, guard/reset counts, GPUKeepAlive stats.
  2. Latency: first-text and first-audio latency (from t=0 and from detected speech
     onset), chunk-to-text lag, chunk-to-audio lag, tail drain.
  3. Accuracy & stability: pure-Python corpus chrF / BLEU vs LiveCaption MT output
     (numeric scores ONLY, never raw transcripts in summary JSON), target script
     ratio, max consecutive char repeat, 4/8-gram repeat ratio, 60 s stability
     buckets, and 24 kHz output WAV health.
  4. Memory footprint: per-stage load snapshot (RSS, private bytes, peak_wset,
     sys_avail_mb, GPU_MEMORY_STATISTICS), per-clip time-series sampler with
     rss_drift_mb_per_min, and MemWatch automatic timing_valid judgment.

Outputs:
  --out       Summary JSON (strictly numeric; zero raw transcripts or SHA hashes).
  --out_dir   Full timestamped text outputs (<clip>.txt) and 24 kHz WAVs (<clip>.wav)
              for offline/cloud quality audit (e.g. mmx-cli).

Usage:
  python -m bench.eval_e2e_mvp --suite livecaption_mvp \
      --out results/liv021_e2e_mvp.json --out_dir results/liv021_out --timing_valid true
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import re
import sys
import threading
import time
import wave
from typing import Dict, List, Optional, Tuple

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from bench.memwatch import MemWatch, judge, parse_flag  # noqa: E402

SR_IN = 16000
SR_OUT = 24000

_PUNCT_RE = re.compile(r'[^\w\u4e00-\u9fff]+', re.UNICODE)
_TIME_TAG_RE = re.compile(r'^\[[^\]]*\]\s*')
_CJK_RE = re.compile(r'[\u4e00-\u9fff]')
_ASCII_ALPHA_RE = re.compile(r'[A-Za-z]')

LIVECAPTION_MVP_SUITE: List[dict] = [
    {
        'id': 'spe_60s_unpaced',
        'audio': r'C:\Users\Trekker-PTL\confucius4-openvino\test_audio\app119_clip_0_60.wav',
        'direction': 'en2zh',
        'pace': 0.0,
        'max_sec': 60.0,
        'src_ref': r'C:\Users\Trekker-PTL\confucius4-openvino\reports\spe_61min_transcript.txt',
        'src_ref_window': (0.0, 60.0),
        'mt_ref': None,
    },
    {
        'id': 'spe_600s_en2zh',
        'audio': r'C:\Users\Trekker-PTL\confucius4-openvino\test_audio\clip_10min_0_600.wav',
        'direction': 'en2zh',
        'pace': 1.0,
        'max_sec': 600.0,
        'src_ref': r'C:\Users\Trekker-PTL\confucius4-openvino\reports\spe_61min_transcript.txt',
        'src_ref_window': (0.0, 600.0),
        'mt_ref': r'C:\Users\Trekker-PTL\confucius4-openvino\results\app\app191_run600\run600\cli.mt.txt',
    },
    {
        'id': 'librispeech_180s_en2zh',
        'audio': r'C:\Users\Trekker-PTL\confucius4-openvino\test_data\sets\en_60min\audio.wav',
        'direction': 'en2zh',
        'pace': 1.0,
        'max_sec': 180.0,
        'src_ref': r'C:\Users\Trekker-PTL\confucius4-openvino\test_data\sets\en_60min\ref_official.txt',
        'src_ref_window': (0.0, 180.0),
        'mt_ref': None,
    },
    {
        'id': 'aishell_180s_zh2en',
        'audio': r'C:\Users\Trekker-PTL\confucius4-openvino\test_data\sets\zh_60min\audio.wav',
        'direction': 'zh2en',
        'pace': 1.0,
        'max_sec': 180.0,
        'src_ref': r'C:\Users\Trekker-PTL\confucius4-openvino\test_data\sets\zh_60min\ref_official.txt',
        'src_ref_window': (0.0, 180.0),
        'mt_ref': None,
    },
]


# ------------------------------------------------------------------ Pure-Python metrics
def strip_timestamp_prefix(line: str) -> str:
    return _TIME_TAG_RE.sub('', line.strip()).strip()


def load_ref_text(path: str, window: Optional[Tuple[float, float]] = None) -> str:
    if not path or not os.path.isfile(path):
        return ''
    parts: List[str] = []
    span_re = re.compile(r'^\[\s*([0-9.]+)\s*-\s*([0-9.]+)\s*\]\s*(.*)$')
    with open(path, encoding='utf-8', errors='replace') as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            m = span_re.match(line)
            if m:
                s, e, txt = float(m.group(1)), float(m.group(2)), m.group(3).strip()
                if window is not None and (e <= window[0] or s >= window[1]):
                    continue
                if txt:
                    parts.append(txt)
            else:
                parts.append(strip_timestamp_prefix(line))
    return ' '.join(parts)


def tokenize_zh_char(text: str) -> List[str]:
    """CJK character-level + ASCII word tokenizer (punctuation stripped)."""
    cleaned = _PUNCT_RE.sub(' ', (text or '').lower())
    out: List[str] = []
    for tok in cleaned.split():
        if _CJK_RE.search(tok):
            for m in re.finditer(r'[\u4e00-\u9fff]+|[a-z0-9_]+', tok):
                seg = m.group(0)
                if _CJK_RE.match(seg):
                    out.extend(list(seg))
                else:
                    out.append(seg)
        else:
            out.append(tok)
    return out


def tokenize_en_word(text: str) -> List[str]:
    cleaned = _PUNCT_RE.sub(' ', (text or '').lower())
    return [t for t in cleaned.split() if t]


def corpus_bleu(hyp_tokens: List[str], ref_tokens: List[str], max_n: int = 4) -> float:
    """Smoothed corpus BLEU (0-100 scale, Chen & Cherry add-1 smoothing for higher orders)."""
    if not hyp_tokens or not ref_tokens:
        return 0.0
    h_len = len(hyp_tokens)
    r_len = len(ref_tokens)
    if h_len == 0:
        return 0.0
    bp = 1.0 if h_len > r_len else math.exp(1.0 - (r_len / float(h_len)))
    log_p_sum = 0.0
    effective_n = min(max_n, h_len, r_len)
    if effective_n <= 0:
        return 0.0
    for n in range(1, effective_n + 1):
        h_ng = collections.Counter(tuple(hyp_tokens[i:i + n]) for i in range(h_len - n + 1))
        r_ng = collections.Counter(tuple(ref_tokens[i:i + n]) for i in range(r_len - n + 1))
        total = sum(h_ng.values())
        overlap = sum(min(c, r_ng.get(g, 0)) for g, c in h_ng.items())
        if n == 1:
            p = overlap / float(total) if total > 0 else 0.0
            if p <= 0.0:
                return 0.0
        else:
            p = (overlap + 1.0) / float(total + 1.0)
        log_p_sum += math.log(p)
    return round(100.0 * bp * math.exp(log_p_sum / float(effective_n)), 2)


def corpus_chrf(hyp_text: str, ref_text: str, char_order: int = 6, beta: float = 2.0,
                strip_whitespace: bool = True) -> float:
    """Standard chrF (0-100 scale) computed purely in Python."""
    h = re.sub(r'\s+', '', hyp_text or '') if strip_whitespace else re.sub(r'\s+', ' ', (hyp_text or '').strip())
    r = re.sub(r'\s+', '', ref_text or '') if strip_whitespace else re.sub(r'\s+', ' ', (ref_text or '').strip())
    if not h or not r:
        return 0.0
    beta_sq = beta * beta
    f_scores: List[float] = []
    for n in range(1, char_order + 1):
        if len(h) < n or len(r) < n:
            continue
        h_ng = collections.Counter(h[i:i + n] for i in range(len(h) - n + 1))
        r_ng = collections.Counter(r[i:i + n] for i in range(len(r) - n + 1))
        overlap = sum(min(c, r_ng.get(g, 0)) for g, c in h_ng.items())
        h_tot = sum(h_ng.values())
        r_tot = sum(r_ng.values())
        prec = overlap / float(h_tot) if h_tot else 0.0
        rec = overlap / float(r_tot) if r_tot else 0.0
        if prec + rec == 0.0:
            f_scores.append(0.0)
        else:
            f_scores.append((1.0 + beta_sq) * prec * rec / (beta_sq * prec + rec))
    if not f_scores:
        return 0.0
    return round(100.0 * (sum(f_scores) / float(len(f_scores))), 2)


def max_consecutive_char_repeat(text: str) -> int:
    if not text:
        return 0
    best = 1
    cur = 1
    prev = text[0]
    for ch in text[1:]:
        if ch == prev:
            cur += 1
            if cur > best:
                best = cur
        else:
            prev = ch
            cur = 1
    return best


def repeat_ngram_ratio(tokens: List[str], n: int) -> float:
    if len(tokens) < n:
        return 0.0
    grams = [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]
    if not grams:
        return 0.0
    return round(1.0 - (len(set(grams)) / float(len(grams))), 4)


def target_script_ratio(text: str, tgt_lang: str) -> float:
    non_ws = re.sub(r'\s+', '', text or '')
    if not non_ws:
        return 0.0
    if tgt_lang == 'zh':
        hits = len(_CJK_RE.findall(non_ws))
    elif tgt_lang == 'en':
        hits = len(_ASCII_ALPHA_RE.findall(non_ws))
    else:
        return 0.0
    return round(hits / float(len(non_ws)), 4)


def detect_speech_onset_s(wav: np.ndarray, sr: int = SR_IN, rms_thresh: float = 0.01,
                          frame_ms: int = 100) -> float:
    if wav.size == 0:
        return 0.0
    flen = max(1, int(sr * frame_ms / 1000))
    for i in range(0, wav.size, flen):
        seg = wav[i:i + flen]
        rms = float(np.sqrt(np.mean(seg * seg)))
        if rms > rms_thresh:
            return round(i / float(sr), 3)
    return 0.0


def _pct(vals: List[float]) -> dict:
    if not vals:
        return {'n': 0}
    a = np.asarray(vals, dtype=np.float64)
    return {
        'n': int(a.size),
        'p50': round(float(np.percentile(a, 50)), 2),
        'p95': round(float(np.percentile(a, 95)), 2),
        'max': round(float(a.max()), 2),
    }


def compute_audio_health(pcm: np.ndarray, sr: int = SR_OUT) -> dict:
    if pcm.size == 0:
        return {
            'out_samples': 0,
            'out_s': 0.0,
            'rms_db': None,
            'peak': 0.0,
            'nonfinite_count': 0,
            'silence_frame_ratio': 1.0,
        }
    nonfinite = int(np.sum(~np.isfinite(pcm)))
    clean = np.nan_to_num(pcm, nan=0.0, posinf=0.0, neginf=0.0)
    peak = float(np.max(np.abs(clean)))
    rms = float(np.sqrt(np.mean(clean * clean)))
    rms_db = round(20.0 * math.log10(max(rms, 1e-8)), 2)
    flen = max(1, int(sr * 0.1))
    n_frames = max(1, clean.size // flen)
    silent = 0
    for i in range(n_frames):
        seg = clean[i * flen:(i + 1) * flen]
        if float(np.sqrt(np.mean(seg * seg))) < 0.005:
            silent += 1
    return {
        'out_samples': int(pcm.size),
        'out_s': round(pcm.size / float(sr), 2),
        'rms_db': rms_db,
        'peak': round(peak, 4),
        'nonfinite_count': nonfinite,
        'silence_frame_ratio': round(silent / float(n_frames), 4),
    }


def _write_wav_i16(path: str, pcm: np.ndarray, sr: int = SR_OUT):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    clean = np.clip(np.nan_to_num(pcm, nan=0.0), -1.0, 1.0)
    i16 = (clean * 32767.0).astype('<i2')
    with wave.open(path, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(i16.tobytes())


def _load_audio_slice(path: str, max_sec: Optional[float] = None) -> np.ndarray:
    from app.audio_io import load_audio_16k
    wav = load_audio_16k(path)
    if max_sec is not None and max_sec > 0:
        cap = int(round(max_sec * SR_IN))
        if wav.size > cap:
            wav = wav[:cap]
    return np.ascontiguousarray(wav, dtype=np.float32)


def _gpu_total_mem_mb(core, device: str = 'GPU.0') -> Optional[float]:
    if core is None:
        return None
    try:
        st = core.get_property(device, 'GPU_MEMORY_STATISTICS')
        return round(sum(int(v) for v in dict(st).values()) / (1024.0 * 1024.0), 1)
    except Exception:                                       # noqa: BLE001
        return None


class _ProcMemSampler:
    """Background 0.5 s process memory + GPU memory sampler with linear drift slope."""

    def __init__(self, core=None, gpu_dev: Optional[str] = None, period_s: float = 0.5):
        self.core = core
        self.gpu_dev = gpu_dev
        self.period_s = float(period_s)
        self._stop = threading.Event()
        self._th: Optional[threading.Thread] = None
        self.samples: List[dict] = []
        self._t0 = time.perf_counter()

    def _sample_once(self):
        rec: dict = {'t_s': time.perf_counter() - self._t0}
        try:
            import psutil
            mi = psutil.Process().memory_info()
            priv = getattr(mi, 'private', None)
            rec['rss_mb'] = mi.rss / (1024.0 * 1024.0)
            rec['private_mb'] = (priv if priv is not None else mi.vms) / (1024.0 * 1024.0)
            pk = getattr(mi, 'peak_wset', 0)
            if pk:
                rec['peak_wset_mb'] = pk / (1024.0 * 1024.0)
        except Exception:                                   # noqa: BLE001
            pass
        if self.core is not None and self.gpu_dev:
            gm = _gpu_total_mem_mb(self.core, self.gpu_dev)
            if gm is not None:
                rec['gpu_mem_mb'] = gm
        self.samples.append(rec)

    def _loop(self):
        while not self._stop.is_set():
            self._sample_once()
            self._stop.wait(self.period_s)

    def start(self):
        self._t0 = time.perf_counter()
        self._stop.clear()
        self._sample_once()
        self._th = threading.Thread(target=self._loop, name='liv-procmem', daemon=True)
        self._th.start()

    def stop(self) -> dict:
        self._stop.set()
        if self._th is not None:
            self._th.join(timeout=3.0)
        self._sample_once()
        return self.summarize()

    def summarize(self) -> dict:
        def _series_stats(key: str) -> dict:
            vals = [s[key] for s in self.samples if key in s]
            if not vals:
                return {'n': 0}
            a = np.asarray(vals, dtype=np.float64)
            return {
                'n': int(a.size),
                'start': round(float(a[0]), 1),
                'p50': round(float(np.percentile(a, 50)), 1),
                'p95': round(float(np.percentile(a, 95)), 1),
                'max': round(float(a.max()), 1),
                'end': round(float(a[-1]), 1),
            }

        drift_mb_per_min = None
        pairs = [(s['t_s'], s['rss_mb']) for s in self.samples if 'rss_mb' in s]
        if len(pairs) >= 4:
            ts = np.asarray([p[0] for p in pairs], dtype=np.float64) / 60.0
            ys = np.asarray([p[1] for p in pairs], dtype=np.float64)
            if float(ts[-1] - ts[0]) > 0.05:
                slope = float(np.polyfit(ts, ys, 1)[0])
                drift_mb_per_min = round(slope, 2)

        peaks = [s['peak_wset_mb'] for s in self.samples if 'peak_wset_mb' in s]
        return {
            'rss_mb': _series_stats('rss_mb'),
            'private_mb': _series_stats('private_mb'),
            'peak_wset_mb': round(max(peaks), 1) if peaks else None,
            'gpu_mem_mb': _series_stats('gpu_mem_mb'),
            'rss_drift_mb_per_min': drift_mb_per_min,
        }


def _nearest_chunk_end(chunk_log: List[dict], wall_s: float) -> Optional[float]:
    prev = None
    for c in chunk_log:
        we = float(c.get('wall_end_s', 0.0))
        if we <= wall_s + 0.01:
            prev = we
        else:
            break
    return prev


def _build_windows_60s(audio_s: float, text_records: List[Tuple[float, str]],
                       pcm_records: List[Tuple[float, int]],
                       speech_log: List[dict]) -> List[dict]:
    n_win = max(1, int(math.ceil(audio_s / 60.0)))
    out = []
    for i in range(n_win):
        t0, t1 = i * 60.0, min(audio_s, (i + 1) * 60.0)
        win_txt = ''.join(txt for a_s, txt in text_records if t0 <= a_s < t1 or (i == n_win - 1 and a_s >= t0))
        win_samples = sum(n for a_s, n in pcm_records if t0 <= a_s < t1 or (i == n_win - 1 and a_s >= t0))
        win_sp = [s for s in speech_log if t0 <= float(s.get('src_sec', 0.0)) < t1 or (i == n_win - 1 and float(s.get('src_sec', 0.0)) >= t0)]
        guards = sum(1 for s in win_sp if s.get('guard_reason'))
        out.append({
            'win_idx': i,
            'start_s': round(t0, 1),
            'end_s': round(t1, 1),
            'writes': len(win_sp),
            'chars': len(win_txt),
            'out_audio_s': round(win_samples / float(SR_OUT), 2),
            'guard_triggers': guards,
            'max_repeat_run': max_consecutive_char_repeat(win_txt),
        })
    return out


def _evaluate_clip(engine, clip: dict, chunk_ms: int, out_dir: str,
                   is_mock: bool = False) -> dict:
    clip_id = clip['id']
    direction = clip['direction']
    tgt_lang = direction.split('2')[-1]
    pace = float(clip.get('pace', 1.0))

    if is_mock:
        dur = float(clip.get('mock_sec', 8.0))
        t = np.arange(int(dur * SR_IN), dtype=np.float32) / float(SR_IN)
        wav = (0.05 * np.sin(2.0 * math.pi * 220.0 * t)).astype(np.float32)
    else:
        wav = _load_audio_slice(clip['audio'], clip.get('max_sec'))
    audio_s = wav.size / float(SR_IN)
    onset_s = detect_speech_onset_s(wav, SR_IN)

    core = getattr(engine, 'core', None)
    gpu_dev = 'GPU.0' if (not is_mock and 'GPU.0' in (engine.active_devices or {}).values()) else None
    mem_sampler = _ProcMemSampler(core=core, gpu_dev=gpu_dev, period_s=0.5)

    text_chunks: List[str] = []
    text_records: List[Tuple[float, str]] = []
    pcm_chunks: List[np.ndarray] = []
    pcm_records: List[Tuple[float, int]] = []
    state = {'in_s': 0.0, 't_first_text': None, 't_first_audio': None}
    lock = threading.Lock()
    t_run0 = time.perf_counter()

    def _on_text(delta: str):
        if not delta:
            return
        now = time.perf_counter() - t_run0
        with lock:
            if state['t_first_text'] is None:
                state['t_first_text'] = now
            text_chunks.append(delta)
            text_records.append((state['in_s'], delta))

    def _on_pcm(arr: np.ndarray):
        if arr is None or arr.size == 0:
            return
        now = time.perf_counter() - t_run0
        cp = np.asarray(arr, dtype=np.float32).reshape(-1).copy()
        with lock:
            if state['t_first_audio'] is None:
                state['t_first_audio'] = now
            pcm_chunks.append(cp)
            pcm_records.append((state['in_s'], int(cp.size)))

    mem_sampler.start()
    sess = engine.create_session(direction=direction, on_text=_on_text, on_pcm=_on_pcm)
    push_step = int(SR_IN * 0.1)  # 100 ms feed cadence
    t_run0 = time.perf_counter()
    pos = 0
    while pos < wav.size:
        end = min(wav.size, pos + push_step)
        seg = wav[pos:end]
        pos = end
        state['in_s'] = pos / float(SR_IN)
        sess.push_pcm(seg)
        if pace > 0.0:
            target_t = t_run0 + (pos / float(SR_IN)) / pace
            rem = target_t - time.perf_counter()
            if rem > 0.0:
                time.sleep(rem)
    t_feed_end = time.perf_counter()
    sess.finish()
    t_end = time.perf_counter()
    mem_summary = mem_sampler.stop()

    wall_s = t_end - t_run0
    tail_drain_s = max(0.0, t_end - t_feed_end)
    tel = sess.telemetry_dict() if hasattr(sess, 'telemetry_dict') else {
        'direction': direction,
        'dual_thinker': False,
        'dual_thinker_handoffs': 0,
        'guard_triggers': 0,
        'talker_resets': {'guard': 0, 'sentence': 0, 'hard': 0},
        'keepalive': None,
        'metrics': sess.metrics.to_dict(),
        'chunk_log': [],
        'speech_log': [],
        'hift_log': [],
        'text_events': [],
        'pcm_events': [],
    }

    full_text = ''.join(text_chunks)
    full_pcm = np.concatenate(pcm_chunks) if pcm_chunks else np.empty(0, dtype=np.float32)

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f'{clip_id}.txt'), 'w', encoding='utf-8') as f:
        for a_s, txt in text_records:
            f.write(f'[{a_s:7.2f}s] {txt}\n')
    _write_wav_i16(os.path.join(out_dir, f'{clip_id}.wav'), full_pcm, SR_OUT)

    # Perf stats
    chunk_log = tel.get('chunk_log') or []
    speech_log = tel.get('speech_log') or []
    hift_log = tel.get('hift_log') or []
    enc_vals = [float(c['encoder_ms']) for c in chunk_log if c.get('encoder_ms') is not None]
    th_vals = [float(c['thinker_ms']) for c in chunk_log if c.get('thinker_ms') is not None]
    s1_vals = [float(c['stage1_ms']) for c in chunk_log if c.get('stage1_ms') is not None]
    wr_vals = [float(s['write_ms']) for s in speech_log if s.get('write_ms') is not None]
    sq_vals = [float(s['queue_wait_ms']) for s in speech_log if s.get('queue_wait_ms') is not None]
    hf_vals = [float(h['hift_ms']) for h in hift_log if h.get('hift_ms') is not None]
    hq_vals = [float(h['queue_ms']) for h in hift_log if h.get('queue_ms') is not None]

    audio_health = compute_audio_health(full_pcm, SR_OUT)
    m = tel.get('metrics') or {}
    perf = {
        'audio_s': round(audio_s, 2),
        'wall_s': round(wall_s, 2),
        'pace': pace,
        'rtf_wall': round(wall_s / audio_s, 4) if audio_s > 0 else None,
        'x_realtime': round(audio_s / wall_s, 3) if wall_s > 0 else None,
        'tail_drain_s': round(tail_drain_s, 3),
        'encoder_ms': _pct(enc_vals),
        'thinker_ms': _pct(th_vals),
        'stage1_ms': _pct(s1_vals),
        'stage1_misses_over_chunk_ms': sum(1 for v in s1_vals if v > chunk_ms),
        'write_ms': _pct(wr_vals),
        'write_misses_over_chunk_ms': sum(1 for v in wr_vals if v > chunk_ms),
        'speech_queue_wait_ms': _pct(sq_vals),
        'hift_ms': _pct(hf_vals),
        'hift_queue_ms': _pct(hq_vals),
        'stage1_compute_rtf': round(sum(s1_vals) / 1000.0 / audio_s, 4) if audio_s > 0 else 0.0,
        'stage2_compute_rtf': round(sum(wr_vals) / 1000.0 / audio_s, 4) if audio_s > 0 else 0.0,
        'hift_compute_rtf': round(sum(hf_vals) / 1000.0 / audio_s, 4) if audio_s > 0 else 0.0,
        'chunks': int(m.get('chunks', 0)),
        'writes': int(m.get('writes', 0)),
        'waits': int(m.get('waits', 0)),
        'out_audio_s': audio_health['out_s'],
        'out_in_dur_ratio': round(audio_health['out_s'] / audio_s, 3) if audio_s > 0 else 0.0,
        'dual_thinker': bool(tel.get('dual_thinker', False)),
        'dual_thinker_handoffs': int(tel.get('dual_thinker_handoffs', 0)),
        'guard_triggers': int(tel.get('guard_triggers', 0)),
        'talker_resets': dict(tel.get('talker_resets') or {}),
        'gpu_keepalive': tel.get('keepalive'),
    }

    # Latency stats
    ft_ms = round(state['t_first_text'] * 1000.0, 1) if state['t_first_text'] is not None else None
    fa_ms = round(state['t_first_audio'] * 1000.0, 1) if state['t_first_audio'] is not None else None
    onset_ms = onset_s * 1000.0

    chunk_to_text = []
    for ev in (tel.get('text_events') or []):
        w_s = float(ev[0])
        ce = _nearest_chunk_end(chunk_log, w_s)
        if ce is not None:
            chunk_to_text.append(max(0.0, (w_s - ce) * 1000.0))

    chunk_to_audio = []
    write_end_to_audio = []
    for s in speech_log:
        fp = s.get('first_pcm_wall_s')
        if fp is None:
            continue
        fp_s = float(fp)
        ce = _nearest_chunk_end(chunk_log, float(s.get('enqueue_wall_s', fp_s)))
        if ce is not None:
            chunk_to_audio.append(max(0.0, (fp_s - ce) * 1000.0))
        write_end_to_audio.append(max(0.0, (fp_s - float(s.get('end_wall_s', fp_s))) * 1000.0))

    c2t_stats = _pct(chunk_to_text)
    perceived_text_lag = None
    if c2t_stats.get('n'):
        perceived_text_lag = {
            'n': c2t_stats['n'],
            'p50': round(c2t_stats['p50'] + chunk_ms, 1),
            'p95': round(c2t_stats['p95'] + chunk_ms, 1),
            'max': round(c2t_stats['max'] + chunk_ms, 1),
        }

    latency = {
        'speech_onset_s': onset_s,
        'first_text_ms_from_start': ft_ms,
        'first_text_ms_from_onset': round(ft_ms - onset_ms, 1) if ft_ms is not None else None,
        'first_audio_ms_from_start': fa_ms,
        'first_audio_ms_from_onset': round(fa_ms - onset_ms, 1) if fa_ms is not None else None,
        'chunk_to_text_lag_ms': c2t_stats,
        'perceived_text_lag_ms': perceived_text_lag,
        'chunk_to_audio_lag_ms': _pct(chunk_to_audio),
        'write_end_to_audio_ms': _pct(write_end_to_audio),
        'tail_drain_ms': round(tail_drain_s * 1000.0, 1),
    }

    # Accuracy & stability stats (numeric ONLY — no raw text in JSON!)
    tok_fn = tokenize_zh_char if tgt_lang == 'zh' else tokenize_en_word
    hyp_tokens = tok_fn(full_text)
    src_ref_text = load_ref_text(clip.get('src_ref') or '', clip.get('src_ref_window'))
    src_tok_fn = tokenize_en_word if direction.startswith('en') else tokenize_zh_char
    src_ref_units = len(src_tok_fn(src_ref_text)) if src_ref_text else None

    vs_lc = None
    mt_ref_path = clip.get('mt_ref')
    if mt_ref_path and os.path.isfile(mt_ref_path):
        ref_mt_text = load_ref_text(mt_ref_path)
        ref_mt_tokens = tok_fn(ref_mt_text)
        vs_lc = {
            'chrf': corpus_chrf(full_text, ref_mt_text, strip_whitespace=(tgt_lang == 'zh')),
            'bleu': corpus_bleu(hyp_tokens, ref_mt_tokens),
            'hyp_chars': len(full_text),
            'ref_chars': len(ref_mt_text),
            'len_ratio': round(len(full_text) / float(len(ref_mt_text)), 3) if ref_mt_text else None,
        }

    accuracy = {
        'total_chars': len(full_text),
        'total_tokens': len(hyp_tokens),
        'chars_per_min': round(len(full_text) / (audio_s / 60.0), 1) if audio_s > 0 else 0.0,
        'src_ref_units': src_ref_units,
        'target_script_ratio': target_script_ratio(full_text, tgt_lang),
        'max_consecutive_char_repeat': max_consecutive_char_repeat(full_text),
        'repeat_4gram_ratio': repeat_ngram_ratio(hyp_tokens, 4),
        'repeat_8gram_ratio': repeat_ngram_ratio(hyp_tokens, 8),
        'vs_livecaption_mt': vs_lc,
        'windows_60s': _build_windows_60s(audio_s, text_records, pcm_records, speech_log),
        'audio_health': audio_health,
    }

    return {
        'id': clip_id,
        'direction': direction,
        'perf': perf,
        'latency': latency,
        'accuracy': accuracy,
        'memory': mem_summary,
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description='LIV-021 E2E MVP benchmark')
    ap.add_argument('--suite', choices=['livecaption_mvp'], default='livecaption_mvp')
    ap.add_argument('--clip_only', default=None, help='Run a single clip ID from the suite')
    ap.add_argument('--preset', default='panther_lake_optimal')
    ap.add_argument('--chunk_ms', type=int, default=2560)
    ap.add_argument('--base_dir', default=ROOT)
    ap.add_argument('--out', required=True, help='Output summary JSON path')
    ap.add_argument('--out_dir', required=True, help='Output directory for wav/txt artifacts')
    ap.add_argument('--timing_valid', default='true')
    ap.add_argument('--npu_cache', action='store_true', help='Enable NPU CACHE_DIR (default off for cold benchmarks)')
    ap.add_argument('--mock', action='store_true', help='Use MockLiveEngine (for unit tests)')
    args = ap.parse_args(argv)

    clips = list(LIVECAPTION_MVP_SUITE)
    if args.clip_only:
        clips = [c for c in clips if c['id'] == args.clip_only]
        if not clips:
            raise SystemExit(f'Unknown clip_only id: {args.clip_only}')

    mw = MemWatch(period=0.2)
    mw.start('run')
    ov_ver = 'mock'
    t_load0 = time.perf_counter()
    if args.mock:
        from runtime.patch import MockLiveEngine
        engine = MockLiveEngine()
        engine.cfg['chunk_ms'] = int(args.chunk_ms)
        engine.load()
        total_load_s = round(time.perf_counter() - t_load0, 2)
    else:
        import openvino as ov
        from runtime.device_config import apply_preset, default_config, probe_devices
        from runtime.patch import OVLiveEngine

        ov_ver = ov.__version__
        core = ov.Core()
        avail = [d['id'] for d in probe_devices(core)]
        cfg = default_config(avail)
        if args.preset:
            cfg = apply_preset(cfg, args.preset)
        cfg['chunk_ms'] = int(args.chunk_ms)
        en = bool(args.npu_cache)
        cfg['cache_enabled'] = en
        cfg['npu_cache_enabled'] = en
        cfg['gpu_cache_enabled'] = en
        cfg['cpu_cache_enabled'] = en
        cfg['prewarm_buckets'] = False
        engine = OVLiveEngine(cfg=cfg, base_dir=os.path.abspath(args.base_dir), core=core,
                              on_log=lambda m: print(f'[engine] {m}', flush=True))
        engine.load()
        total_load_s = round(time.perf_counter() - t_load0, 2)

    mw.begin('timed')
    results = []
    for clip in clips:
        print(f'[eval] Starting clip {clip["id"]} ({clip["direction"]}, pace={clip["pace"]})...', flush=True)
        res = _evaluate_clip(engine, clip, chunk_ms=args.chunk_ms, out_dir=args.out_dir, is_mock=args.mock)
        print(
            f'[eval] Done {clip["id"]}: wall={res["perf"]["wall_s"]}s '
            f'rtf={res["perf"]["rtf_wall"]} guards={res["perf"]["guard_triggers"]} '
            f'ft={res["latency"]["first_text_ms_from_onset"]}ms '
            f'fa={res["latency"]["first_audio_ms_from_onset"]}ms',
            flush=True,
        )
        results.append(res)
    mw.end('timed')
    mw.stop()

    rep_mem = mw.report()
    min_run = rep_mem.get('min_mb', {}).get('run')
    min_timed = rep_mem.get('min_mb', {}).get('timed')
    tv_flag = parse_flag(args.timing_valid)
    tv_ok, tv_reason = judge(args.timing_valid, min_timed)

    summary = {
        'suite': args.suite,
        'mock': bool(args.mock),
        'base_dir': os.path.abspath(args.base_dir),
        'openvino_version': ov_ver,
        'preset': args.preset,
        'chunk_ms': int(args.chunk_ms),
        'active_devices': dict(getattr(engine, 'active_devices', {}) or {}),
        'compile_sec': dict(getattr(engine, 'compile_sec', {}) or {}),
        'total_load_s': total_load_s,
        'min_sys_avail_mb_run': min_run,
        'min_sys_avail_mb_timed': min_timed,
        'timing_valid_requested': tv_flag,
        'timing_valid': tv_ok,
        'timing_valid_reason': tv_reason,
        'memory': {
            'load_stages': dict(getattr(engine, 'stage_mem', {}) or {}),
            'memwatch': rep_mem,
        },
        'clips': results,
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f'[eval] Wrote summary JSON -> {args.out}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
