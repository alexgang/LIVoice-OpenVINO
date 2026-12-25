"""Real-engine + StreamingSeparator concurrency benchmark (Step 2 hardware gate).

Runs 4 sequential 60 s real-time paced (1.0x) arms on one loaded OVLiveEngine:
  1. baseline  : OVLiveEngine only (bg_keep=False)
  2. cpu_t0    : OVLiveEngine + StreamingSeparator(CPU, ANY_CORE, threads=0)
  3. cpu_t4    : OVLiveEngine + StreamingSeparator(CPU, ANY_CORE, threads=4)
  4. gpu_f32   : OVLiveEngine + StreamingSeparator(GPU.0, f32)

Reports per-arm latency (encoder/thinker/stage1/write/hift p50/p95), separator
compile_s/rtf/lead_sec/blocks, and min_sys_avail_mb/peak_rss_mb via 0.2 s memwatch.
Also mixes the winning CPU arm's BGM blocks + dubbing PCM at D=12.0s (-4 dB duck)
to results/bench_bgsep_concurrent_mixed_12s.wav for ear-check.

Does NOT print or save any transcript text.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import threading
import time
import wave
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from runtime.bg_separator import SR_IN, StreamingSeparator  # noqa: E402
from runtime.device_config import load_config  # noqa: E402
from runtime.patch import OVLiveEngine  # noqa: E402

DEFAULT_CLIP = r'C:\Users\Trekker-PTL\shared\bgkeep\clips\bili_600s.wav'


def _pct(vals: List[float], q: float) -> Optional[float]:
    if not vals:
        return None
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return round(float(s[idx]), 2)


def _sys_avail_mb() -> float:
    import psutil
    return float(psutil.virtual_memory().available) / (1024.0 * 1024.0)


def _proc_rss_mb() -> float:
    import psutil
    return float(psutil.Process().memory_info().rss) / (1024.0 * 1024.0)


def _load_clip_48k_stereo(path: str, max_sec: float) -> Tuple[np.ndarray, np.ndarray]:
    """Return (stereo_48k [N, 2] float32, mono_16k [M] float32)."""
    from scipy.signal import resample_poly

    with wave.open(path, 'rb') as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        n = min(wf.getnframes(), int(round(sr * max_sec)))
        raw = wf.readframes(n)
    if sw == 2:
        data = np.frombuffer(raw, dtype='<i2').astype(np.float32) / 32768.0
    elif sw == 4:
        data = np.frombuffer(raw, dtype='<i4').astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f'Unsupported WAV sample width: {sw}')
    if ch == 1:
        stereo = np.stack([data, data], axis=1)
    else:
        frames = data.reshape(-1, ch)
        stereo = frames[:, :2].copy()
    if sr != SR_IN:
        g = math.gcd(sr, SR_IN)
        stereo = resample_poly(stereo, SR_IN // g, sr // g, axis=0).astype(np.float32)
    mono = stereo.mean(axis=1)
    g16 = math.gcd(SR_IN, 16000)
    mono16 = resample_poly(mono, 16000 // g16, SR_IN // g16).astype(np.float32)
    return stereo, mono16


def _offline_mix_12s(
    bg_blocks: List[Tuple[float, bytes, int]],
    dub_events: List[Tuple[float, np.ndarray]],
    total_sec: float,
    delay_sec: float = 12.0,
    duck_db: float = -4.0,
    out_path: Optional[Path] = None,
) -> Dict[str, float]:
    """Offline timestamp-aligned mix at 48 kHz stereo with -4 dB BGM ducking during dub."""
    from scipy.signal import resample_poly

    total_frames = int(round((total_sec + delay_sec + 4.0) * SR_IN))
    bgm_buf = np.zeros((total_frames, 2), dtype=np.float32)
    dub_buf = np.zeros(total_frames, dtype=np.float32)
    dub_mask = np.zeros(total_frames, dtype=bool)

    delay_frames = int(round(delay_sec * SR_IN))
    for t_start, pcm_bytes, n_frames in bg_blocks:
        i0 = delay_frames + int(round(t_start * SR_IN))
        arr = np.frombuffer(pcm_bytes, dtype='<i2').astype(np.float32).reshape(-1, 2) / 32768.0
        n = min(arr.shape[0], total_frames - i0)
        if i0 >= 0 and n > 0:
            bgm_buf[i0:i0 + n] = arr[:n]

    dub_cursor = 0
    for wall_t, pcm24 in dub_events:
        if pcm24.size == 0:
            continue
        pcm48 = resample_poly(pcm24.astype(np.float32), 2, 1).astype(np.float32)
        want = delay_frames + int(round(wall_t * SR_IN))
        i0 = max(want, dub_cursor)
        n = min(pcm48.size, total_frames - i0)
        if i0 >= 0 and n > 0:
            dub_buf[i0:i0 + n] += pcm48[:n]
            dub_mask[i0:i0 + n] = True
            dub_cursor = i0 + n

    # Smooth duck envelope (50 ms boxcar smoothing)
    target = np.where(dub_mask, float(10.0 ** (duck_db / 20.0)), 1.0).astype(np.float32)
    k = int(0.05 * SR_IN)
    if k > 1:
        env = np.convolve(target, np.ones(k, dtype=np.float32) / k, mode='same')
    else:
        env = target
    mixed = bgm_buf * env[:, None] + dub_buf[:, None]
    peak = float(np.max(np.abs(mixed))) if mixed.size else 0.0
    mixed = np.clip(mixed, -1.0, 1.0)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        i16 = (mixed * 32767.0).astype('<i2')
        with wave.open(str(out_path), 'wb') as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(SR_IN)
            wf.writeframes(i16.tobytes())
    return {
        'total_s': round(total_frames / SR_IN, 2),
        'bg_blocks': len(bg_blocks),
        'dub_chunks': len(dub_events),
        'peak_pre_clip': round(peak, 4),
    }


def _run_arm(
    engine: OVLiveEngine,
    stereo48: np.ndarray,
    mono16: np.ndarray,
    *,
    arm_name: str,
    direction: str,
    sep_cfg: Optional[dict],
    pace: float,
    capture_audio: bool = False,
) -> Tuple[dict, List[Tuple[float, bytes, int]], List[Tuple[float, np.ndarray]]]:
    print(f'\n[bench] === ARM: {arm_name} (sep={sep_cfg}) ===', flush=True)
    min_avail = [_sys_avail_mb()]
    peak_rss = [_proc_rss_mb()]
    mw_stop = threading.Event()

    def _memwatch():
        while not mw_stop.is_set():
            av = _sys_avail_mb()
            rs = _proc_rss_mb()
            if av < min_avail[0]:
                min_avail[0] = av
            if rs > peak_rss[0]:
                peak_rss[0] = rs
            mw_stop.wait(0.2)

    mw = threading.Thread(target=_memwatch, name='bench-mw', daemon=True)
    mw.start()

    bg_blocks: List[Tuple[float, bytes, int]] = []
    dub_events: List[Tuple[float, np.ndarray]] = []
    bg_lock = threading.Lock()
    dub_lock = threading.Lock()
    t_start_wall = 0.0

    def _on_bg(t_s: float, pcm: bytes, n_frames: int):
        if capture_audio:
            with bg_lock:
                bg_blocks.append((float(t_s), pcm, int(n_frames)))

    sep: Optional[StreamingSeparator] = None
    sess = None
    t_wall0 = time.perf_counter()
    try:
        if sep_cfg is not None:
            sep = StreamingSeparator(
                _on_bg,
                device=sep_cfg['device'],
                core_type=sep_cfg.get('core_type', 'ANY_CORE'),
                threads=int(sep_cfg.get('threads', 0)),
                core=engine.core,
                base_dir=str(ROOT),
            ).start()
            # Wait briefly for separator compile so we measure steady-state concurrency cleanly
            t_wait = time.perf_counter() + 30.0
            while sep.state == 'starting' and time.perf_counter() < t_wait:
                time.sleep(0.1)
            print(f'[bench] separator state={sep.state} dev={sep.device} compile_s={sep.compile_s}', flush=True)
            if sep.state != 'ok':
                print(f'[bench] separator FAILED: {sep.reason}', flush=True)

        def _on_pcm(pcm: np.ndarray):
            if capture_audio:
                elapsed = max(0.0, time.perf_counter() - t_start_wall)
                with dub_lock:
                    dub_events.append((elapsed, np.asarray(pcm, dtype=np.float32).copy()))

        sess = engine.create_session(direction=direction, on_text=lambda _t: None, on_pcm=_on_pcm)

        step48 = 4800   # 100 ms
        step16 = 1600   # 100 ms
        n_steps = min(stereo48.shape[0] // step48, mono16.size // step16)
        t_start_wall = time.perf_counter()
        t_wall0 = t_start_wall

        for i in range(n_steps):
            if sep is not None and sep.state == 'ok':
                s48 = stereo48[i * step48:(i + 1) * step48]
                i16 = (np.clip(s48, -1.0, 1.0) * 32767.0).astype('<i2').tobytes()
                sep.push(i * step48, i16, channels=2, rate=SR_IN)
            m16 = mono16[i * step16:(i + 1) * step16]
            sess.push_pcm(m16)
            if pace > 0:
                target = t_start_wall + ((i + 1) * 0.1) / pace
                rem = target - time.perf_counter()
                if rem > 0:
                    time.sleep(rem)

        if sep is not None:
            sep.flush()
        sess.finish()
        if sep is not None:
            sep.join(timeout=30.0)
        wall_s = round(time.perf_counter() - t_wall0, 2)
        telem = sess.telemetry_dict()
        sep_st = sep.status() if sep is not None else None
    finally:
        if sep is not None:
            sep.stop()
            sep.join(timeout=5.0)
            sep = None
        if sess is not None:
            sess.close()
            sess = None
        mw_stop.set()
        mw.join(timeout=2.0)
        gc.collect()
        time.sleep(1.0)

    enc_vals = [float(c['encoder_ms']) for c in telem.get('chunk_log', []) if c.get('encoder_ms') is not None]
    thk_vals = [float(c['thinker_ms']) for c in telem.get('chunk_log', []) if c.get('thinker_ms') is not None]
    st1_vals = [float(c['stage1_ms']) for c in telem.get('chunk_log', []) if c.get('stage1_ms') is not None]
    wrt_vals = [float(s['write_ms']) for s in telem.get('speech_log', []) if s.get('write_ms') is not None]
    hft_vals = [float(h['hift_ms']) for h in telem.get('hift_log', []) if h.get('hift_ms') is not None]

    res = {
        'arm': arm_name,
        'sep_cfg': sep_cfg,
        'wall_s': wall_s,
        'chunks': telem['metrics'].get('chunks', 0),
        'writes': telem['metrics'].get('writes', 0),
        'out_sec': telem['metrics'].get('out_sec', 0.0),
        'encoder_ms': {'p50': _pct(enc_vals, 0.5), 'p95': _pct(enc_vals, 0.95), 'max': _pct(enc_vals, 1.0)},
        'thinker_ms': {'p50': _pct(thk_vals, 0.5), 'p95': _pct(thk_vals, 0.95), 'max': _pct(thk_vals, 1.0)},
        'stage1_ms': {'p50': _pct(st1_vals, 0.5), 'p95': _pct(st1_vals, 0.95), 'max': _pct(st1_vals, 1.0)},
        'write_ms': {'p50': _pct(wrt_vals, 0.5), 'p95': _pct(wrt_vals, 0.95), 'max': _pct(wrt_vals, 1.0)},
        'hift_ms': {'p50': _pct(hft_vals, 0.5), 'p95': _pct(hft_vals, 0.95), 'max': _pct(hft_vals, 1.0)},
        'min_sys_avail_mb': round(min_avail[0], 1),
        'peak_rss_mb': round(peak_rss[0], 1),
        'separator': sep_st,
    }
    print(
        f"[bench] {arm_name}: enc p50/p95={res['encoder_ms']['p50']}/{res['encoder_ms']['p95']}  "
        f"thk={res['thinker_ms']['p50']}/{res['thinker_ms']['p95']}  "
        f"st1={res['stage1_ms']['p50']}/{res['stage1_ms']['p95']}  "
        f"wrt={res['write_ms']['p50']}/{res['write_ms']['p95']}  "
        f"hft={res['hift_ms']['p50']}/{res['hift_ms']['p95']}  "
        f"min_avail={res['min_sys_avail_mb']}MB  peak_rss={res['peak_rss_mb']}MB",
        flush=True,
    )
    if sep_st:
        print(
            f"[bench]   sep: dev={sep_st['device']} state={sep_st['state']} compile={sep_st['compile_s']}s "
            f"rtf_p50={sep_st['rtf']} rtf_p90={sep_st['rtf_p90']} lead={sep_st['lead_sec']}s "
            f"blocks={sep_st['bg_blocks_sent']} chunks={sep_st['chunks']}",
            flush=True,
        )
    return res, bg_blocks, dub_events


def main() -> int:
    ap = argparse.ArgumentParser(description='Concurrent OVLiveEngine + StreamingSeparator benchmark')
    ap.add_argument('--clip', default=DEFAULT_CLIP)
    ap.add_argument('--direction', default='zh2en')
    ap.add_argument('--sec', type=float, default=60.0)
    ap.add_argument('--pace', type=float, default=1.0)
    ap.add_argument('--arms', default='baseline,cpu_t0,cpu_t4,gpu_f32')
    args = ap.parse_args()

    avail0 = _sys_avail_mb()
    print(f'[bench] start avail_mb={avail0:.1f}, clip={args.clip}, sec={args.sec}, direction={args.direction}', flush=True)
    if avail0 < 10240.0:
        raise RuntimeError(f'Available RAM {avail0:.1f} MB < 10240 MB safety threshold')

    stereo48, mono16 = _load_clip_48k_stereo(args.clip, args.sec)
    print(f'[bench] loaded audio: stereo48={stereo48.shape} mono16={mono16.shape}', flush=True)

    cfg, _ = load_config()
    t0 = time.perf_counter()
    engine = OVLiveEngine(cfg, base_dir=str(ROOT), on_log=lambda m: print(m, flush=True))
    engine.load()
    load_s = round(time.perf_counter() - t0, 2)
    print(f'[bench] OVLiveEngine loaded in {load_s}s, avail_mb={_sys_avail_mb():.1f}', flush=True)

    arm_specs = {
        'baseline': None,
        'cpu_t0': {'device': 'CPU', 'core_type': 'ANY_CORE', 'threads': 0},
        'cpu_t4': {'device': 'CPU', 'core_type': 'ANY_CORE', 'threads': 4},
        'gpu_f32': {'device': 'GPU.0', 'core_type': 'ANY_CORE', 'threads': 0},
    }
    wanted = [a.strip() for a in args.arms.split(',') if a.strip() in arm_specs]

    results = []
    cpu_captures: Dict[str, Tuple[List, List]] = {}
    for arm in wanted:
        cap = arm in ('cpu_t0', 'cpu_t4')
        res, bgs, dubs = _run_arm(
            engine, stereo48, mono16,
            arm_name=arm, direction=args.direction, sep_cfg=arm_specs[arm],
            pace=args.pace, capture_audio=cap,
        )
        results.append(res)
        if cap:
            cpu_captures[arm] = (bgs, dubs)

    # Pick winning CPU arm by combined write_ms p50 + hift_ms p50 + sep_rtf_p50 penalty
    def _score_cpu(r: dict) -> float:
        sep = r.get('separator') or {}
        rtf = float(sep.get('rtf') or 9.9)
        w = float((r.get('write_ms') or {}).get('p50') or 99999.0)
        h = float((r.get('hift_ms') or {}).get('p50') or 99999.0)
        return w + h + rtf * 1000.0

    cpu_results = [r for r in results if r['arm'] in ('cpu_t0', 'cpu_t4') and (r.get('separator') or {}).get('state') in ('ok', 'stopped')]
    winner = min(cpu_results, key=_score_cpu)['arm'] if cpu_results else None

    mix_info = None
    mixed_wav = ROOT / 'results' / 'bench_bgsep_concurrent_mixed_12s.wav'
    if winner and winner in cpu_captures:
        bgs, dubs = cpu_captures[winner]
        mix_info = _offline_mix_12s(bgs, dubs, args.sec, delay_sec=12.0, duck_db=-4.0, out_path=mixed_wav)
        print(f'[bench] wrote mixed preview ({winner}) -> {mixed_wav}: {mix_info}', flush=True)

    ts = time.strftime('%Y%m%d_%H%M%S')
    out_json = ROOT / 'results' / f'bench_bgsep_concurrent_{ts}.json'
    out_json.parent.mkdir(parents=True, exist_ok=True)
    report = {
        'clip': args.clip,
        'direction': args.direction,
        'sec': args.sec,
        'pace': args.pace,
        'load_s': load_s,
        'avail_mb_start': round(avail0, 1),
        'active_devices': engine.active_devices,
        'winner_cpu_arm': winner,
        'mixed_wav': str(mixed_wav) if mix_info else None,
        'mix_info': mix_info,
        'arms': results,
    }
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'[bench] report saved -> {out_json}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
