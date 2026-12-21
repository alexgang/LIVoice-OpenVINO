"""LIV-015: Talker-in-the-loop long-clip quality comparison (m512 vs m1024 vs unbounded upstream ref).

Concatenates `talker.fusion/*/out` conditioning segments from multiple golden items (e.g. 3 x 15 s = ~45 s per
group, forcing multiple ring wraps on m512 and at least one on m1024), drives `SITalker.stream_generate` across
every segment, optionally vocodes all arms with the SAME Flow+HiFT and voice reference, saves wavs + an
`asr_manifest.jsonl` (A machine does NOT run ASR), and reports token agreement + phase-insensitive audio metrics.
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UPSTREAM = os.path.join(ROOT, 'third_party', 'LIVoice-Simul')
for _p in (ROOT, UPSTREAM):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def parse_groups(golden_dir, groups_arg=None):
    """Parse ['name=id1,id2,id3', ...] or auto-group modules_*.npz by language-pair prefix (e.g. zh2en)."""
    if groups_arg:
        out = []
        for spec in groups_arg:
            if '=' not in spec:
                raise ValueError(f'group spec must be name=id1,id2,... got {spec!r}')
            name, rest = spec.split('=', 1)
            ids = [x.strip() for x in rest.split(',') if x.strip()]
            if not name.strip() or not ids:
                raise ValueError(f'invalid group spec {spec!r}')
            out.append((name.strip(), ids))
        return out
    by_prefix = {}
    for path in sorted(glob.glob(os.path.join(golden_dir, 'modules_*.npz'))):
        bn = os.path.basename(path)
        item_id = bn[len('modules_'):-len('.npz')]
        pref = item_id.split('_', 1)[0]
        by_prefix.setdefault(pref, []).append(item_id)
    return sorted(by_prefix.items())


def load_group_conds(golden_dir, item_ids):
    """Return (conds, meta) where conds is [(item_id, seg_idx, ndarray[1, L, D]), ...]."""
    conds, boundaries = [], []
    total = 0
    for item_id in item_ids:
        path = os.path.join(golden_dir, f'modules_{item_id}.npz')
        if not os.path.isfile(path):
            raise FileNotFoundError(f'missing golden modules file: {path}')
        z = np.load(path, allow_pickle=True)
        keys = sorted(k for k in z.files if k.startswith('talker.fusion/') and k.endswith('/out'))
        if not keys:
            raise ValueError(f'no talker.fusion/*/out arrays in {path}')
        boundaries.append(dict(id=item_id, start_seg=len(conds), n_segs=len(keys), start_cond_tokens=total))
        for si, k in enumerate(keys):
            arr = np.asarray(z[k], dtype=np.float32)
            if arr.ndim == 2:
                arr = arr[None]
            conds.append((item_id, si, arr))
            total += int(arr.shape[1])
    return conds, dict(item_ids=list(item_ids), n_writes=len(conds), total_cond_tokens=total,
                       item_boundaries=boundaries)


def run_talker_arm(talker, conds, graph=None, *, sampling='ras', seed=0, max_speech_tokens=200,
                   top_k=25, top_p=0.8, win_size=10, tau_r=0.1, dtype=None):
    """Roll out `talker.stream_generate` over `conds` using `graph` (or eager unbounded DynamicCache if None)."""
    from model.model_si import TalkerStreamState
    torch.manual_seed(seed)
    np.random.seed(seed)
    if dtype is None:
        dtype = next(talker.parameters()).dtype
    state = TalkerStreamState(talker, dtype=dtype)
    if graph is not None:
        graph.reset()
        state.graph = graph
    tk_k = 1 if sampling == 'greedy' else int(top_k)
    tk_p = 1.0 if sampling == 'greedy' else float(top_p)
    tk_tau = 1.0 if sampling == 'greedy' else float(tau_r)
    tokens = []
    first_wrap_token_idx = None
    first_wrap_seg_idx = None
    t0 = time.perf_counter()
    for idx, (_item_id, _seg_idx, arr) in enumerate(conds):
        cond_t = torch.from_numpy(arr).to(dtype=dtype, device=state.device)
        w0 = int(graph.stats['wrap_prefills']) if graph is not None else 0
        toks = list(talker.stream_generate(state, cond_t, finalize=False, max_speech_tokens=int(max_speech_tokens),
                                           top_k=tk_k, top_p=tk_p, win_size=int(win_size), tau_r=tk_tau))
        if graph is not None and first_wrap_token_idx is None and int(graph.stats['wrap_prefills']) > w0:
            first_wrap_token_idx = len(tokens)
            first_wrap_seg_idx = idx
        tokens.extend(int(t) for t in toks)
    tail = list(talker.stream_generate(state, finalize=True, max_speech_tokens=int(max_speech_tokens),
                                       top_k=tk_k, top_p=tk_p, win_size=int(win_size), tau_r=tk_tau))
    tokens.extend(int(t) for t in tail)
    dt = time.perf_counter() - t0
    return dict(tokens=tokens, n_tokens=len(tokens), speech_sec=round(len(tokens) / 25.0, 2),
                n_seg=int(state.n_seg), n_fill=int(state.n_fill), n_segcap=int(state.n_segcap),
                seg_lens=[int(x) for x in state.seg_lens], last_stop_reason=state.last_stop_reason,
                wraps=int(graph.stats['wrap_prefills']) if graph is not None else 0,
                wrap_windowed=int(graph.stats.get('wrap_windowed', 0)) if graph is not None else 0,
                pos_final=int(graph.pos) if graph is not None else None,
                first_wrap_token_idx=first_wrap_token_idx, first_wrap_seg_idx=first_wrap_seg_idx,
                gen_sec=round(dt, 2))


def token_compare(toks_a, toks_b, segs_a, segs_b, wrap_idx=None):
    """Compare token sequences and per-segment lengths between two arms."""
    na, nb = len(toks_a), len(toks_b)
    n = min(na, nb)
    out = dict(len_a=na, len_b=nb, len_ratio=round(na / max(1, nb), 4),
               token_agree=round(float(np.mean([a == b for a, b in zip(toks_a[:n], toks_b[:n])])), 4) if n else None)
    if wrap_idx is not None and 0 < wrap_idx < n:
        out['token_agree_pre_wrap'] = round(
            float(np.mean([a == b for a, b in zip(toks_a[:wrap_idx], toks_b[:wrap_idx])])), 4)
        out['token_agree_post_wrap'] = round(
            float(np.mean([a == b for a, b in zip(toks_a[wrap_idx:n], toks_b[wrap_idx:n])])), 4)
    else:
        out['token_agree_pre_wrap'] = None
        out['token_agree_post_wrap'] = None
    ns = min(len(segs_a), len(segs_b))
    out['seg_len_mae'] = round(float(np.mean([abs(a - b) for a, b in zip(segs_a[:ns], segs_b[:ns])])), 2) if ns else None
    return out


def _strip_tokens(arm_res):
    return {k: v for k, v in arm_res.items() if k != 'tokens'}


def _load_voice_ref(items_jsonl, item_id, decoder_dir, core):
    if not items_jsonl or not os.path.isfile(items_jsonl):
        return None
    audio_map = {}
    with open(items_jsonl, encoding='utf-8') as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                audio_map[r['id']] = r.get('audio')
    wav_path = audio_map.get(item_id)
    if not wav_path or not os.path.isfile(wav_path):
        return None
    from bench import vocoder_parity as vp
    from runtime.ov_frontend import OVCampPlus, OVSourcePrompt
    w16 = vp.load_wav(wav_path, vp.SR16)
    w24 = vp.load_wav(wav_path, vp.SR24)
    cam = OVCampPlus(os.path.join(decoder_dir, 'campplus.onnx'), core=core)
    pr = OVSourcePrompt(os.path.join(decoder_dir, 'speech_tokenizer_v3.onnx'), core=core)
    spk = cam(w16)
    p_tok, p_feat = pr(w16, max_sec=2.0, position='tail', wav24=w24)
    if p_tok is not None and len(p_tok) > 50:
        p_tok, p_feat = p_tok[-50:], p_feat[:, -100:]
    return vp._voice_ref(spk, p_tok, p_feat)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model_dir', required=True)
    ap.add_argument('--golden_dir', required=True)
    ap.add_argument('--groups', nargs='*', default=None, help='group specs name=id1,id2,... (default: auto by prefix)')
    ap.add_argument('--items_jsonl', default=None, help='jsonl with id->audio paths for shared voice prompt')
    ap.add_argument('--m1024_ir', default=None)
    ap.add_argument('--m512_ir', default=None)
    ap.add_argument('--talker_device', default='GPU.0')
    ap.add_argument('--talker_lens', nargs='+', default=['dyn'])
    ap.add_argument('--talker_wrap', default='split2', choices=['split2', 'steps'])
    ap.add_argument('--flow_ir', default=None)
    ap.add_argument('--hift_ir', default=None)
    ap.add_argument('--flow_device', default='GPU.0')
    ap.add_argument('--hift_device', default='CPU')
    ap.add_argument('--flow_buckets', nargs='+', default=['lazy'])
    ap.add_argument('--hift_buckets', nargs='+', default=['lazy'])
    ap.add_argument('--flow_context_sec', type=float, default=None)
    ap.add_argument('--ode_steps', type=int, default=5)
    ap.add_argument('--sampling', choices=['ras', 'greedy'], default='ras')
    ap.add_argument('--max_speech_tokens', type=int, default=200)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--arms', nargs='+', default=['ref', 'm1024', 'm512'], choices=['ref', 'm1024', 'm512'])
    ap.add_argument('--save_wav', default=None)
    ap.add_argument('--asr_manifest', default=None)
    ap.add_argument('--decoder_dir', default=None)
    ap.add_argument('--out', required=True)
    ap.add_argument('--timing_valid', default='unknown')
    ap.add_argument('--mem_period', type=float, default=0.2)
    a = ap.parse_args()

    from bench.memwatch import MemWatch, apply as judge_timing
    from export.upstream_load import load_flow_hift, load_si
    from runtime.buckets import parse_buckets
    from runtime.devices import compile_config, device_names
    from runtime.ov_talker import OVTalkerDecodeGraph, compile_talker

    watch = MemWatch(period=a.mem_period).start('run')
    groups = parse_groups(a.golden_dir, a.groups)
    if not groups:
        watch.stop()
        raise SystemExit(f'no groups found in {a.golden_dir}')

    import openvino as ov
    core = ov.Core()
    res = dict(ov=ov.__version__, devices=device_names(core), args=vars(a), groups={})
    model = load_si(a.model_dir, 'float32', keep=('talker',))
    talker = model.talker
    talker.eval()

    lens = [x if x == 'dyn' else int(x) for x in a.talker_lens] if a.talker_lens else None
    t_cfg, _ = compile_config(core, a.talker_device)
    graphs = {}
    if 'm1024' in a.arms:
        if not a.m1024_ir:
            watch.stop()
            raise SystemExit('--m1024_ir required when arm m1024 is enabled')
        comp1024 = compile_talker(a.m1024_ir, a.talker_device, lens=lens, config=t_cfg, core=core)
        graphs['m1024'] = OVTalkerDecodeGraph(compiled=comp1024, ring=True, pin_sos=True,
                                              wrap_prefill=a.talker_wrap, on_nan='raise')
    if 'm512' in a.arms:
        if not a.m512_ir:
            watch.stop()
            raise SystemExit('--m512_ir required when arm m512 is enabled')
        comp512 = compile_talker(a.m512_ir, a.talker_device, lens=lens, config=t_cfg, core=core)
        graphs['m512'] = OVTalkerDecodeGraph(compiled=comp512, ring=True, pin_sos=True,
                                             wrap_prefill=a.talker_wrap, on_nan='raise')

    # Shared vocoder (either OV Flow+HiFT or torch Flow+HiFT)
    from bench import vocoder_parity as vp
    use_ov_voc = bool(a.flow_ir and a.hift_ir)
    if use_ov_voc:
        from runtime.ov_flow import OVFlow
        from runtime.ov_hift import OVHiFT
        _, hift_torch, dec_dir, _ = load_flow_hift(a.model_dir, keep=('hift',), decoder_dir=a.decoder_dir)
        f_cfg, _ = compile_config(core, a.flow_device)
        h_cfg, _ = compile_config(core, a.hift_device)
        if a.hift_device.startswith('CPU'):
            h_cfg['INFERENCE_PRECISION_HINT'] = 'f32'
        fb, flazy = parse_buckets(a.flow_buckets)
        hb, hlazy = parse_buckets(a.hift_buckets)
        voc_flow = OVFlow(a.flow_ir, a.flow_device, config=f_cfg, core=core, buckets=fb, lazy=flazy)
        voc_hift = OVHiFT(a.hift_ir, hift_torch, a.hift_device, config=h_cfg, core=core, buckets=hb, lazy=hlazy)
        res['vocoder'] = dict(kind='ov', flow_device=a.flow_device, hift_device=a.hift_device,
                              flow_context_sec=a.flow_context_sec)
    else:
        voc_flow, hift_torch, dec_dir, _ = load_flow_hift(a.model_dir, keep=('flow', 'hift'), decoder_dir=a.decoder_dir)
        voc_hift = hift_torch
        res['vocoder'] = dict(kind='torch', flow_device='CPU', hift_device='CPU', flow_context_sec=a.flow_context_sec)
    host = vp.decoder_host_cls()(voc_flow, voc_hift)

    manifest = []
    try:
        watch.begin('timed')
        for gname, item_ids in groups:
            conds, gmeta = load_group_conds(a.golden_dir, item_ids)
            vref = _load_voice_ref(a.items_jsonl, item_ids[0], dec_dir, core)
            arm_runs, wavs, mels = {}, {}, {}
            for arm in a.arms:
                g = graphs.get(arm)
                run = run_talker_arm(talker, conds, graph=g, sampling=a.sampling, seed=a.seed,
                                     max_speech_tokens=a.max_speech_tokens)
                arm_runs[arm] = run
                if a.save_wav or len(a.arms) > 1:
                    mel_list = []
                    w, ts, st = vp.live_decode(host, run['tokens'], vref, ode_steps=a.ode_steps,
                                               mel_out=mel_list, flow_context_sec=a.flow_context_sec)
                    wavs[arm] = w
                    mels[arm] = torch.cat(mel_list, -1) if mel_list else None
                    run['vocode_stats'] = st
                    run['vocode_health'] = vp.wav_health(w)
                    run['vocode_sec'] = round(float(sum(ts)), 2)
                    if a.save_wav:
                        out_w = os.path.join(a.save_wav, f'{gname}_{arm}.wav')
                        vp.save_wav(out_w, np.nan_to_num(w))
                        manifest.append(dict(id=gname, kind=arm, wav=os.path.abspath(out_w),
                                             lang=vp.item_lang(gname), ok=run['vocode_health']['ok']))
            cmp = {}
            for pa, pb in (('m512', 'ref'), ('m1024', 'ref'), ('m512', 'm1024')):
                if pa in arm_runs and pb in arm_runs:
                    ra, rb = arm_runs[pa], arm_runs[pb]
                    c = token_compare(ra['tokens'], rb['tokens'], ra['seg_lens'], rb['seg_lens'],
                                      wrap_idx=ra.get('first_wrap_token_idx'))
                    if pa in wavs and pb in wavs:
                        c['audio'] = vp.aligned_metrics(wavs[pa], wavs[pb], mels.get(pa), mels.get(pb), hift_torch)
                    cmp[f'{pa}_vs_{pb}'] = c
            res['groups'][gname] = dict(meta=gmeta, has_voice_ref=vref is not None,
                                        arms={k: _strip_tokens(v) for k, v in arm_runs.items()}, compare=cmp)
            print('[longclip]', gname, json.dumps({k: _strip_tokens(v) for k, v in arm_runs.items()}))
    finally:
        watch.end('timed')
        watch.stop()

    if use_ov_voc:
        res['buckets'] = dict(flow=voc_flow.estimator.bucket_report(), hift=voc_hift.bucket_report())
    if a.asr_manifest and manifest:
        os.makedirs(os.path.dirname(os.path.abspath(a.asr_manifest)), exist_ok=True)
        with open(a.asr_manifest, 'w', encoding='utf-8') as f:
            for m in manifest:
                f.write(json.dumps(m, ensure_ascii=False) + '\n')
        res['asr_manifest'] = a.asr_manifest
    judge_timing(res, watch, a.timing_valid)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=1, default=str)
    print('wrote', a.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
