"""LIV-002: run the upstream offline pipeline on CPU fp32 and record golden tensors for every component.

Usage (A machine, in livoice_ov root, .venv_export):
    python -m bench.golden --model_dir models/LIVoice-Simul-4B --input_jsonl results/liv002_items.jsonl \
        --out results/liv002_golden [--chunk_ms 1920]
Items jsonl (one per line): {"id": "zh2en_01", "audio": "<abs path wav>", "tgt_lang": "en"}
  (optional "write_threshold": 0.2 for non zh<->en pairs, per README)

Outputs in --out:
  upstream/                  normal infer_offline outputs (texts, wavs, summary)
  thinker_<id>.npz           every thinker forward in order: x_000/h_000 ... + resets (attempt starts)
  lmhead_<id>.npz            top-20 (idx, val) of every lm_head call
  modules_<id>.npz           first K calls of each hooked module (inputs/outputs, flattened)
  shapes_<id>.json           shape/dtype log of EVERY call of every hooked module (+ call counts)
  shapes.json                merged, deduplicated signatures per module (what export scripts need)
  g1_profile.json            per decision step: thinker forward lengths -> N tokens per chunk (for G1)
"""
import argparse
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UPSTREAM = os.path.join(ROOT, 'third_party', 'LIVoice-Simul')
for p in (ROOT, UPSTREAM):
    if p not in sys.path:
        sys.path.insert(0, p)


def flat(obj, prefix, out):
    """Flatten tensors inside tuples/lists/dicts/ModelOutputs into out[prefix.key] = np.ndarray."""
    if torch.is_tensor(obj):
        out[prefix] = obj.detach().float().cpu().numpy() if obj.is_floating_point() else obj.detach().cpu().numpy()
    elif isinstance(obj, dict) or hasattr(obj, 'items'):
        try:
            items = list(obj.items())
        except Exception:                     # noqa: BLE001
            return
        for k, v in items:
            flat(v, f'{prefix}.{k}', out)
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            flat(v, f'{prefix}.{i}', out)


def sig(arrs):
    return {k: [list(v.shape), str(v.dtype)] for k, v in arrs.items()}


class Recorder:
    def __init__(self, keep_calls=40, cap_mb=400):
        self.keep_calls, self.cap = keep_calls, cap_mb * 2**20
        self.reset_item(None)

    def reset_item(self, item_id):
        self.item = item_id
        self.thinker, self.resets, self.lm = [], [], []
        self.mod = {}
        self.mod_bytes = 0
        self.shapes = defaultdict(list)
        self.counts = defaultdict(int)

    # ---- generic module hook --------------------------------------------------
    def hook(self, name):
        def fn(module, args, kwargs, output):
            self.counts[name] += 1
            ins, outs = {}, {}
            flat(args, 'in', ins)
            flat({k: v for k, v in kwargs.items() if k != 'past_key_values'}, 'kw', ins)
            flat(output, 'out', outs)
            self.shapes[name].append(dict(sig(ins), **sig(outs)))
            n = self.counts[name]
            if n <= self.keep_calls:
                b = sum(v.nbytes for v in ins.values()) + sum(v.nbytes for v in outs.values())
                if self.mod_bytes + b <= self.cap:
                    self.mod_bytes += b
                    for k, v in {**ins, **outs}.items():
                        self.mod[f'{name}/{n - 1:04d}/{k}'] = v
        return fn

    # ---- thinker: every call, plus reset marker -----------------------------------
    def thinker_hook(self, module, args, kwargs, output):
        x = kwargs.get('inputs_embeds')
        if x is None:
            return
        pkv = kwargs.get('past_key_values')
        if pkv is None or _cache_len(pkv, getattr(module, 'config', None)) == 0:
            self.resets.append(len(self.thinker))
        h = output.last_hidden_state if hasattr(output, 'last_hidden_state') else output[0]
        self.thinker.append((x.detach().float().cpu().numpy(), h.detach().float().cpu().numpy()))

    def lm_hook(self, module, args, output):
        v, i = output.detach().float().reshape(-1, output.shape[-1])[-1].topk(20)
        self.lm.append((i.numpy(), v.numpy()))

    # ---- save -------------------------------------------------------------------------
    def save(self, out_dir):
        tag = self.item
        d = {}
        for n, (x, h) in enumerate(self.thinker):
            d[f'x_{n:04d}'], d[f'h_{n:04d}'] = x, h
        d['resets'] = np.asarray(self.resets, dtype=np.int64)
        np.savez_compressed(os.path.join(out_dir, f'thinker_{tag}.npz'), **d)
        np.savez_compressed(os.path.join(out_dir, f'lmhead_{tag}.npz'),
                            idx=np.stack([a for a, _ in self.lm]) if self.lm else np.zeros((0, 20), np.int64),
                            val=np.stack([b for _, b in self.lm]) if self.lm else np.zeros((0, 20), np.float32))
        if self.mod:
            np.savez_compressed(os.path.join(out_dir, f'modules_{tag}.npz'), **self.mod)
        with open(os.path.join(out_dir, f'shapes_{tag}.json'), 'w', encoding='utf-8') as f:
            json.dump(dict(counts=self.counts, calls=self.shapes), f)
        lens = [x.shape[1] for x, _ in self.thinker]
        return dict(id=tag, thinker_calls=len(lens), resets=self.resets, thinker_lens=lens,
                    lm_calls=len(self.lm), counts=dict(self.counts))


def _first_full_attn(config):
    """Index of the first full-attention layer (transformers 5.x hybrid models put linear-attention layers,
    whose cache length is always 0, at index 0).  None when the config has no layer_types."""
    for c in (config, getattr(config, 'text_config', None)):
        kinds = getattr(c, 'layer_types', None) if c is not None else None
        if kinds:
            return next((i for i, k in enumerate(kinds) if k == 'full_attention'), 0)
    return None


def _cache_len(cache, config=None):
    """Tokens already in the KV cache.  LIV-002 fix: DynamicCache.get_seq_length() without a layer index looks at
    layer 0 (linear attention, always 0) => every forward was recorded as a reset (steps=0).  Mirrors upstream
    qwen3_5_compat._cached_length()."""
    if not hasattr(cache, 'get_seq_length'):
        return 1
    idx = _first_full_attn(config)
    try:
        return int(cache.get_seq_length(idx)) if idx is not None else int(cache.get_seq_length())
    except Exception:                         # noqa: BLE001
        return 1


def g1_profile(lens, resets):
    """Split the forward-length sequence into decision steps: a step starts at a forward with L>1
    (<|chunk|> + audio frames [+ wait]) and the following L=1 forwards are translation tokens/decisions."""
    steps, cur = [], None
    rs = set(resets)
    for n, L in enumerate(lens):
        if n in rs:
            if cur:
                steps.append(cur)
            cur = None
            continue                          # instruction prefill, not a chunk step
        if L > 1:
            if cur:
                steps.append(cur)
            cur = dict(L=L, n1=0)
        elif cur is not None:
            cur['n1'] += 1
    if cur:
        steps.append(cur)
    return steps


def _n1_stats(items):
    n1 = [s['n1'] for it in items for s in it['steps']]
    return dict(n=len(n1), mean=float(np.mean(n1)) if n1 else 0,
                p50=float(np.percentile(n1, 50)) if n1 else 0,
                p95=float(np.percentile(n1, 95)) if n1 else 0, max=max(n1) if n1 else 0)


def reprofile(out_dir):
    """LIV-002: re-split decision steps for a run recorded with the old _cache_len bug (resets == every call).
    Uses thinker_lens already in g1_profile.json; the bad file is kept as g1_profile.cachelen_bug.json."""
    p = os.path.join(out_dir, 'g1_profile.json')
    with open(p, encoding='utf-8') as f:
        prof = json.load(f)
    bak = os.path.join(out_dir, 'g1_profile.cachelen_bug.json')
    if not os.path.exists(bak):
        with open(bak, 'w', encoding='utf-8') as f:
            json.dump(prof, f, indent=1)
    for it in prof['items']:
        it['resets_recorded'] = it.get('resets')
        it['resets'] = [0] if it['thinker_lens'] else []
        it['steps'] = g1_profile(it['thinker_lens'], it['resets'])
    prof['n1_per_step'] = _n1_stats(prof['items'])
    prof['reprofiled'] = 'resets = first forward of each item (LIV-002 _cache_len fix)'
    with open(p, 'w', encoding='utf-8') as f:
        json.dump(prof, f, indent=1)
    for it in prof['items']:
        print(f"[golden] {it['id']}: thinker_calls={it['thinker_calls']} steps={len(it['steps'])}")
    print('[golden] n1 per step:', json.dumps(prof['n1_per_step']))
    return 0


def install(model, rec, log):
    hooks = []
    hooks.append(model.thinker.register_forward_hook(rec.thinker_hook, with_kwargs=True))
    hooks.append(model.lm_head.register_forward_hook(rec.lm_hook))
    targets = {}
    for name in ('audio_encoder', 'audio_proj', 'talker'):
        m = getattr(model, name, None)
        if isinstance(m, torch.nn.Module):
            targets[name] = m
    talker = getattr(model, 'talker', None)
    if isinstance(talker, torch.nn.Module):
        for cname, child in talker.named_children():
            targets[f'talker.{cname}'] = child
    sd = getattr(model, 'speech_decoder', None)
    if sd is not None:
        flow, hift = sd
        targets['flow'] = flow
        for cname, child in flow.named_children():
            targets[f'flow.{cname}'] = child
        est = getattr(getattr(flow, 'decoder', None), 'estimator', None)
        if isinstance(est, torch.nn.Module):
            targets['flow.decoder.estimator'] = est
        targets['hift'] = hift
    for name, m in targets.items():
        hooks.append(m.register_forward_hook(rec.hook(name), with_kwargs=True))
    log(f'golden hooks on: thinker, lm_head, {", ".join(targets)}')
    return hooks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model_dir')
    ap.add_argument('--input_jsonl')
    ap.add_argument('--reprofile', action='store_true',
                    help='recompute g1_profile.json from an existing --out dir (no inference); resets = first forward '
                         'of each item (each item starts with an empty cache)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--chunk_ms', type=int, default=1920)
    ap.add_argument('--keep_calls', type=int, default=40)
    a, extra = ap.parse_known_args()
    if a.reprofile:
        return reprofile(a.out)
    if not a.model_dir or not a.input_jsonl:
        ap.error('--model_dir and --input_jsonl are required unless --reprofile')
    os.makedirs(a.out, exist_ok=True)
    from inference import infer_offline as io

    rec = Recorder(keep_calls=a.keep_calls)
    orig_setup, orig_run = io.setup_runtime, io._run_item
    state = {}

    def setup_runtime(args):
        out = orig_setup(args)
        state['hooks'] = install(out[0], rec, print)
        return out

    def run_item(model, tokenizer, ids, mel_fn, args, r, **kw):
        rec.reset_item(r['id'])
        t0 = time.perf_counter()
        try:
            return orig_run(model, tokenizer, ids, mel_fn, args, r, **kw)
        finally:
            info = rec.save(a.out)
            info['wall_sec'] = round(time.perf_counter() - t0, 2)
            info['steps'] = g1_profile(info['thinker_lens'], info['resets'])
            state.setdefault('items', []).append(info)
            print(f"[golden] {r['id']}: thinker_calls={info['thinker_calls']} steps={len(info['steps'])} "
                  f"wall={info['wall_sec']}s")

    io.setup_runtime, io._run_item = setup_runtime, run_item
    argv = ['--model_dir', a.model_dir, '--input_jsonl', a.input_jsonl, '--out_dir', os.path.join(a.out, 'upstream'),
            '--device', 'cpu', '--dtype', 'float32', '--chunk_ms', str(a.chunk_ms),
            '--event_jsonl', os.path.join(a.out, 'events.jsonl')] + extra
    rc = io.main(argv)

    merged = defaultdict(dict)
    for it in state.get('items', []):
        with open(os.path.join(a.out, f'shapes_{it["id"]}.json'), encoding='utf-8') as f:
            calls = json.load(f)['calls']
        for name, lst in calls.items():
            for s in lst:
                merged[name][json.dumps(s, sort_keys=True)] = s
    with open(os.path.join(a.out, 'shapes.json'), 'w', encoding='utf-8') as f:
        json.dump({k: list(v.values()) for k, v in merged.items()}, f, indent=1)
    prof = dict(chunk_ms=int(a.chunk_ms), items=state.get('items', []), n1_per_step=_n1_stats(state.get('items', [])))
    with open(os.path.join(a.out, 'g1_profile.json'), 'w', encoding='utf-8') as f:
        json.dump(prof, f, indent=1)
    print('[golden] n1 per step:', json.dumps(prof['n1_per_step']))
    return rc


if __name__ == '__main__':
    sys.exit(main())
