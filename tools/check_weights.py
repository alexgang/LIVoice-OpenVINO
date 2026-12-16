"""LIV-001：核对 LIVoice-Simul-4B 权重目录是否完整，并抽出关键维度（不做 SHA，按用户规定）。

用法：python tools/check_weights.py <model_dir> [--out results/liv001_weights.json]
输出：JSON（文件清单 + 大小 + 缺失项 + config 关键字段），同时打印摘要。退出码 0=完整，2=缺文件。
"""
import argparse
import json
import os
import sys

REQUIRED = [
    'config.json',
    'voxtral_processor_config.json',
    'model.safetensors.index.json',
    'speech_decoder/flow.pt',
    'speech_decoder/hift.pt',
    'speech_decoder/campplus.onnx',
    'speech_decoder/speech_tokenizer_v3.onnx',
]
YAML_CANDIDATES = ['speech_decoder/cosyvoice3.yaml']
KEYS = {
    'hidden_size', 'num_hidden_layers', 'num_attention_heads', 'num_key_value_heads', 'head_dim',
    'intermediate_size', 'vocab_size', 'layer_types', 'full_attention_interval',
    'linear_num_key_heads', 'linear_num_value_heads', 'linear_key_head_dim', 'linear_value_head_dim',
    'linear_conv_kernel_dim', 'rope_theta', 'partial_rotary_factor', 'max_position_embeddings',
    'model_type', 'architectures', 'torch_dtype', 'dtype', 'thinker_arch', 'streaming_token_ids',
    'talker_cond_positions', 'd_model', 'encoder_layers', 'num_mel_bins', 'sliding_window',
}


def walk(obj, prefix=''):
    """展开嵌套 config，只留关心的键；layer_types 压缩成计数。"""
    out = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            p = f'{prefix}.{k}' if prefix else k
            if k in KEYS:
                if k == 'layer_types' and isinstance(v, list):
                    counts = {}
                    for t in v:
                        counts[t] = counts.get(t, 0) + 1
                    out[p] = dict(n=len(v), counts=counts, first8=v[:8])
                else:
                    out[p] = v
            if isinstance(v, dict):
                out.update(walk(v, p))
    return out


def gib(n):
    return round(n / 2**30, 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('model_dir')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    d = os.path.abspath(a.model_dir)
    files, total = [], 0
    for root, _, names in os.walk(d):
        for n in names:
            p = os.path.join(root, n)
            rel = os.path.relpath(p, d).replace(os.sep, '/')
            if rel.startswith('.cache/'):
                continue
            sz = os.path.getsize(p)
            total += sz
            files.append(dict(path=rel, bytes=sz))
    have = {f['path'] for f in files}
    missing = [r for r in REQUIRED if r not in have]
    if not any(y in have for y in YAML_CANDIDATES) and not any(
            f.startswith('speech_decoder/') and f.endswith('.yaml') for f in have):
        missing.append('speech_decoder/*.yaml')
    shards = []
    idx = os.path.join(d, 'model.safetensors.index.json')
    if os.path.exists(idx):
        with open(idx, encoding='utf-8') as f:
            wm = json.load(f).get('weight_map', {})
        shards = sorted(set(wm.values()))
        missing += [s for s in shards if s not in have]
        prefixes = {}
        for k in wm:
            top = '.'.join(k.split('.')[:2])
            prefixes[top] = prefixes.get(top, 0) + 1
    else:
        prefixes = {}
    cfg = {}
    cp = os.path.join(d, 'config.json')
    if os.path.exists(cp):
        with open(cp, encoding='utf-8') as f:
            cfg = walk(json.load(f))
    rep = dict(model_dir=d, dir_name=os.path.basename(d), total_gib=gib(total), n_files=len(files),
               missing=missing, shards=shards, weight_prefixes=prefixes, config_keys=cfg,
               files=sorted(files, key=lambda x: x['path']))
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, 'w', encoding='utf-8') as f:
            json.dump(rep, f, ensure_ascii=False, indent=1)
    print(f'dir={rep["dir_name"]} files={len(files)} total={rep["total_gib"]} GiB shards={len(shards)}')
    print('missing:', missing or 'none')
    print('weight prefixes:', json.dumps(prefixes, ensure_ascii=False))
    for k, v in cfg.items():
        print(f'  {k} = {json.dumps(v, ensure_ascii=False)[:160]}')
    return 2 if missing else 0


if __name__ == '__main__':
    sys.exit(main())
