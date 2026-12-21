"""LIV-011: intelligibility check of vocoded wavs by MiniMax cloud ASR (asr-1.0) round trip -- run by the main
session (needs the MiniMax key and internet), never on A.

    python tools\\asr_roundtrip.py --manifest results\\liv011_wav\\asr_manifest.jsonl \
        --out results\\liv011_asr.json [--kinds ov ref ov_live ref_live] [--dry_run]

Manifest: jsonl rows written by `component_parity vocode --asr_manifest` (id, kind, wav, lang, text, ok).
Per wav: POST <base>/v1/speech_to_text (model asr-1.0, response_format json; language header = row lang) with the
key / region / proxy from ~/.mmx/config.json (same call as ~/asr_baseline/scripts/mm_asr.py; wavs here are
< 500 s so no splitting).  Transcripts are cached next to the manifest (asr_cache/<id>_<kind>.json) and reused.
Scores: per id, character error rate (zh) / word error rate (others) of every kind against the transcript of the
torch reference render (`ref`, or `ref_live` for live kinds) -- i.e. "does the OV render say the same thing" --
and against the row's text when present.  --dry_run: no network, just lists what would be sent.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, y in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y))
        prev = cur
    return prev[-1]


def units(text, lang):
    t = re.sub(r"[^\w\s']", ' ', (text or '').lower())
    if lang in ('zh', 'ja'):
        return [c for c in t if not c.isspace()]
    return t.split()


def error_rate(hyp, ref, lang):
    r, h = units(ref, lang), units(hyp, lang)
    if not r:
        return None
    return round(edit_distance(h, r) / len(r), 4)


def load_cfg(path=None):
    path = path or os.path.expanduser('~/.mmx/config.json')
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def transcribe(wav, lang, cfg, timeout=300, tries=4):
    import requests
    url = ('https://api.minimaxi.com' if cfg.get('region') == 'cn' else 'https://api.minimax.io') + \
        '/v1/speech_to_text'
    prox = {'https': cfg['proxy'], 'http': cfg['proxy']} if cfg.get('proxy') else None
    headers = {'Authorization': 'Bearer ' + cfg['api_key']}
    if lang:
        headers['language'] = lang
    last = None
    for k in range(tries):
        try:
            with open(wav, 'rb') as f:
                r = requests.post(url, headers=headers, data={'model': 'asr-1.0', 'response_format': 'json'},
                                  files={'file': (os.path.basename(wav), f, 'audio/wav')}, proxies=prox,
                                  timeout=timeout)
            j = r.json()
            if r.status_code == 200 and 'text' in j:
                return j['text']
            last = f'{r.status_code} {str(j)[:200]}'
        except Exception as e:                               # noqa: BLE001
            last = repr(e)
        time.sleep(5 * (k + 1))
    raise RuntimeError(f'ASR failed for {wav}: {last}')


def transcribe_mmx(wav, lang=None, timeout=300, tries=3):
    """Run MiniMax cloud ASR via local mmx-cli (supports OAuth config without api_key)."""
    exe = shutil.which('mmx') or 'mmx'
    cmd = [exe, 'speech', 'transcribe', '--file', str(wav), '--response-format', 'json', '--output', 'json']
    if lang:
        cmd.extend(['--language', str(lang)])
    last = None
    for k in range(tries):
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8', timeout=timeout)
            if proc.returncode == 0:
                out = (proc.stdout or '').strip()
                try:
                    j = json.loads(out)
                    if isinstance(j, dict):
                        if 'text' in j and isinstance(j['text'], str):
                            return j['text']
                        data = j.get('data')
                        if isinstance(data, dict) and isinstance(data.get('text'), str):
                            return data['text']
                        if isinstance(j.get('result'), dict) and isinstance(j['result'].get('text'), str):
                            return j['result']['text']
                    last = f'unexpected json keys: {list(j.keys()) if isinstance(j, dict) else type(j).__name__}'
                except json.JSONDecodeError:
                    if out:
                        return out
                    last = 'empty stdout'
            else:
                last = f'rc={proc.returncode} stderr={(proc.stderr or "")[:200]}'
        except Exception as e:                               # noqa: BLE001
            last = repr(e)
        if k + 1 < tries:
            time.sleep(5 * (k + 1))
    raise RuntimeError(f'mmx ASR failed for {wav}: {last}')


def score(rows, texts):
    """rows: manifest rows; texts: {(id, kind): transcript}.  -> per id error rates vs the reference render."""
    out = {}
    for r in rows:
        t = texts.get((r['id'], r['kind']))
        if t is None:
            continue
        lang = r.get('lang')
        base = 'ref_live' if r['kind'].endswith('_live') else 'ref'
        ref_t = texts.get((r['id'], base))
        d = out.setdefault(r['id'], dict(lang=lang))
        d[r['kind']] = dict(chars=len(t), vs_ref_render=error_rate(t, ref_t, lang) if ref_t is not None and
                            r['kind'] != base else None,
                            vs_text=error_rate(t, r.get('text'), lang) if r.get('text') else None)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--kinds', nargs='*', default=None, help='subset of ov ref ov_live ref_live')
    ap.add_argument('--config', default=None, help='default ~/.mmx/config.json')
    ap.add_argument('--backend', default='auto', choices=['auto', 'http', 'mmx'],
                    help='auto: legacy http if api_key present else mmx-cli OAuth (LIV-017)')
    ap.add_argument('--dry_run', action='store_true')
    a = ap.parse_args(argv)
    rows = [json.loads(x) for x in open(a.manifest, encoding='utf-8') if x.strip()]
    if a.kinds:
        rows = [r for r in rows if r['kind'] in a.kinds]
    cache = os.path.join(os.path.dirname(os.path.abspath(a.manifest)), 'asr_cache')
    plan = [dict(id=r['id'], kind=r['kind'], wav=r['wav'], lang=r.get('lang'), ok=r.get('ok', True)) for r in rows]
    if a.dry_run:
        res = dict(dry_run=True, n=len(plan), plan=plan)
    else:
        cfg = None
        backend = a.backend
        if backend == 'auto':
            try:
                cfg = load_cfg(a.config)
            except Exception:                                # noqa: BLE001
                cfg = {}
            backend = 'http' if cfg.get('api_key') else 'mmx'
        elif backend == 'http':
            cfg = load_cfg(a.config)
        os.makedirs(cache, exist_ok=True)
        texts = {}
        for r in rows:
            cp = os.path.join(cache, f"{r['id']}_{r['kind']}.json")
            if os.path.isfile(cp):
                with open(cp, encoding='utf-8') as f:
                    texts[(r['id'], r['kind'])] = json.load(f)['text']
                continue
            if not r.get('ok', True):                       # silent / NaN render: nothing to transcribe
                texts[(r['id'], r['kind'])] = ''
                continue
            if backend == 'mmx':
                t = transcribe_mmx(r['wav'], r.get('lang'))
            else:
                t = transcribe(r['wav'], r.get('lang'), cfg)
            with open(cp, 'w', encoding='utf-8') as f:
                json.dump(dict(text=t), f, ensure_ascii=False)
            texts[(r['id'], r['kind'])] = t
            print(r['id'], r['kind'], len(t), 'chars', flush=True)
        res = dict(dry_run=False, backend=backend, n=len(rows), scores=score(rows, texts), cache=cache)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    print('wrote', a.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
