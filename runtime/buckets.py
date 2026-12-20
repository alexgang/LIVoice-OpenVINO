"""Static-bucket selection for the Flow DiT / HiFT body (LIV-015: compile on demand).

Isolated memory on A (LIV-013 tools/ir_mem.py): Flow fp16 GPU all 6 buckets 5129 MB vs T800 alone 926 MB; HiFT CPU
6 buckets 1800 MB vs T256 alone 229 MB.  The live window only ever uses one or two buckets, so:
  * an explicit list (e.g. --flow_buckets 800, --hift_buckets 256) compiles exactly those (eager, as before);
  * 'lazy' keeps the candidate list (IR meta, or the given list) but compiles a bucket on its first use;
  * 'dyn' compiles the dynamic graph once.
A length above the largest candidate still compiles a rounded-up bucket (counted in stats['lazy_compiles'] as
before); a lazily compiled candidate is counted in stats['on_demand_compiles'].
"""


def parse_buckets(v):
    """CLI / option value -> (buckets, lazy).

    None / [] -> (None, False): all IR-meta buckets, eager (pre-LIV-015 default)
    'dyn' / ['dyn'] -> ('dyn', False)
    'lazy' / ['lazy'] -> (None, True): IR-meta candidates, compiled on first use
    ['lazy', 600, 800] / 'lazy:600,800' -> ([600, 800], True)
    [800] / (800,) / '800' -> ([800], False)
    """
    if v is None:
        return None, False
    if isinstance(v, str):
        s = v.strip().lower()
        if s == 'dyn':
            return 'dyn', False
        if s.startswith('lazy'):
            rest = s[4:].lstrip(':')
            return ([int(x) for x in rest.replace(',', ' ').split()] or None), True
        return [int(x) for x in s.replace(',', ' ').split()] or None, False
    items = list(v)
    if not items:
        return None, False
    low = [str(x).strip().lower() for x in items]
    if low == ['dyn']:
        return 'dyn', False
    lazy = 'lazy' in low
    nums = [int(x) for x, l in zip(items, low) if l != 'lazy']
    return (nums or None), lazy


def bucket_report(obj):
    """Compiled-bucket summary of an OVFlowEstimator / OVHiFT (json-friendly)."""
    st = obj.stats
    mode = 'dyn' if obj.dyn else ('lazy' if obj.lazy else 'eager')
    rep = dict(mode=mode, device=obj.device,
               candidates=['dyn'] if obj.dyn else [int(b) for b in obj.buckets],
               compiled=[str(k) for k in sorted(obj.compiled, key=lambda k: (isinstance(k, str), k))],
               compile_sec={str(k): v for k, v in obj.compile_sec.items()},
               on_demand_compiles=int(st.get('on_demand_compiles', 0)),
               lazy_compiles=int(st.get('lazy_compiles', 0)),
               calls_by_bucket={k: int(v[0]) for k, v in st.get('by_bucket', {}).items()})
    cpu = getattr(obj, '_cpu', None)
    if cpu:
        rep['cpu_fallback'] = [str(k) for k in cpu]
    return rep
