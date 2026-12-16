"""NNCF weight compression of exported IRs (LIV-003+).

    python -m export.quantize thinker <src_ir_dir> <dst_ir_dir> [--mode int4_sym|int8_asym|int8_sym] [--group -1]
                                                              [--head int8_asym|int4_sym|fp16]
    python -m export.quantize generic <src.xml> <dst.xml> --mode int8_asym

Weight-only compression -> no calibration data needed (plan v2). Channel-wise (group -1) INT4 symmetric
is the NPU-friendly default for the Thinker. `make_dummy_calib` only exists for smoke tests of
data-aware modes (AWQ / scale estimation) and must not be used for real quantization.
"""
import argparse
import json
import os
import shutil
import sys
import time

import numpy as np

MODES = {}


def _mode(name):
    import nncf
    m = nncf.CompressWeightsMode
    return {'int4_sym': m.INT4_SYM, 'int4_asym': m.INT4_ASYM, 'int8_sym': m.INT8_SYM,
            'int8_asym': m.INT8_ASYM}[name]


def compress_file(src, dst, mode, group=-1, ratio=1.0, dataset=None, awq=False):
    import nncf
    import openvino as ov
    core = ov.Core()
    t0 = time.perf_counter()
    model = core.read_model(src)
    kw = dict(mode=_mode(mode))
    if mode.startswith('int4'):
        kw.update(group_size=group, ratio=ratio)
        if dataset is not None:
            kw.update(dataset=dataset, awq=awq, scale_estimation=awq)
    cm = nncf.compress_weights(model, **kw)
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    ov.save_model(cm, dst, compress_to_fp16=False)
    mb = os.path.getsize(dst.replace('.xml', '.bin')) / 2**20
    print(f'{os.path.basename(src)} -> {mode} g={group}: {mb:.1f} MiB, {time.perf_counter() - t0:.1f}s')
    return mb


def quantize_thinker(src_dir, dst_dir, mode='int4_sym', group=-1, head='int8_asym'):
    with open(os.path.join(src_dir, 'thinker_meta.json'), encoding='utf-8') as f:
        meta = json.load(f)
    os.makedirs(dst_dir, exist_ok=True)
    sizes = {}
    for L in meta['lens']:
        n = f'thinker_L{L}.xml'
        sizes[n] = compress_file(os.path.join(src_dir, n), os.path.join(dst_dir, n), mode, group)
    hp = os.path.join(src_dir, 'lm_head.xml')
    if os.path.exists(hp):
        if head == 'fp16':
            for ext in ('.xml', '.bin'):
                shutil.copy2(hp.replace('.xml', ext), os.path.join(dst_dir, 'lm_head' + ext))
        else:
            sizes['lm_head.xml'] = compress_file(hp, os.path.join(dst_dir, 'lm_head.xml'), head, group)
    meta['weights'] = dict(mode=mode, group=group, head=head)
    with open(os.path.join(dst_dir, 'thinker_meta.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=1)
    return sizes


def make_dummy_calib(ir_xml, n=8, seed=0):
    """Random inputs with the right shapes/dtypes. SMOKE TESTS ONLY."""
    import nncf
    import openvino as ov
    model = ov.Core().read_model(ir_xml)
    rng = np.random.default_rng(seed)
    items = []
    for _ in range(n):
        d = {}
        for p in model.inputs:
            shp = [int(x) for x in p.get_partial_shape().to_shape()]
            dt = p.get_element_type().to_dtype()
            d[p.get_any_name()] = (np.zeros(shp, dt) if np.issubdtype(dt, np.integer)
                                   else (rng.standard_normal(shp) * 0.1).astype(dt))
        items.append(d)
    return nncf.Dataset(items)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('kind', choices=['thinker', 'generic'])
    ap.add_argument('src')
    ap.add_argument('dst')
    ap.add_argument('--mode', default=None)
    ap.add_argument('--group', type=int, default=-1)
    ap.add_argument('--head', default='int8_asym', choices=['int8_asym', 'int8_sym', 'int4_sym', 'fp16'])
    a = ap.parse_args()
    if a.kind == 'thinker':
        print(json.dumps(quantize_thinker(a.src, a.dst, a.mode or 'int4_sym', a.group, a.head), indent=1))
    else:
        compress_file(a.src, a.dst, a.mode or 'int8_asym', a.group)
    return 0


if __name__ == '__main__':
    sys.exit(main())
