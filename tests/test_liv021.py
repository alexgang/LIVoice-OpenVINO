"""Unit tests for LIV-021 (MVP packaging, diagnose, eval_e2e_mvp, host HiFT loader, telemetry)."""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def test_device_config_env_overrides_and_stale_abs_reset(monkeypatch, tmp_path):
    from runtime import device_config as dc

    cfg_file = tmp_path / 'custom_cfg.json'
    monkeypatch.setenv('LIVOICE_CONFIG_PATH', str(cfg_file))
    monkeypatch.setenv('LIVOICE_IR_DIR', str(tmp_path / 'my_ir'))
    monkeypatch.setenv('LIVOICE_MODELS_DIR', str(tmp_path / 'my_model'))
    assert dc.config_path() == str(cfg_file)
    d = dc.default_config(['CPU'])
    assert d['ir_root'] == str(tmp_path / 'my_ir')
    assert d['model_dir'] == str(tmp_path / 'my_model')

    stale = {
        'model_dir': str(tmp_path / 'does_not_exist_model'),
        'ir_root': str(tmp_path / 'does_not_exist_ir'),
        'devices': {'encoder': 'CPU', 'thinker': 'CPU', 'talker': 'CPU', 'flow': 'CPU', 'hift': 'CPU'},
    }
    monkeypatch.delenv('LIVOICE_IR_DIR', raising=False)
    monkeypatch.delenv('LIVOICE_MODELS_DIR', raising=False)
    out, warnings = dc.validate_config(stale, available_ids=['CPU'])
    assert out['model_dir'] == os.path.join('models', 'LIVoice-Simul-4B')
    assert out['ir_root'] == 'ir'
    assert any('model_dir' in w for w in warnings)
    assert any('ir_root' in w for w in warnings)


def test_load_host_hift_only_without_flow_pt(tmp_path, monkeypatch):
    """_load_host_hift_only must succeed when flow.pt does not exist."""
    import torch
    from runtime import patch as rp

    dec = tmp_path / 'speech_decoder'
    dec.mkdir(parents=True)
    (dec / 'cosyvoice3.yaml').write_text('hift: dummy\nflow: dummy\n', encoding='utf-8')
    torch.save({'generator.w': torch.tensor([1.0, 2.0])}, dec / 'hift.pt')
    assert not (dec / 'flow.pt').exists()

    class _DummyHiFT:
        def __init__(self):
            self.loaded = None
            self.eval_called = False

        def load_state_dict(self, sd, strict=True):
            assert strict is True
            assert 'w' in sd and 'generator.w' not in sd
            self.loaded = sd

        def to(self, device):
            assert device == 'cpu'
            return self

        def eval(self):
            self.eval_called = True
            return self

    dummy = _DummyHiFT()
    seen_overrides = {}

    def _fake_load_yaml(yaml_text, source=None, overrides=None):
        seen_overrides.update(overrides or {})
        return {'hift': dummy}

    import model.hyperpyyaml_guard as hg
    monkeypatch.setattr(hg, 'load_hyperpyyaml_checked', _fake_load_yaml)
    monkeypatch.setattr('export.upstream_load.cosy_path', lambda: None)

    hift, got_dir = rp._load_host_hift_only(str(tmp_path))
    assert hift is dummy
    assert dummy.eval_called is True
    assert seen_overrides.get('flow') is None
    assert os.path.normcase(got_dir) == os.path.normcase(str(dec))


def test_ov_stream_handle_telemetry_dict_shape():
    from runtime.patch import LiveMetrics, OVStreamHandle

    h = OVStreamHandle.__new__(OVStreamHandle)
    h.direction = 'en2zh'
    h._dual_thinker_active = True
    h.dual_thinker_handoffs = 2
    h.guard_triggers = 1
    h.talker_resets = {'guard': 1, 'sentence': 0, 'hard': 0}
    h._ka_stats = {'pings': 5}
    h._ka_bg = None
    h.metrics = LiveMetrics(chunks=3, writes=2, waits=1, in_sec=7.68, out_sec=4.2)
    h.chunk_log = [{'chunk_idx': 1, 'stage1_ms': 1200.0}]
    h.speech_log = [{'write_id': 1, 'write_ms': 1800.0}]
    h.hift_log = [{'hift_ms': 900.0, 'queue_ms': 10.0}]
    h.text_events = [(1.2, 2.56, 4)]
    h.pcm_events = [(2.1, 2.56, 2400)]

    tel = h.telemetry_dict()
    assert tel['dual_thinker'] is True
    assert tel['dual_thinker_handoffs'] == 2
    assert tel['guard_triggers'] == 1
    assert tel['talker_resets']['guard'] == 1
    assert len(tel['chunk_log']) == 1
    assert len(tel['speech_log']) == 1
    assert len(tel['hift_log']) == 1
    assert tel['text_events'] == [(1.2, 2.56, 4)]
    assert tel['pcm_events'] == [(2.1, 2.56, 2400)]


def test_eval_e2e_mvp_metrics_and_mock_run(tmp_path):
    from bench import eval_e2e_mvp as em

    # Pure-Python BLEU & chrF sanity
    tok_zh = em.tokenize_zh_char('你好，世界！GPU 加速')
    assert tok_zh == ['你', '好', '世', '界', 'gpu', '加', '速']
    assert em.corpus_bleu(tok_zh, tok_zh) == pytest.approx(100.0, abs=0.01)
    assert em.corpus_chrf('今天天气真不错', '今天天气真不错') == pytest.approx(100.0, abs=0.01)
    assert 0.0 < em.corpus_chrf('今天天气不错', '今天天气真不错') < 100.0
    assert em.corpus_bleu([], tok_zh) == 0.0
    assert em.corpus_chrf('', 'abc') == 0.0

    # Degeneracy & script ratio
    assert em.max_consecutive_char_repeat('1888888888a') == 9
    assert em.repeat_ngram_ratio(['a', 'b', 'c', 'd', 'a', 'b', 'c', 'd'], 4) > 0.0
    assert em.target_script_ratio('你好世界', 'zh') == 1.0
    assert em.target_script_ratio('hello', 'en') == 1.0

    # Onset detection
    wav = np.zeros(16000, dtype=np.float32)
    wav[8000:12000] = 0.2
    assert em.detect_speech_onset_s(wav, 16000) == pytest.approx(0.5, abs=0.01)

    # Full --mock run
    out_json = tmp_path / 'mock_eval.json'
    out_dir = tmp_path / 'mock_out'
    rc = em.main([
        '--mock', '--clip_only', 'spe_600s_en2zh',
        '--out', str(out_json), '--out_dir', str(out_dir),
    ])
    assert rc == 0
    assert out_json.is_file()
    data = json.loads(out_json.read_text(encoding='utf-8'))
    assert data['mock'] is True
    assert len(data['clips']) == 1
    c = data['clips'][0]
    assert c['id'] == 'spe_600s_en2zh'
    assert c['accuracy']['total_chars'] > 0
    assert c['accuracy']['audio_health']['out_samples'] > 0
    # Ensure raw demo text is NOT embedded in summary JSON
    raw_json = out_json.read_text(encoding='utf-8')
    assert '同声传译' not in raw_json
    assert (out_dir / 'spe_600s_en2zh.wav').is_file()
    assert (out_dir / 'spe_600s_en2zh.txt').is_file()


def test_diagnose_json_and_failure_handling(tmp_path):
    from tools import diagnose

    rep = diagnose.run_diagnostics(str(tmp_path))
    assert rep['ok'] is False
    assert rep['model']['ok'] is False
    assert rep['ir']['ok'] is False
    rc = diagnose.main(['--root', str(tmp_path), '--json'])
    assert rc == 1


def test_build_mvp_cleanliness_scanner(tmp_path):
    from tools import build_mvp_package as bm

    pkg = tmp_path / 'pkg'
    pkg.mkdir()
    # Missing files flagged
    errs = bm.scan_package_cleanliness(str(pkg))
    assert any('MISSING' in e for e in errs)

    # Forbidden items & leaks flagged
    (pkg / 'python' / 'Lib' / 'site-packages').mkdir(parents=True)
    (pkg / 'python' / 'pyvenv.cfg').write_text('home = C:\\Python311\n', encoding='utf-8')
    (pkg / 'python' / 'Lib' / 'site-packages' / 'bad.pth').write_text(r'C:\Users\Trekker-PTL\foo', encoding='utf-8')
    (pkg / 'README.md').write_text('See LIV-020 in C:\\Users\\Trekker-PTL\\repo\n', encoding='utf-8')
    (pkg / 'models' / 'LIVoice-Simul-4B' / 'speech_decoder').mkdir(parents=True)
    (pkg / 'models' / 'LIVoice-Simul-4B' / 'speech_decoder' / 'flow.pt').write_bytes(b'x')
    (pkg / 'junk.pyc').write_bytes(b'x')
    (pkg / 'leak.blob').write_bytes(b'x')
    (pkg / 'leak.cl_cache').write_bytes(b'x')
    (pkg / '__pycache__').mkdir()
    (pkg / 'npu_cache').mkdir()
    (pkg / 'gpu_cache').mkdir()
    (pkg / 'cpu_cache').mkdir()
    (pkg / '~').mkdir()

    errs2 = bm.scan_package_cleanliness(str(pkg))
    joined = '\n'.join(errs2)
    assert 'FORBIDDEN pyvenv.cfg' in joined
    assert 'DEV PATH LEAK' in joined
    assert 'INTERNAL TASK ID LEAK' in joined
    assert 'FORBIDDEN unused weight' in joined
    assert 'FORBIDDEN artifact: junk.pyc' in joined
    assert 'FORBIDDEN artifact: leak.blob' in joined
    assert 'FORBIDDEN artifact: leak.cl_cache' in joined
    assert 'FORBIDDEN dir: /__pycache__' in joined
    assert 'FORBIDDEN dir: /npu_cache' in joined
    assert 'FORBIDDEN dir: /gpu_cache' in joined
    assert 'FORBIDDEN dir: /cpu_cache' in joined
    assert 'FORBIDDEN dir: /~' in joined
    assert 'ABS DRIVE PATH' in joined


def test_npu_cache_config_and_compile_configs(monkeypatch, tmp_path):
    from runtime import device_config as dc

    class _FakeCore:
        def get_property(self, dev, prop):
            if prop == 'SUPPORTED_PROPERTIES':
                if dev == 'NPU':
                    return ['NPU_TURBO', 'CACHE_DIR', 'CACHE_MODE']
                if dev == 'GPU.0':
                    return ['GPU_HOST_TASK_PRIORITY', 'CACHE_DIR', 'CACHE_MODE']
                if dev == 'CPU':
                    return ['SCHEDULING_CORE_TYPE', 'INFERENCE_NUM_THREADS']
            return []

    monkeypatch.delenv('LIVOICE_CACHE_DIR', raising=False)
    monkeypatch.delenv('LIVOICE_NPU_CACHE_MODE', raising=False)
    d = dc.default_config(['NPU', 'GPU.0', 'CPU'])
    assert d['cache_enabled'] is True
    assert d['npu_cache_enabled'] is True
    assert d['gpu_cache_enabled'] is True
    assert d['cpu_cache_enabled'] is True
    assert d['npu_cache_mode'] == 'OPTIMIZE_SIZE'

    # Explicit tmp cache dir: NPU in root, GPU in /gpu, CPU in /cpu
    cdir = tmp_path / 'my_cache'
    monkeypatch.setenv('LIVOICE_CACHE_DIR', str(cdir))
    cfg, _ = dc.validate_config(d, available_ids=['NPU', 'GPU.0', 'CPU'])
    ccfgs = dc.build_compile_configs(_FakeCore(), cfg)
    assert ccfgs['thinker'].get('CACHE_DIR') == os.path.abspath(str(cdir))
    assert ccfgs['thinker'].get('CACHE_MODE') == 'OPTIMIZE_SIZE'
    assert ccfgs['talker'].get('CACHE_DIR') == os.path.abspath(str(cdir / 'gpu'))
    assert ccfgs['flow'].get('CACHE_DIR') == os.path.abspath(str(cdir / 'gpu'))
    assert ccfgs['encoder'].get('CACHE_DIR') == os.path.abspath(str(cdir / 'cpu'))
    assert ccfgs['hift'].get('CACHE_DIR') == os.path.abspath(str(cdir / 'cpu'))
    assert cdir.is_dir()

    # Mode override via env
    monkeypatch.setenv('LIVOICE_NPU_CACHE_MODE', 'OPTIMIZE_SPEED')
    cfg2, _ = dc.validate_config(d, available_ids=['NPU', 'GPU.0', 'CPU'])
    ccfgs2 = dc.build_compile_configs(_FakeCore(), cfg2)
    assert ccfgs2['thinker'].get('CACHE_MODE') == 'OPTIMIZE_SPEED'
    assert ccfgs2['talker'].get('CACHE_MODE') == 'OPTIMIZE_SPEED'

    # Disable via env disables ALL devices
    monkeypatch.setenv('LIVOICE_CACHE_DIR', 'off')
    monkeypatch.delenv('LIVOICE_NPU_CACHE_MODE', raising=False)
    cfg3, _ = dc.validate_config(d, available_ids=['NPU', 'GPU.0', 'CPU'])
    assert cfg3['cache_enabled'] is False
    assert cfg3['npu_cache_enabled'] is False
    assert cfg3['gpu_cache_enabled'] is False
    assert cfg3['cpu_cache_enabled'] is False
    ccfgs3 = dc.build_compile_configs(_FakeCore(), cfg3)
    for st in ('encoder', 'thinker', 'talker', 'flow', 'hift'):
        assert 'CACHE_DIR' not in ccfgs3[st]
        assert 'CACHE_MODE' not in ccfgs3[st]


def test_output_device_headphone_selection_and_jitter_buffer():
    from app.audio_io import WinMMPCMPlayer, pick_default_output_device

    devs_with_hp = [
        {'id': 0, 'name': '0: Speaker (Realtek(R) Audio)', 'raw_name': 'Speaker (Realtek(R) Audio)', 'is_headphone': False},
        {'id': 1, 'name': '1: 头戴式耳机 (Plantronics C320-M)', 'raw_name': '头戴式耳机 (Plantronics C320-M)', 'is_headphone': True},
        {'id': -1, 'name': '系统默认输出设备', 'raw_name': '', 'is_headphone': False},
    ]
    assert pick_default_output_device(devs_with_hp)['id'] == 1

    devs_no_hp = [
        {'id': 0, 'name': '0: Speaker (Realtek(R) Audio)', 'raw_name': 'Speaker (Realtek(R) Audio)', 'is_headphone': False},
        {'id': -1, 'name': '系统默认输出设备', 'raw_name': '', 'is_headphone': False},
    ]
    assert pick_default_output_device(devs_no_hp)['id'] == -1

    # Jitter prebuffer behavior
    pl = WinMMPCMPlayer(sample_rate=24000, prebuffer_ms=480, device_id=1)
    pl._running = True
    # Below prebuffer -> returns silence
    pl.write(np.ones(4800, dtype=np.float32) * 0.5)  # 200 ms < 480 ms
    fr0, has0 = pl._pop_frame(960)
    assert has0 is False and float(np.max(np.abs(fr0))) == 0.0
    # Push enough to cross 480 ms -> starts playing with fade-in
    pl.write(np.ones(8000, dtype=np.float32) * 0.5)  # total 533 ms
    fr1, has1 = pl._pop_frame(960)
    assert has1 is True and abs(float(fr1[0])) < 1e-5 and float(fr1[-1]) == pytest.approx(0.5, abs=1e-4)
    # Drain remaining; partial tail fades out cleanly
    pl._eof = True
    last_has = False
    while True:
        fr, has = pl._pop_frame(960)
        if not has:
            break
        last_has = True
    assert last_has is True


def test_auto_tune_recommend_placement_profiles():
    from runtime.auto_tune import _build_decode_model, recommend_placement

    dm = _build_decode_model('f16')
    assert list(dm.input(0).shape) == [1, 1, 2048]

    # 1. Panther Lake (NPU + GPU.0 + hybrid CPU)
    ptl = {
        'NPU': {'prefill_gemm': {'ok': True, 'median_ms': 4.0}, 'decode_ar': {'ok': True, 'median_ms': 14.0}, 'conv_vocoder': {'ok': True, 'median_ms': 5.0}},
        'GPU.0': {'prefill_gemm': {'ok': True, 'median_ms': 3.0}, 'decode_ar': {'ok': True, 'median_ms': 2.0}, 'conv_vocoder': {'ok': True, 'median_ms': 1.5}},
        'CPU': {'prefill_gemm': {'ok': True, 'median_ms': 12.0}, 'decode_ar': {'ok': True, 'median_ms': 6.0}, 'conv_vocoder': {'ok': True, 'median_ms': 4.0}},
    }
    r1 = recommend_placement(ptl, ['NPU', 'GPU.0', 'CPU'], total_ram_mb=32768.0, hybrid_cpu=True)
    assert r1['recommended_config']['preset'] == 'panther_lake_optimal'
    assert r1['recommended_config']['devices'] == {
        'encoder': 'CPU', 'thinker': 'NPU', 'talker': 'GPU.0', 'flow': 'GPU.0', 'hift': 'CPU',
    }
    assert r1['recommended_config']['encoder_core_type'] == 'ECORE_ONLY'
    assert r1['recommended_config']['hift_core_type'] == 'PCORE_ONLY'
    assert r1['ram_warning'] is None

    # 2. iGPU-only (no NPU)
    r2 = recommend_placement(
        {'GPU.0': ptl['GPU.0'], 'CPU': ptl['CPU']}, ['GPU.0', 'CPU'], total_ram_mb=16384.0, hybrid_cpu=False,
    )
    assert r2['recommended_config']['devices'] == {
        'encoder': 'CPU', 'thinker': 'GPU.0', 'talker': 'GPU.0', 'flow': 'GPU.0', 'hift': 'CPU',
    }
    assert r2['ram_warning'] is not None

    # 3. CPU-only
    r3 = recommend_placement({'CPU': ptl['CPU']}, ['CPU'], total_ram_mb=32768.0, hybrid_cpu=False)
    assert all(v == 'CPU' for v in r3['recommended_config']['devices'].values())


def test_device_config_rejects_unexpanded_tilde(monkeypatch, tmp_path):
    import tempfile
    from runtime import device_config as dc

    for var in ('LOCALAPPDATA', 'USERPROFILE', 'HOME', 'LIVOICE_CACHE_DIR', 'LIVOICE_CONFIG_PATH'):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(os.path, 'expanduser', lambda p: '~' if p == '~' else p)
    monkeypatch.chdir(tmp_path)

    tmp_norm = os.path.normcase(os.path.abspath(tempfile.gettempdir()))
    cache_dir = dc.default_device_cache_dir('NPU')
    cfg_p = dc.config_path()

    assert cache_dir is not None
    assert os.path.normcase(os.path.abspath(cache_dir)).startswith(tmp_norm)
    assert os.path.normcase(os.path.abspath(cfg_p)).startswith(tmp_norm)
    assert not (tmp_path / '~').exists()


def test_extension_playback_worklet_no_sawtooth_modulation():
    import shutil
    import subprocess

    node = shutil.which('node')
    if not node:
        pytest.skip('node not installed')

    worklet_path = os.path.join(ROOT, 'extension', 'playback-worklet.js')
    script = r"""
const fs = require('fs');
const vm = require('vm');
const path = process.argv[1];
const code = fs.readFileSync(path, 'utf8');
let ProcCls = null;
const ctx = {
  sampleRate: 48000,
  AudioWorkletProcessor: class { constructor() { this.port = { onmessage: null, postMessage: () => {} }; } },
  registerProcessor: (_name, cls) => { ProcCls = cls; },
  Float32Array, Int16Array, Math, Number,
};
vm.runInNewContext(code, ctx, { filename: path });
const proc = new ProcCls({ processorOptions: { srcRate: 24000 } });

function makeSine(nSamples, freq, amp) {
  const i16 = new Int16Array(nSamples);
  for (let i = 0; i < nSamples; i++) {
    i16[i] = Math.round(Math.sin(2 * Math.PI * freq * i / 24000) * amp * 32767);
  }
  return i16.buffer;
}

// Feed 1.0 s 440 Hz sine wave (amp=0.8) and process 400 x 128-sample quanta
proc.port.onmessage({ data: { pcm: makeSine(24000, 440, 0.8) } });
const out = [];
for (let q = 0; q < 400; q++) {
  const ch0 = new Float32Array(128);
  const ch1 = new Float32Array(128);
  proc.process([], [[ch0, ch1]]);
  out.push(ch0);
}
if (proc.needFadeIn !== false) throw new Error('needFadeIn stayed true after steady playback!');

// Check steady-state RMS (samples 2400..24000) and quantum boundary jump
const flat = new Float32Array(400 * 128);
for (let q = 0; q < 400; q++) flat.set(out[q], q * 128);
let sumSq = 0;
let count = 0;
for (let i = 2400; i < 24000; i++) { sumSq += flat[i] * flat[i]; count++; }
const rms = Math.sqrt(sumSq / count);
const expectRms = 0.8 / Math.sqrt(2);
if (Math.abs(rms - expectRms) / expectRms > 0.03) {
  throw new Error(`RMS mismatch: got=${rms.toFixed(4)} expect=${expectRms.toFixed(4)}`);
}
let maxBndJump = 0;
for (let q = 20; q < 180; q++) {
  const j = Math.abs(out[q][0] - out[q - 1][127]);
  if (j > maxBndJump) maxBndJump = j;
}
if (maxBndJump >= 0.06) {
  throw new Error(`Quantum boundary jump too large (sawtooth?): ${maxBndJump.toFixed(4)}`);
}

// Underrun decay to 0 and clean recovery
for (let q = 0; q < 20; q++) {
  const ch0 = new Float32Array(128);
  proc.process([], [[ch0]]);
}
if (proc.primed !== false) throw new Error('Expected primed=false after underrun');
const silent = new Float32Array(128);
proc.process([], [[silent]]);
let maxSil = 0;
for (let i = 0; i < 128; i++) maxSil = Math.max(maxSil, Math.abs(silent[i]));
if (maxSil > 1e-6) throw new Error(`Expected silence after fade-out, got ${maxSil}`);

// Re-prime coalesces short fragments (< 0.25 s) before resuming playback
proc.port.onmessage({ data: { pcm: makeSine(4800, 440, 0.8) } });
for (let q = 0; q < 5; q++) {
  const ch0 = new Float32Array(128);
  proc.process([], [[ch0]]);
}
if (proc.primed !== false) throw new Error('Expected short fragment (0.2 s) to stay buffered!');
proc.port.onmessage({ data: { pcm: makeSine(3600, 440, 0.8) } });
for (let q = 0; q < 40; q++) {
  const ch0 = new Float32Array(128);
  proc.process([], [[ch0]]);
}
if (proc.primed !== true || proc.needFadeIn !== false) throw new Error('Recovery fade-in failed after 0.35 s!');
console.log(JSON.stringify({ ok: true, rms: Number(rms.toFixed(4)), maxBndJump: Number(maxBndJump.toFixed(4)) }));
"""
    p = subprocess.run([node, '-e', script, worklet_path], capture_output=True, text=True, timeout=30)
    assert p.returncode == 0, f'worklet DSP test failed:\n{p.stdout}\n{p.stderr}'
    res = json.loads(p.stdout.strip())
    assert res['ok'] is True


def test_write_docs_and_gui_autoload_default(tmp_path):
    import inspect
    from app.gui import LIVoiceDesktopApp
    from tools import build_mvp_package as bm

    bm._write_docs(str(tmp_path), 10, 1024)
    readme = (tmp_path / 'README.md').read_text(encoding='utf-8')
    assert f'v{bm.PKG_VERSION}' in readme
    assert '{npu_cache,gpu_cache,cpu_cache}' in readme
    assert inspect.signature(LIVoiceDesktopApp.__init__).parameters['auto_load'].default is True


def test_component_versions_in_sync():
    import re
    from runtime import device_config as dc
    from server import bridge
    from tools import build_mvp_package as bm

    manifest_path = os.path.join(ROOT, 'extension', 'manifest.json')
    manifest = json.loads(open(manifest_path, encoding='utf-8').read())
    ver = dc.APP_VERSION
    assert re.match(r'^\d+\.\d+\.\d+$', ver)
    assert bridge.VERSION == ver
    assert bm.PKG_VERSION == ver
    assert manifest['version'] == ver


def test_bridge_preload_and_loading_status():
    import asyncio
    import threading
    import time
    from aiohttp.test_utils import TestClient, TestServer
    from runtime.patch import MockLiveEngine
    from server.bridge import BridgeApp

    class _SlowMockEngine(MockLiveEngine):
        def __init__(self):
            super().__init__()
            self.gate = threading.Event()
            self.entered = threading.Event()

        def load(self, cfg=None):
            self._loading = True
            self._load_error = None
            self._load_stage = 'thinker'
            self._load_message = '正在编译 Thinker (NPU)…'
            self._stage_states = {
                'encoder': 'ready', 'thinker': 'loading',
                'talker': 'pending', 'flow': 'pending', 'hift': 'pending',
            }
            self.entered.set()
            self.gate.wait(timeout=5.0)
            super().load(cfg)

    async def _run():
        eng = _SlowMockEngine()
        br = BridgeApp(eng)
        async with TestClient(TestServer(br.make_aiohttp_app())) as cli:
            h0 = await (await cli.get('/health')).json()
            assert h0['ready'] is False and h0['loading'] is False
            assert set(h0['stage_states'].keys()) == {'encoder', 'thinker', 'talker', 'flow', 'hift'}

            r_load = await cli.post('/api/load')
            assert r_load.status == 200
            assert (await r_load.json())['started'] is True
            assert eng.entered.wait(timeout=2.0)

            h1 = await (await cli.get('/health')).json()
            assert h1['ready'] is False and h1['loading'] is True
            assert h1['load_stage'] == 'thinker'
            assert h1['stage_states']['encoder'] == 'ready'
            assert h1['stage_states']['thinker'] == 'loading'

            d1 = await (await cli.get('/api/devices')).json()
            assert d1['loading'] is True and d1['stage_states']['thinker'] == 'loading'

            r_cfg = await cli.post('/api/config', json={'chunk_ms': 1920})
            assert r_cfg.status == 409
            r_tune = await cli.post('/api/auto_tune')
            assert r_tune.status == 409

            eng.gate.set()
            for _ in range(50):
                h2 = await (await cli.get('/health')).json()
                if h2['ready'] and not h2['loading']:
                    break
                time.sleep(0.05)
            assert h2['ready'] is True and h2['loading'] is False
            assert all(v == 'ready' for v in h2['stage_states'].values())

    asyncio.run(_run())


def test_bridge_auto_tune_mock_endpoint():
    import asyncio
    from aiohttp.test_utils import TestClient, TestServer
    from runtime.patch import MockLiveEngine
    from server.bridge import BridgeApp

    async def _run():
        eng = MockLiveEngine()
        eng.load()
        br = BridgeApp(eng)
        async with TestClient(TestServer(br.make_aiohttp_app())) as cli:
            resp = await cli.post('/api/auto_tune')
            assert resp.status == 200
            data = await resp.json()
            assert data['ok'] is True
            assert 'recommended_config' in data
            assert data['recommended_config']['devices']['flow'] != 'NPU'
            assert data['recommended_config']['devices']['hift'] != 'NPU'

    asyncio.run(_run())


def test_stereo_channel_isolation_and_live_vad_gate():
    import sys
    from app.audio_io import WinMMPCMPlayer, _decode_wasapi_buffer
    from runtime import device_config as dc
    from runtime.patch import _LiveSilenceGate, _is_hallucinated_greeting

    tp_dir = os.path.join(ROOT, 'third_party', 'LIVoice-Simul')
    if tp_dir not in sys.path and os.path.isdir(tp_dir):
        sys.path.insert(0, tp_dir)

    # 1. device_config defaults & validation
    d = dc.default_config(['CPU'])
    assert d['audio_channel_mode'] == 'orig_left'
    resolved, warns = dc.validate_config({'audio_channel_mode': 'bad_mode'}, available_ids=['CPU'])
    assert resolved['audio_channel_mode'] == 'orig_left'
    assert any('audio_channel_mode' in w for w in warns)

    # 2. WASAPI stereo capture isolation (16-bit PCM and 32-bit float)
    stereo_i16 = np.array([[16384, -8192], [8192, -16384]], dtype='<i2').tobytes()
    np.testing.assert_allclose(_decode_wasapi_buffer(stereo_i16, 2, 16, False, 'left'), [0.5, 0.25], atol=1e-4)
    np.testing.assert_allclose(_decode_wasapi_buffer(stereo_i16, 2, 16, False, 'right'), [-0.25, -0.5], atol=1e-4)
    np.testing.assert_allclose(_decode_wasapi_buffer(stereo_i16, 2, 16, False, 'mix'), [0.125, -0.125], atol=1e-4)

    stereo_f32 = np.array([[0.8, -0.2], [0.4, 0.0]], dtype='<f4').tobytes()
    np.testing.assert_allclose(_decode_wasapi_buffer(stereo_f32, 2, 32, True, 'left'), [0.8, 0.4], atol=1e-5)
    np.testing.assert_allclose(_decode_wasapi_buffer(stereo_f32, 2, 32, True, 'right'), [-0.2, 0.0], atol=1e-5)

    # 3. WinMM stereo output packing (right / left / both)
    mono = np.array([0.5, -0.5], dtype=np.float32)
    r_arr = np.frombuffer(WinMMPCMPlayer._pack_stereo_pcm16(mono, 'right'), dtype='<i2').reshape(-1, 2)
    assert np.all(r_arr[:, 0] == 0) and r_arr[0, 1] > 16000 and r_arr[1, 1] < -16000
    l_arr = np.frombuffer(WinMMPCMPlayer._pack_stereo_pcm16(mono, 'left'), dtype='<i2').reshape(-1, 2)
    assert np.all(l_arr[:, 1] == 0) and l_arr[0, 0] > 16000 and l_arr[1, 0] < -16000
    b_arr = np.frombuffer(WinMMPCMPlayer._pack_stereo_pcm16(mono, 'both'), dtype='<i2').reshape(-1, 2)
    assert np.array_equal(b_arr[:, 0], b_arr[:, 1])

    # 4. _LiveSilenceGate: rejects BGM (0.05-0.18), opens at 0.8, no reset at 3.5s, resets at 6.0s
    class _FakeDetector:
        def __init__(self):
            self.cur_score = 0.0
            self.resets = 0

        def reset(self):
            self.resets += 1

        def score(self, _frame):
            return self.cur_score

    det = _FakeDetector()
    gate = _LiveSilenceGate(det)
    # 50 frames (1.6 s) of BGM-level scores (0.18 < 0.25) -> never opens
    det.cur_score = 0.18
    assert list(gate.push(np.zeros(512 * 50, dtype=np.float32))) == []
    assert gate.active is False

    # 2 frames at 0.8 -> opens gate, records last_chunk_max_score == 0.8
    det.cur_score = 0.8
    out1 = list(gate.push(np.zeros(512 * 2, dtype=np.float32)))
    assert len(out1) == 1 and out1[0] is not None
    assert gate.active is True and gate.last_chunk_max_score == pytest.approx(0.8)

    # 3.5 s silence (110 * 512 = 56320 samples < 96000) -> does NOT reset
    det.cur_score = 0.0
    out2 = list(gate.push(np.zeros(512 * 110, dtype=np.float32)))
    assert all(ch is not None for ch in out2)
    assert gate.active is True

    # Remaining ~2.5 s+ silence -> crosses 6.0 s boundary and emits None reset
    out3 = list(gate.push(np.zeros(512 * 90, dtype=np.float32)))
    assert any(ch is None for ch in out3)
    assert gate.active is False

    # 5. Greeting hallucination guard helper
    assert _is_hallucinated_greeting('Hello, everyone.') is True
    assert _is_hallucinated_greeting('Hello everyone!') is True
    assert _is_hallucinated_greeting('大家好！') is True
    assert _is_hallucinated_greeting('Hello everyone, today we discuss Intel 18A.') is False
    assert _is_hallucinated_greeting('The engineering roadmap covers three items.') is False


def test_extension_capture_worklet_channel_isolation():
    import shutil
    import subprocess

    node = shutil.which('node')
    if not node:
        pytest.skip('node not installed')

    worklet_path = os.path.join(ROOT, 'extension', 'capture-worklet.js')
    script = r"""
const fs = require('fs');
const vm = require('vm');
const path = process.argv[1];
const code = fs.readFileSync(path, 'utf8');
let ProcCls = null;
const ctx = {
  sampleRate: 48000,
  AudioWorkletProcessor: class { constructor() { this.port = { onmessage: null, postMessage: () => {} }; } },
  registerProcessor: (_name, cls) => { ProcCls = cls; },
  Float32Array, Int16Array, Math, Number,
};
vm.runInNewContext(code, ctx, { filename: path });
const proc = new ProcCls({ processorOptions: { targetRate: 16000, inputRate: 48000, frameMs: 40, captureChannel: 'left' } });
let emitted = [];
proc.port.postMessage = (msg) => {
  if (msg && msg.pcm) emitted.push(new Int16Array(msg.pcm));
};

let phase = 0;
function feed(nQuanta, fn0, fn1) {
  for (let q = 0; q < nQuanta; q++) {
    const ch0 = new Float32Array(128);
    const ch1 = new Float32Array(128);
    for (let i = 0; i < 128; i++) {
      ch0[i] = fn0(phase);
      ch1[i] = fn1(phase);
      phase += 1;
    }
    proc.process([[ch0, ch1]]);
  }
}

function peakOf(chunks) {
  let p = 0;
  for (const arr of chunks) {
    for (let i = 0; i < arr.length; i++) {
      const a = Math.abs(arr[i]);
      if (a > p) p = a;
    }
  }
  return p;
}

// 1. captureChannel='left': ch0=0.0, ch1=0.8 sine -> peak must be 0
emitted = [];
feed(40, () => 0.0, (n) => 0.8 * Math.sin(2 * Math.PI * 440 * n / 48000));
if (emitted.length === 0) throw new Error('expected captured PCM frames in left mode');
const peakLeft = peakOf(emitted);
if (peakLeft !== 0) throw new Error(`right-channel leaked into left capture: peak=${peakLeft}`);

// 2. Switch live to 'right': same input -> peak must be > 15000
proc.port.onmessage({ data: { cmd: 'channel', channel: 'right' } });
feed(20, () => 0.0, (n) => 0.8 * Math.sin(2 * Math.PI * 440 * n / 48000));
emitted = [];
feed(40, () => 0.0, (n) => 0.8 * Math.sin(2 * Math.PI * 440 * n / 48000));
const peakRight = peakOf(emitted);
if (peakRight <= 15000) throw new Error(`expected strong signal in right mode, got peak=${peakRight}`);

// 3. Switch live to 'mix': ch0=0.4 DC, ch1=0.0 -> mixed ≈ 0.2 -> ~6553
proc.port.onmessage({ data: { cmd: 'channel', channel: 'mix' } });
feed(20, () => 0.4, () => 0.0);
emitted = [];
feed(40, () => 0.4, () => 0.0);
const peakMix = peakOf(emitted);
if (peakMix < 6200 || peakMix > 6900) throw new Error(`unexpected mix level: peak=${peakMix}`);

console.log(JSON.stringify({ ok: true, peakLeft, peakRight, peakMix }));
"""
    p = subprocess.run([node, '-e', script, worklet_path], capture_output=True, text=True, timeout=30)
    assert p.returncode == 0, f'capture worklet test failed:\n{p.stdout}\n{p.stderr}'
    res = json.loads(p.stdout.strip())
    assert res['ok'] is True


def test_hift_context_cap_and_pipeline_pause_fixes():
    from app.audio_io import WinMMPCMPlayer

    # 1. Desktop jitter-buffer defaults tuned for low-latency recovery & bounded cap
    pl = WinMMPCMPlayer(sample_rate=24000)
    assert pl.prebuffer_ms == 450
    assert pl.recover_samples == int(round(24000 * 0.25))
    assert pl.fade_samples == int(round(24000 * 0.015))
    assert pl.max_buffer_samples == 24000 * 8

    # 2. Runtime pipeline settings verified in runtime/patch.py
    patch_src = open(os.path.join(ROOT, 'runtime', 'patch.py'), encoding='utf-8').read()
    assert 'self.STREAM_TOKEN_MAX_HOP_LEN = SI.STREAM_TOKEN_MAX_HOP_LEN' in patch_src
    assert 'reference_refresh_sec=15.0' in patch_src
    assert 'max_text_tokens=64' in patch_src
    assert 'max_speech_tokens=300' in patch_src
    assert 'for tb in (200, 400, 600):' in patch_src
    assert 'for tb in (256, 384):' in patch_src
    assert 'raw_hift.context_frames = 100' in patch_src
    assert 'min(int(raw_hift.capacity_frames), 3100)' in patch_src

    # 3. Verify _OVHostSI keeps upstream STREAM_TOKEN_MAX_HOP_LEN = 100 (avoids doubling Flow T600 calls)
    from types import SimpleNamespace
    import torch
    from runtime import patch as rp

    class _FakeTalker:
        pass

    cfg = SimpleNamespace()
    w = torch.zeros(4, 4)
    si = rp._OVHostSI(cfg, w, w, _FakeTalker(), SimpleNamespace(), SimpleNamespace())
    assert si.STREAM_TOKEN_MAX_HOP_LEN == 100


def test_ws_pump_backlog_cap_and_no_unnecessary_recompile():
    import time
    from server.bridge import IN_RATE, _WSSessionPump

    class _SlowSession:
        def __init__(self, delay_s):
            self.delay_s = delay_s
            self.samples = 0

        def push_pcm(self, arr):
            self.samples += int(arr.size)
            time.sleep(self.delay_s)

    # 1. Live realtime mode caps stale input backlog (drops oldest chunks)
    s_live = _SlowSession(0.08)
    pump_live = _WSSessionPump(s_live, realtime=True, max_backlog_sec=2.0)
    chunk = np.zeros(IN_RATE // 2, dtype=np.float32)  # 0.5 s chunks
    for _ in range(16):  # 8.0 s pushed rapidly
        pump_live.push(chunk)
    pump_live.stop(drain=True)
    assert pump_live.dropped_samples > 0
    assert s_live.samples <= int(IN_RATE * 4.5)

    # 2. Non-realtime file mode preserves every single sample (lossless)
    s_file = _SlowSession(0.01)
    pump_file = _WSSessionPump(s_file, realtime=False, max_backlog_sec=2.0)
    for _ in range(8):  # 4.0 s
        pump_file.push(chunk)
    pump_file.stop(drain=True)
    assert pump_file.dropped_samples == 0
    assert s_file.samples == 8 * chunk.size

    # 3. Verify no-op reconfigure (force=False), queue tightening, and wsReady gates
    patch_src = open(os.path.join(ROOT, 'runtime', 'patch.py'), encoding='utf-8').read()
    assert 'self.load(new_cfg, force=False)' in patch_src
    assert 'self._compiled_ccfgs.get(stage) == ccfgs[stage]' in patch_src
    assert "self._thinker_q: 'queue.Queue' = queue.Queue(maxsize=1)" in patch_src
    assert "self._speech_q: 'queue.Queue' = queue.Queue(maxsize=1)" in patch_src
    assert 'max_pending=2' in patch_src

    off_js = open(os.path.join(ROOT, 'extension', 'offscreen.js'), encoding='utf-8').read()
    cap_js = open(os.path.join(ROOT, 'extension', 'capture-tab.js'), encoding='utf-8').read()
    assert 'if (!wsReady || !ws' in off_js
    assert 'if (wsReady && ev.data && ev.data.pcm)' in cap_js


def test_4stage_encoder_thinker_pipeline_and_playback_catchup():
    import queue
    import shutil
    import subprocess
    import threading
    import types
    import torch
    from app.audio_io import WinMMPCMPlayer
    from runtime.patch import LiveMetrics, OVStreamHandle

    # A. 4-stage Encoder/Thinker decoupling: precomputed feats skip re-encoding in Stage 1,
    # silence reset propagates cleanly, and close() joins both worker threads without hanging.
    encode_calls = []
    injected = []
    resets = []

    class _FakeModel:
        def __init__(self):
            self.thinker = types.SimpleNamespace(
                embed_tokens=lambda ids: torch.zeros(1, ids.shape[1], 4, dtype=torch.float32)
            )

        def encode_audio_chunk(self, mel, cache=None):
            encode_calls.append(tuple(mel.shape))
            return torch.ones(1, 2, 4, dtype=torch.float32), cache

        def inject_audio_features(self, pad_ids, embeds, feats_list):
            injected.append(tuple(feats_list[0].shape))
            return embeds + feats_list[0].unsqueeze(0)

    class _FakeSession:
        def __init__(self, model):
            self.model = model
            self.device = 'cpu'
            self.dtype = torch.float32
            self.vcache = None
            self.chunk_id = 10
            self.audio_pad_id = 11
            self.src_end_id = 12
            self.src_done = False
            self.stop = None
            self.embeds = []
            self.pending_source = np.empty(0, dtype=np.float32)
            self.mel_pending = torch.zeros(128, 0)
            self.heard_frames = 0
            self._awaiting_speech = True
            self.wave = types.SimpleNamespace(hop_length=160)
            self.reference = types.SimpleNamespace(consumed=0, advance=lambda _s: None)

        def _tok_emb(self, tid):
            return torch.full((1, 1, 4), float(tid), dtype=torch.float32)

        def _step(self, mel_chunk, is_last=False, emit=None):
            self._feed_source_step(mel_chunk, is_last)

        def reset_after_silence(self):
            resets.append(True)

        def _observe_caches(self):
            pass

        def _both_full(self):
            return False

        def close(self):
            pass

    h = object.__new__(OVStreamHandle)
    h._abort = threading.Event()
    h._push_lock = threading.Lock()
    h._pcm_lock = threading.Lock()
    h._closed = False
    h._thinker_q = queue.Queue(maxsize=1)
    h._thinker_err = None
    h._speech_q = queue.Queue(maxsize=1)
    h._speech_thread = None
    h._speech_err = None
    h._ka_bg = None
    h._async_hift = None
    h._text_history = []
    h.silence_resets = 0
    h._just_reset_silence = False
    h._cur_chunk_vad_max = 1.0
    h._fade_pos = 0
    h._session_t0 = 0.0
    h._chunk_idx = 0
    h.chunk_log = []
    h.text_events = []
    h.on_metrics = None
    h.on_pcm = None
    h._handle_pcm_cb = None
    h._precomputed_feats = None
    h.metrics = LiveMetrics()
    fake_model = _FakeModel()
    h.engine = types.SimpleNamespace(_model=fake_model, _ov_encoder=None, _ov_hift=None, _log=lambda *a: None)
    h.session = _FakeSession(fake_model)
    h.session._feed_source_step = h._pipelined_feed_source_step
    h._thinker_thread = threading.Thread(target=h._thinker_worker_loop, daemon=True)
    h._thinker_thread.start()

    pre_feats = torch.full((1, 2, 4), 7.0, dtype=torch.float32)
    assert h._put_thinker(('chunk', np.zeros(320, dtype=np.float32), torch.zeros(128, 16), pre_feats, 120.0, 2.56, 0.9))
    assert h._put_thinker(('silence_reset',))
    h._drain_thinker(timeout=5.0)
    assert encode_calls == []
    assert injected == [(2, 4)]
    assert resets == [True]
    assert h.metrics.encoder_ms == 120.0
    h.close()
    assert h._closed is True
    assert h._thinker_thread is None

    # B. WinMMPCMPlayer adaptive catch-up, silence pause compression, and 8 s cap
    pl = WinMMPCMPlayer(sample_rate=24000, catchup=True)
    pl._running = True
    t = np.arange(24000, dtype=np.float32) / 24000.0
    sine_1s = (0.5 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)

    # buf <= 2.0 s plays at 1.00x
    pl.write(sine_1s)
    pl.write(sine_1s[:12000])
    for _ in range(10):
        pl._pop_frame(960)
    assert pl.playback_rate == 1.0

    # Push 4.5 s voiced -> rate ramps above 1.0x and stays <= 1.18x
    for _ in range(4):
        pl.write(sine_1s)
    pl.write(sine_1s[:12000])
    before_voiced = pl.buffered_ms
    for _ in range(10):
        pl._pop_frame(960)
    after_voiced = pl.buffered_ms
    assert 1.02 < pl.playback_rate <= 1.18
    assert (before_voiced - after_voiced) > 400.0  # consumed faster than 10 x 40 ms = 400 ms

    # Silence pause compression drains ~2x faster when buf > 2.5 s
    pl_sil = WinMMPCMPlayer(sample_rate=24000, catchup=True)
    pl_sil._running = True
    for _ in range(4):
        pl_sil.write(np.zeros(24000, dtype=np.float32))
    before_sil = pl_sil.buffered_ms
    for _ in range(10):
        pl_sil._pop_frame(960)
    after_sil = pl_sil.buffered_ms
    assert (before_sil - after_sil) >= 750.0

    # Hard cap at 8.0 s in live catch-up mode
    pl_cap = WinMMPCMPlayer(sample_rate=24000, catchup=True)
    pl_cap._running = True
    for _ in range(12):
        pl_cap.write(sine_1s)
    assert pl_cap.buffered_ms <= 8000.5
    assert pl_cap.dropped_samples > 0

    # Non-realtime (catchup=False): exact 1.0x and allows up to 30 s without dropping
    pl_nr = WinMMPCMPlayer(sample_rate=24000, catchup=False)
    pl_nr._running = True
    for _ in range(12):
        pl_nr.write(sine_1s)
    assert pl_nr.dropped_samples == 0
    assert pl_nr.buffered_ms >= 11999.0
    for _ in range(10):
        pl_nr._pop_frame(960)
    assert pl_nr.playback_rate == 1.0

    # C. Node.js VM test of extension/playback-worklet.js adaptive catch-up, pause compression & 8s cap
    node = shutil.which('node')
    if not node:
        pytest.skip('node not installed')
    worklet_path = os.path.join(ROOT, 'extension', 'playback-worklet.js')
    script = r"""
const fs = require('fs');
const vm = require('vm');
const path = process.argv[1];
const code = fs.readFileSync(path, 'utf8');
let ProcCls = null;
const ctx = {
  sampleRate: 48000,
  AudioWorkletProcessor: class { constructor() { this.port = { onmessage: null, postMessage: () => {} }; } },
  registerProcessor: (_name, cls) => { ProcCls = cls; },
  Float32Array, Int16Array, Math, Number,
};
vm.runInNewContext(code, ctx, { filename: path });

function makeSine(nSamples, amp) {
  const i16 = new Int16Array(nSamples);
  for (let i = 0; i < nSamples; i++) {
    i16[i] = Math.round(Math.sin(2 * Math.PI * 440 * i / 24000) * amp * 32767);
  }
  return i16.buffer;
}
function makeSilence(nSamples) {
  return new Int16Array(nSamples).buffer;
}

// 1. buf <= 2.0 s stays at 1.00x
const stats = [];
const p1 = new ProcCls({ processorOptions: { srcRate: 24000, realtime: true, catchup: true } });
p1.port.postMessage = (m) => { if (m && m.event === 'stats') stats.push(m); };
p1.port.onmessage({ data: { pcm: makeSine(24000 * 1.5, 0.5) } });
for (let q = 0; q < 100; q++) p1.process([], [[new Float32Array(128)]]);
if (p1.curRate !== 1.0) throw new Error(`Expected 1.0x for <=2s buf, got ${p1.curRate}`);

// 2. Push 6.0 s voiced -> accelerates > 1.05x and emits stats
p1.port.onmessage({ data: { pcm: makeSine(24000 * 6, 0.5) } });
const beforeAvail = p1.avail;
for (let q = 0; q < 400; q++) p1.process([], [[new Float32Array(128)]]);
const afterAvail = p1.avail;
if (p1.curRate <= 1.05) throw new Error(`Expected catch-up rate > 1.05x, got ${p1.curRate}`);
const consumedSrcSec = (beforeAvail - afterAvail) / 24000;
const wallSec = (400 * 128) / 48000;
if (consumedSrcSec <= wallSec * 1.04) throw new Error(`Expected faster drain: consumed=${consumedSrcSec} wall=${wallSec}`);
if (stats.length === 0) throw new Error('Expected periodic stats messages');

// 3. Silence pause compression (2.0x when buf > 2.5 s)
const p2 = new ProcCls({ processorOptions: { srcRate: 24000, realtime: true, catchup: true } });
p2.port.onmessage({ data: { pcm: makeSilence(24000 * 4) } });
const silBefore = p2.avail;
for (let q = 0; q < 188; q++) p2.process([], [[new Float32Array(128)]]); // ~0.50 s wall
const silConsumedSec = (silBefore - p2.avail) / 24000;
if (silConsumedSec < 0.9) throw new Error(`Expected ~2x silence compression, consumed=${silConsumedSec.toFixed(3)}s`);

// 4. Hard 8.0 s cap in live mode
const p3 = new ProcCls({ processorOptions: { srcRate: 24000, realtime: true, catchup: true } });
p3.port.onmessage({ data: { pcm: makeSine(24000 * 12, 0.5) } });
if (p3.avail !== 24000 * 8) throw new Error(`Expected 8s cap (${24000*8}), got ${p3.avail}`);
if (p3.droppedSamples !== 24000 * 4) throw new Error(`Expected 4s dropped, got ${p3.droppedSamples}`);

console.log(JSON.stringify({ ok: true, rate: Number(p1.curRate.toFixed(3)), silConsumedSec: Number(silConsumedSec.toFixed(3)), statsCount: stats.length }));
"""
    p = subprocess.run([node, '-e', script, worklet_path], capture_output=True, text=True, timeout=30)
    assert p.returncode == 0, f'playback-worklet catchup test failed:\n{p.stdout}\n{p.stderr}'
    res = json.loads(p.stdout.strip())
    assert res['ok'] is True


def test_noise_burst_and_repeated_piece_guards():
    from runtime.patch import is_noise_burst, is_repeated_piece

    rng = np.random.default_rng(0)
    static = np.clip(rng.standard_normal(24000) * 0.5, -0.99, 0.99).astype(np.float32)
    t = np.arange(24000, dtype=np.float32) / 24000.0
    speech = (0.15 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    assert is_noise_burst(static) is True
    assert is_noise_burst(speech) is False
    assert is_noise_burst(np.zeros(24000, dtype=np.float32)) is False

    assert is_repeated_piece('今天的议程有三个主题', ['今天的议程有三个主题']) is True
    assert is_repeated_piece('Welcome to our Q3 review.', ['welcometoourq3review']) is True
    assert is_repeated_piece('谢谢', ['谢谢']) is False
    assert is_repeated_piece('abcdefabcdef', []) is True
    assert is_repeated_piece('我们要谈三个议题', ['今天的议程有三个主题']) is False
