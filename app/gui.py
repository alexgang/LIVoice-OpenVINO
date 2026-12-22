"""LIVoice-Simul Desktop GUI (Tkinter) — OpenVINO heterogeneous edition.

Features modeled after LiveCaption + EXT:
- 5-module per-stage inference device dropdowns (encoder / thinker / talker / flow / hift)
  populated dynamically from `ov.Core().available_devices`
- Hardware presets (Panther Lake optimal / iGPU+CPU / CPU-only) + live validation banner
- Core-type isolation selectors (Encoder ECORE_ONLY / HiFT PCORE_ONLY), async HiFT,
  NPU Turbo, GPU high priority, chunk size (2560/1920), Flow context, Keepalive ms
- Audio sources: Microphone (WinMM zero-dep), local WAV/FLAC file, WASAPI loopback hint
- Real-time speaker playback (WinMM 24 kHz PCM) with volume slider + optional WAV save
- Built-in toggle for Browser Extension WebSocket Bridge (shares the loaded engine)
- Live scrolling translated captions, floating always-on-top subtitle window, telemetry bar
- `--mock` mode for instant zero-weight UI & bridge verification
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import sys
import threading
import time
import traceback
import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, ttk
from typing import Optional

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.audio_io import (  # noqa: E402
    WasapiLoopbackCapture,
    WavFileStreamer,
    WinMMMicCapture,
    WinMMPCMPlayer,
    has_wasapi_loopback,
    list_input_devices,
)
from runtime.device_config import (  # noqa: E402
    CHUNK_OPTIONS,
    CORE_TYPES,
    CUSTOM_PRESET_KEY,
    CUSTOM_PRESET_LABEL,
    DIRECTIONS,
    DIRECTION_LABELS,
    PRESETS,
    STAGES,
    STAGE_LABELS,
    apply_preset,
    load_config,
    probe_devices,
    save_config,
    validate_config,
)


def _gui_log_path() -> str:
    base = os.environ.get('LOCALAPPDATA') or os.path.expanduser('~')
    if base:
        return os.path.join(base, 'LIVoiceOV', 'gui.log')
    return os.path.join(ROOT, 'gui.log')


def _write_gui_log(text: str) -> str:
    path = _gui_log_path()
    try:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, 'a', encoding='utf-8') as f:
            f.write(f'[{time.strftime("%Y-%m-%d %H:%M:%S")}] {text.rstrip()}\n\n')
    except Exception:                                       # noqa: BLE001
        pass
    return path


def _format_dev_label(dev: dict) -> str:
    if dev.get('label'):
        return str(dev['label'])
    did = dev['id']
    name = dev.get('name') or did
    return f'{did} — {name}' if name != did else did


class FloatingCaptionWindow:
    """Always-on-top translucent subtitle overlay window."""

    def __init__(self, master: tk.Misc, on_close):
        self.win = tk.Toplevel(master)
        self.win.title('LIVoice 悬浮字幕')
        self.win.attributes('-topmost', True)
        try:
            self.win.attributes('-alpha', 0.88)
        except Exception:                                   # noqa: BLE001
            pass
        self.win.configure(bg='#111827')
        self.win.geometry('760x110+260+720')
        self.win.protocol('WM_DELETE_WINDOW', on_close)
        self.label = tk.Label(
            self.win,
            text='等待同传译文…',
            bg='#111827',
            fg='#F9FAFB',
            font=('Microsoft YaHei UI', 18, 'bold'),
            wraplength=730,
            justify='left',
            anchor='w',
            padx=14,
            pady=12,
        )
        self.label.pack(fill='both', expand=True)

    def set_text(self, text: str):
        tail = text[-140:] if len(text) > 140 else text
        self.label.configure(text=tail or '等待同传译文…')

    def set_font_size(self, size: int):
        self.label.configure(font=('Microsoft YaHei UI', int(size), 'bold'))

    def destroy(self):
        try:
            self.win.destroy()
        except Exception:                                   # noqa: BLE001
            pass


class LIVoiceDesktopApp:
    def __init__(self, root: tk.Tk, *, mock: bool = False, start_bridge: bool = False, port: int = 8765):
        self.root = root
        self.root.title('LIVoice-Simul 同传桌面端 — OpenVINO 异构版')
        self.root.geometry('980x760')
        self.root.minsize(880, 680)

        self.port = int(port)
        self.avail_devices = probe_devices()
        self.avail_ids = [d['id'] for d in self.avail_devices]
        self.dev_labels = [_format_dev_label(d) for d in self.avail_devices]
        self.dev_id_to_label = {d['id']: _format_dev_label(d) for d in self.avail_devices}
        self.dev_label_to_id = {_format_dev_label(d): d['id'] for d in self.avail_devices}

        self.cfg, self.warnings = load_config(available_ids=self.avail_ids)
        self.engine = None
        self.session = None
        self.source_runner = None
        self.player: Optional[WinMMPCMPlayer] = None
        self.bridge_srv = None
        self.floating: Optional[FloatingCaptionWindow] = None
        self._ui_q: 'queue.Queue[tuple]' = queue.Queue()
        self._caption_buf = ''
        self._running = False
        self._stopping = False
        self._stop_thread: Optional[threading.Thread] = None
        self._audio_in_q: Optional['queue.Queue'] = None
        self._infer_thread: Optional[threading.Thread] = None
        self._draining_player: Optional[WinMMPCMPlayer] = None
        self._busy_loading = False
        self._suppress_trace = False

        self.mock_var = tk.BooleanVar(value=bool(mock))
        self.preset_var = tk.StringVar(value=self._preset_label(self.cfg.get('preset', 'panther_lake_optimal')))
        self.stage_vars = {s: tk.StringVar(value=self.dev_id_to_label.get(self.cfg['devices'][s], self.dev_labels[0]))
                           for s in STAGES}
        self.enc_core_var = tk.StringVar(value=self.cfg.get('encoder_core_type', 'ECORE_ONLY'))
        self.hift_core_var = tk.StringVar(value=self.cfg.get('hift_core_type', 'PCORE_ONLY'))
        self.hift_async_var = tk.BooleanVar(value=bool(self.cfg.get('hift_async', True)))
        self.turbo_var = tk.BooleanVar(value=bool(self.cfg.get('thinker_turbo', True)))
        self.gpu_hi_var = tk.BooleanVar(value=bool(self.cfg.get('gpu_high_priority', True)))
        self.chunk_var = tk.IntVar(value=int(self.cfg.get('chunk_ms', 2560)))
        self.flow_ctx_var = tk.StringVar(value=str(self.cfg.get('flow_context_sec', 7.4)))
        self.ka_var = tk.StringVar(value=str(int(float(self.cfg.get('gpu_keepalive_ms', 0)))))
        self.torch_thr_var = tk.StringVar(value=str(int(self.cfg.get('torch_threads', 2))))
        self.dir_labels = [DIRECTION_LABELS.get(d, d) for d in DIRECTIONS]
        self.dir_code_to_label = {d: DIRECTION_LABELS.get(d, d) for d in DIRECTIONS}
        self.dir_label_to_code = {DIRECTION_LABELS.get(d, d): d for d in DIRECTIONS}
        self.dir_var = tk.StringVar(
            value=self.dir_code_to_label.get(self.cfg.get('direction', 'en2zh'), self.dir_labels[0])
        )
        self.spk_var = tk.BooleanVar(value=bool(self.cfg.get('speaker_follow', True)))

        self.input_devs = list_input_devices()
        self.src_mode_var = tk.StringVar(value='mic')
        self.mic_var = tk.StringVar(value=self.input_devs[0]['name'])
        self.wav_path_var = tk.StringVar(value='')
        self.realtime_var = tk.BooleanVar(value=True)
        self.play_audio_var = tk.BooleanVar(value=True)
        self.save_wav_var = tk.BooleanVar(value=False)
        self.volume_var = tk.DoubleVar(value=1.0)
        self.font_size_var = tk.IntVar(value=14)
        self.float_var = tk.BooleanVar(value=False)
        self.lan_var = tk.BooleanVar(value=False)
        self.bridge_var = tk.BooleanVar(value=False)

        self.status_var = tk.StringVar(value='引擎未加载')
        self.warn_var = tk.StringVar(value='')
        self.bridge_status_var = tk.StringVar(value='桥接：未启动')
        self.telemetry_var = tk.StringVar(value='Enc: —  |  Thinker: —  |  Speech: —  |  HiFT: —  |  可用内存: —')

        self._build_ui()
        self._bind_config_traces()
        self._refresh_warnings()
        self.root.after(80, self._poll_ui_queue)
        self.root.protocol('WM_DELETE_WINDOW', self.on_close)

        if mock:
            self._init_engine_async(auto_start_bridge=start_bridge)
        elif start_bridge:
            self.root.after(200, self._toggle_bridge_on)

    def _preset_label(self, key: str) -> str:
        if key == CUSTOM_PRESET_KEY:
            return CUSTOM_PRESET_LABEL
        return PRESETS.get(key, PRESETS['panther_lake_optimal'])['label']

    def _preset_key_from_label(self, label: str) -> Optional[str]:
        if label == CUSTOM_PRESET_LABEL:
            return CUSTOM_PRESET_KEY
        for k, v in PRESETS.items():
            if v['label'] == label:
                return k
        return None

    # ------------------------------------------------------------------ UI layout
    def _build_ui(self):
        pad = {'padx': 8, 'pady': 4}

        # Row 1: Engine & preset bar
        top = ttk.LabelFrame(self.root, text='引擎与硬件预设', padding=8)
        top.pack(fill='x', **pad)
        ttk.Label(top, text='硬件预设:').pack(side='left')
        preset_cb = ttk.Combobox(
            top,
            textvariable=self.preset_var,
            values=[v['label'] for v in PRESETS.values()] + [CUSTOM_PRESET_LABEL],
            state='readonly',
            width=28,
        )
        preset_cb.pack(side='left', padx=(4, 12))
        preset_cb.bind('<<ComboboxSelected>>', self._on_preset_selected)

        ttk.Checkbutton(top, text='Mock 演示模式 (免模型权重)', variable=self.mock_var).pack(side='left', padx=6)
        self.load_btn = ttk.Button(top, text='加载 / 重载引擎', command=self._init_engine_async)
        self.load_btn.pack(side='left', padx=8)
        ttk.Label(top, textvariable=self.status_var, foreground='#0369A1', font=('Microsoft YaHei UI', 9, 'bold')).pack(side='right', padx=6)

        # Row 2: 5-module device config panel
        dev_box = ttk.LabelFrame(self.root, text='5 模块推理设备配置 — 每个模块均可独立选择 NPU / iGPU / CPU', padding=8)
        dev_box.pack(fill='x', **pad)

        grid_f = ttk.Frame(dev_box)
        grid_f.pack(fill='x')
        for r, stage in enumerate(STAGES):
            ttk.Label(grid_f, text=STAGE_LABELS[stage], width=22).grid(row=r, column=0, sticky='w', pady=2)
            cb = ttk.Combobox(grid_f, textvariable=self.stage_vars[stage], values=self.dev_labels,
                              state='readonly', width=34)
            cb.grid(row=r, column=1, sticky='w', padx=(4, 14), pady=2)
            if stage == 'encoder':
                ttk.Label(grid_f, text='CPU 核类型:').grid(row=r, column=2, sticky='e')
                ttk.Combobox(grid_f, textvariable=self.enc_core_var, values=list(CORE_TYPES),
                             state='readonly', width=13).grid(row=r, column=3, sticky='w', padx=4)
            elif stage == 'thinker':
                ttk.Checkbutton(grid_f, text='NPU Turbo', variable=self.turbo_var).grid(row=r, column=2, columnspan=2, sticky='w', padx=4)
            elif stage == 'talker':
                ttk.Checkbutton(grid_f, text='GPU 高优先级', variable=self.gpu_hi_var).grid(row=r, column=2, columnspan=2, sticky='w', padx=4)
            elif stage == 'flow':
                ttk.Label(grid_f, text='Flow 上下文(s):').grid(row=r, column=2, sticky='e')
                ttk.Entry(grid_f, textvariable=self.flow_ctx_var, width=8).grid(row=r, column=3, sticky='w', padx=4)
            elif stage == 'hift':
                ttk.Label(grid_f, text='CPU 核类型:').grid(row=r, column=2, sticky='e')
                ttk.Combobox(grid_f, textvariable=self.hift_core_var, values=list(CORE_TYPES),
                             state='readonly', width=13).grid(row=r, column=3, sticky='w', padx=4)
                ttk.Checkbutton(grid_f, text='异步 HiFT', variable=self.hift_async_var).grid(row=r, column=4, sticky='w', padx=8)

        opts_f = ttk.Frame(dev_box)
        opts_f.pack(fill='x', pady=(6, 0))
        ttk.Label(opts_f, text='Chunk (ms):').pack(side='left')
        ttk.Combobox(opts_f, textvariable=self.chunk_var, values=list(CHUNK_OPTIONS),
                     state='readonly', width=7).pack(side='left', padx=(4, 12))
        ttk.Label(opts_f, text='Torch 线程:').pack(side='left')
        ttk.Entry(opts_f, textvariable=self.torch_thr_var, width=4).pack(side='left', padx=(4, 12))
        ttk.Label(opts_f, text='GPU Keepalive (ms):').pack(side='left')
        ttk.Entry(opts_f, textvariable=self.ka_var, width=6).pack(side='left', padx=(4, 12))
        ttk.Button(opts_f, text='保存设备配置', command=self._save_current_config).pack(side='right', padx=4)

        self.warn_lbl = ttk.Label(dev_box, textvariable=self.warn_var, foreground='#B45309', wraplength=920)
        self.warn_lbl.pack(fill='x', pady=(4, 0))

        # Row 3: Audio I/O & Browser Extension Bridge
        io_box = ttk.LabelFrame(self.root, text='音频输入输出 & 浏览器插件桥接', padding=8)
        io_box.pack(fill='x', **pad)

        src_row = ttk.Frame(io_box)
        src_row.pack(fill='x', pady=2)
        ttk.Label(src_row, text='输入源:').pack(side='left')
        ttk.Radiobutton(src_row, text='麦克风', value='mic', variable=self.src_mode_var).pack(side='left', padx=4)
        ttk.Radiobutton(src_row, text='音频文件', value='file', variable=self.src_mode_var).pack(side='left', padx=4)
        wasapi_txt = '系统声音 (WASAPI)' if has_wasapi_loopback() else '系统声音 (需扩展)'
        rb_w = ttk.Radiobutton(src_row, text=wasapi_txt, value='system', variable=self.src_mode_var,
                               state='normal' if has_wasapi_loopback() else 'disabled')
        rb_w.pack(side='left', padx=4)
        ttk.Combobox(src_row, textvariable=self.mic_var, values=[d['name'] for d in self.input_devs],
                     state='readonly', width=28).pack(side='left', padx=(12, 6))
        ttk.Entry(src_row, textvariable=self.wav_path_var, width=26).pack(side='left', padx=4)
        ttk.Button(src_row, text='选择 WAV…', command=self._pick_wav).pack(side='left', padx=2)
        ttk.Checkbutton(src_row, text='实时 1×', variable=self.realtime_var).pack(side='left', padx=4)

        ctrl_row = ttk.Frame(io_box)
        ctrl_row.pack(fill='x', pady=(6, 2))
        ttk.Label(ctrl_row, text='翻译方向:').pack(side='left')
        ttk.Combobox(ctrl_row, textvariable=self.dir_var, values=self.dir_labels,
                     state='readonly', width=16).pack(side='left', padx=(4, 10))
        ttk.Checkbutton(ctrl_row, text='音色跟随', variable=self.spk_var).pack(side='left', padx=4)
        ttk.Checkbutton(ctrl_row, text='扬声器播放', variable=self.play_audio_var,
                        command=self._on_audio_toggle).pack(side='left', padx=4)
        ttk.Label(ctrl_row, text='音量:').pack(side='left', padx=(6, 2))
        ttk.Scale(ctrl_row, from_=0.0, to=1.5, variable=self.volume_var, length=90,
                  command=self._on_volume_change).pack(side='left')
        ttk.Checkbutton(ctrl_row, text='保存输出 WAV', variable=self.save_wav_var).pack(side='left', padx=8)

        self.start_btn = ttk.Button(ctrl_row, text='开始同传', command=self._start_session)
        self.start_btn.pack(side='right', padx=4)
        self.stop_btn = ttk.Button(ctrl_row, text='停止', command=lambda: self._stop_session(drain=False), state='disabled')
        self.stop_btn.pack(side='right', padx=4)

        br_row = ttk.Frame(io_box)
        br_row.pack(fill='x', pady=(6, 0))
        ttk.Checkbutton(br_row, text=f'启用浏览器插件 WS 桥接 (端口 {self.port})',
                        variable=self.bridge_var, command=self._on_bridge_toggle).pack(side='left')
        ttk.Checkbutton(br_row, text='允许局域网访问', variable=self.lan_var).pack(side='left', padx=10)
        ttk.Label(br_row, textvariable=self.bridge_status_var, foreground='#047857').pack(side='right', padx=6)

        # Row 4: Live captions & telemetry
        cap_box = ttk.LabelFrame(self.root, text='实时同传译文字幕', padding=8)
        cap_box.pack(fill='both', expand=True, **pad)
        cap_bar = ttk.Frame(cap_box)
        cap_bar.pack(fill='x', pady=(0, 4))
        ttk.Checkbutton(cap_bar, text='悬浮置顶字幕窗', variable=self.float_var,
                        command=self._on_float_toggle).pack(side='left')
        ttk.Label(cap_bar, text='字号:').pack(side='left', padx=(12, 2))
        sp = ttk.Spinbox(cap_bar, from_=11, to=28, textvariable=self.font_size_var, width=4,
                         command=self._on_font_change)
        sp.pack(side='left')
        ttk.Button(cap_bar, text='清空字幕', command=self._clear_captions).pack(side='right')

        self.cap_text = scrolledtext.ScrolledText(
            cap_box,
            wrap='word',
            font=('Microsoft YaHei UI', self.font_size_var.get()),
            bg='#0F172A',
            fg='#F8FAFC',
            insertbackground='#F8FAFC',
            height=10,
        )
        self.cap_text.pack(fill='both', expand=True)

        # Status / telemetry bar
        telem = ttk.Frame(self.root, padding=(10, 4))
        telem.pack(fill='x')
        ttk.Label(telem, textvariable=self.telemetry_var, font=('Consolas', 9)).pack(side='left')

    def _selected_direction(self) -> str:
        val = self.dir_var.get()
        return self.dir_label_to_code.get(val, val.split(' ', 1)[0])

    # ------------------------------------------------------------------ Config helpers
    def collect_config(self) -> dict:
        cfg = dict(self.cfg)
        cfg['devices'] = {
            s: self.dev_label_to_id.get(self.stage_vars[s].get(), self.stage_vars[s].get().split(' ', 1)[0])
            for s in STAGES
        }
        cfg['encoder_core_type'] = self.enc_core_var.get()
        cfg['hift_core_type'] = self.hift_core_var.get()
        cfg['hift_async'] = bool(self.hift_async_var.get())
        cfg['thinker_turbo'] = bool(self.turbo_var.get())
        cfg['gpu_high_priority'] = bool(self.gpu_hi_var.get())
        cfg['chunk_ms'] = int(self.chunk_var.get())
        cfg['direction'] = self._selected_direction()
        cfg['speaker_follow'] = bool(self.spk_var.get())
        try:
            cfg['flow_context_sec'] = float(self.flow_ctx_var.get())
        except ValueError:
            pass
        try:
            cfg['gpu_keepalive_ms'] = float(self.ka_var.get())
        except ValueError:
            pass
        try:
            cfg['torch_threads'] = int(self.torch_thr_var.get())
        except ValueError:
            pass
        return cfg

    def _apply_cfg_to_vars(self, cfg: dict):
        self._suppress_trace = True
        try:
            for s in STAGES:
                did = cfg['devices'].get(s, 'CPU')
                self.stage_vars[s].set(self.dev_id_to_label.get(did, self.dev_labels[0]))
            self.enc_core_var.set(cfg.get('encoder_core_type', 'ANY_CORE'))
            self.hift_core_var.set(cfg.get('hift_core_type', 'ANY_CORE'))
            self.hift_async_var.set(bool(cfg.get('hift_async', True)))
            self.turbo_var.set(bool(cfg.get('thinker_turbo', True)))
            self.gpu_hi_var.set(bool(cfg.get('gpu_high_priority', True)))
            self.chunk_var.set(int(cfg.get('chunk_ms', 2560)))
            self.flow_ctx_var.set(str(cfg.get('flow_context_sec', 7.4)))
            self.ka_var.set(str(int(float(cfg.get('gpu_keepalive_ms', 0)))))
            self.torch_thr_var.set(str(int(cfg.get('torch_threads', 2))))
            dcode = cfg.get('direction', 'en2zh')
            self.dir_var.set(self.dir_code_to_label.get(dcode, self.dir_labels[0]))
        finally:
            self._suppress_trace = False
        self._refresh_warnings()

    def _bind_config_traces(self):
        for v in (*self.stage_vars.values(), self.enc_core_var, self.hift_core_var,
                  self.hift_async_var, self.turbo_var, self.gpu_hi_var, self.chunk_var,
                  self.src_mode_var, self.play_audio_var):
            v.trace_add('write', lambda *_: (None if self._suppress_trace else self._refresh_warnings()))

    def _on_preset_selected(self, _ev=None):
        key = self._preset_key_from_label(self.preset_var.get())
        if not key or key == CUSTOM_PRESET_KEY:
            return
        self.cfg = apply_preset(self.collect_config(), key)
        self._apply_cfg_to_vars(self.cfg)

    def _refresh_warnings(self):
        raw = self.collect_config()
        resolved, warns = validate_config(
            raw,
            available_ids=self.avail_ids,
            ir_root=None if self.mock_var.get() else os.path.join(ROOT, 'ir'),
        )
        matched = resolved.get('preset', CUSTOM_PRESET_KEY)
        want_label = self._preset_label(matched)
        if self.preset_var.get() != want_label:
            self._suppress_trace = True
            try:
                self.preset_var.set(want_label)
            finally:
                self._suppress_trace = False
        if self.src_mode_var.get() == 'system' and self.play_audio_var.get():
            warns = list(warns) + [
                '系统声音内录与扬声器播放同时开启在单声卡上可能产生回声循环，建议取消「扬声器播放」仅看字幕或使用独立输出设备'
            ]
        if warns:
            self.warn_var.set('⚠ ' + '；'.join(warns))
            self.warn_lbl.configure(foreground='#B45309')
        else:
            self.warn_var.set(f'✓ 配置有效：{resolved["devices"]}')
            self.warn_lbl.configure(foreground='#047857')

    def _save_current_config(self):
        raw = self.collect_config()
        resolved, warns = validate_config(raw, available_ids=self.avail_ids)
        self.cfg = resolved
        p = save_config(resolved)
        self._apply_cfg_to_vars(resolved)
        self._log_caption(f'\n[已保存配置 -> {p}]\n')
        if warns:
            messagebox.showwarning('配置已自动修正', '\n'.join(warns))

    # ------------------------------------------------------------------ Engine lifecycle
    def _init_engine_async(self, auto_start_bridge: bool = False):
        if self._busy_loading:
            return
        if self._running or self._stopping:
            messagebox.showinfo('提示', '请先停止当前同传会话，再重载引擎。')
            return
        self._busy_loading = True
        self.load_btn.configure(state='disabled')
        self.status_var.set('正在加载/编译…')
        raw = self.collect_config()
        use_mock = bool(self.mock_var.get())

        def worker():
            try:
                resolved, warns = validate_config(raw, available_ids=self.avail_ids)
                if use_mock:
                    from runtime.patch import MockLiveEngine
                    eng = MockLiveEngine(cfg=resolved, on_log=lambda m: self._ui_q.put(('log', m)))
                    eng.load()
                else:
                    from runtime.patch import OVLiveEngine
                    if self.engine is not None and not self.engine.status_dict().get('mock'):
                        eng = self.engine
                        eng.load(resolved)
                    else:
                        eng = OVLiveEngine(cfg=resolved, on_log=lambda m: self._ui_q.put(('log', m)))
                        eng.load()
                save_config(eng.status_dict()['config'])
                self._ui_q.put(('engine_ready', eng, auto_start_bridge))
            except Exception as exc:                        # noqa: BLE001
                tb = traceback.format_exc()
                log_path = _write_gui_log(f'引擎加载失败:\n{tb}')
                self._ui_q.put(('engine_error', f'{type(exc).__name__}: {exc}\n\n详细日志：{log_path}'))

        threading.Thread(target=worker, name='liv-engine-load', daemon=True).start()

    # ------------------------------------------------------------------ Session
    def _pick_wav(self):
        p = filedialog.askopenfilename(
            title='选择输入音频文件',
            filetypes=[('Audio Files', '*.wav *.flac *.ogg'), ('All Files', '*.*')],
        )
        if p:
            self.wav_path_var.set(p)
            self.src_mode_var.set('file')

    def _start_session(self):
        if self._running or self._stopping:
            return
        if self.engine is None or not self.engine.status_dict().get('loaded'):
            messagebox.showinfo('提示', '请先点击「加载 / 重载引擎」。')
            return
        mode = self.src_mode_var.get()
        wav_path = self.wav_path_var.get().strip()
        if mode == 'file' and (not wav_path or not os.path.isfile(wav_path)):
            messagebox.showwarning('提示', '请先选择有效的音频文件。')
            return
        out_wav = None
        if self.save_wav_var.get():
            out_wav = os.path.join(ROOT, f'liv_out_{time.strftime("%Y%m%d_%H%M%S")}.wav')
        self.player = WinMMPCMPlayer(
            sample_rate=24000,
            volume=float(self.volume_var.get()),
            muted=not self.play_audio_var.get(),
            wav_path=out_wav,
        )
        self.player.start()
        try:
            self.session = self.engine.create_session(
                direction=self._selected_direction(),
                on_text=lambda d: self._ui_q.put(('text', d)),
                on_pcm=lambda pcm: self._on_session_pcm(pcm),
                on_metrics=lambda m: self._ui_q.put(('metrics', m)),
            )
        except Exception as exc:                            # noqa: BLE001
            log_path = _write_gui_log(f'创建会话失败:\n{traceback.format_exc()}')
            self.player.stop(drain=False)
            self.player = None
            messagebox.showerror('启动失败', f'{type(exc).__name__}: {exc}\n\n详细日志：{log_path}')
            return
        if mode == 'mic':
            sel = self.mic_var.get()
            dev_id = next((d['id'] for d in self.input_devs if d['name'] == sel), -1)
            self.source_runner = WinMMMicCapture(self._push_audio, device_id=dev_id)
        elif mode == 'system':
            if self.play_audio_var.get():
                self._log_caption('[提示：已开启系统声音内录 + 扬声器播放，如出现回声请取消勾选「扬声器播放」]\n')
            self.source_runner = WasapiLoopbackCapture(
                self._push_audio,
                on_error=lambda exc: self._ui_q.put(('session_error', f'WASAPI 内录异常: {exc}')),
            )
        else:
            self.source_runner = WavFileStreamer(
                wav_path,
                self._push_audio,
                on_done=lambda: self._ui_q.put(('source_done', None)),
                realtime=bool(self.realtime_var.get()),
            )
        self._running = True
        self._audio_in_q = queue.Queue(maxsize=256)
        self._infer_thread = threading.Thread(
            target=self._infer_loop,
            args=(self.session, self._audio_in_q),
            name='liv-infer',
            daemon=True,
        )
        self._infer_thread.start()
        try:
            self.source_runner.start()
        except Exception as exc:                            # noqa: BLE001
            self._running = False
            log_path = _write_gui_log(f'启动音频输入失败:\n{traceback.format_exc()}')
            sr, self.source_runner = self.source_runner, None
            in_q, self._audio_in_q = self._audio_in_q, None
            inf_t, self._infer_thread = self._infer_thread, None
            sess, self.session = self.session, None
            pl, self.player = self.player, None
            if sr is not None:
                try:
                    sr.stop()
                except Exception:                           # noqa: BLE001
                    pass
            if in_q is not None:
                try:
                    in_q.put_nowait(None)
                except queue.Full:
                    pass
            if inf_t is not None and inf_t.is_alive():
                inf_t.join(timeout=3.0)
            if sess is not None:
                try:
                    sess.close()
                except Exception:                           # noqa: BLE001
                    pass
            if pl is not None:
                pl.stop(drain=False)
            messagebox.showerror('音频启动失败', f'{type(exc).__name__}: {exc}\n\n详细日志：{log_path}')
            return
        self.start_btn.configure(state='disabled')
        self.stop_btn.configure(state='normal')
        self.status_var.set('同传进行中…')

    def _push_audio(self, wav16):
        in_q = self._audio_in_q
        if not self._running or in_q is None:
            return
        arr = np.asarray(wav16, dtype=np.float32).reshape(-1).copy()
        if not arr.size:
            return
        try:
            in_q.put_nowait(arr)
        except queue.Full:
            try:
                in_q.get_nowait()
            except queue.Empty:
                pass
            try:
                in_q.put_nowait(arr)
            except queue.Full:
                pass

    def _infer_loop(self, sess, in_q):
        while True:
            item = in_q.get()
            if item is None:
                break
            batch = [item]
            eof = False
            while True:
                try:
                    nxt = in_q.get_nowait()
                except queue.Empty:
                    break
                if nxt is None:
                    eof = True
                    break
                batch.append(nxt)
            wav16 = batch[0] if len(batch) == 1 else np.concatenate(batch)
            try:
                sess.push_pcm(wav16)
            except Exception as exc:                        # noqa: BLE001
                if self._running:
                    log_path = _write_gui_log(f'推理异常:\n{traceback.format_exc()}')
                    self._ui_q.put(('session_error', f'{type(exc).__name__}: {exc}\n\n详细日志：{log_path}'))
                break
            if eof:
                break

    def _on_session_pcm(self, pcm):
        if self.player is not None:
            self.player.write(pcm)

    def _stop_session(self, *, drain: bool = False, sync: bool = False):
        if self._stopping:
            if not drain and self._draining_player is not None:
                self._draining_player.abort()
            if sync and self._stop_thread is not None and self._stop_thread.is_alive():
                self._stop_thread.join(timeout=5.0)
                self._stop_thread = None
                self._stopping = False
            return
        if not self._running:
            return
        self._running = False
        self._stopping = True
        self.start_btn.configure(state='disabled')
        self.stop_btn.configure(state='normal' if drain else 'disabled')
        self.status_var.set('正在完成尾段合成与播放…' if drain else '正在停止…')
        sr, self.source_runner = self.source_runner, None
        in_q, self._audio_in_q = self._audio_in_q, None
        inf_t, self._infer_thread = self._infer_thread, None
        sess, self.session = self.session, None
        pl, self.player = self.player, None
        self._draining_player = pl if drain else None

        def _do_stop():
            try:
                if not drain and sess is not None and hasattr(sess, 'request_abort'):
                    try:
                        sess.request_abort()
                    except Exception:                       # noqa: BLE001
                        pass
                if sr is not None:
                    sr.stop()
                if in_q is not None:
                    if not drain:
                        while True:
                            try:
                                in_q.get_nowait()
                            except queue.Empty:
                                break
                    try:
                        in_q.put(None, timeout=1.0)
                    except Exception:                       # noqa: BLE001
                        pass
                if inf_t is not None and inf_t.is_alive() and inf_t is not threading.current_thread():
                    inf_t.join(timeout=30.0 if drain else 5.0)
                summary = None
                if sess is not None:
                    try:
                        if drain:
                            sess.finish()
                        else:
                            sess.close()
                    except Exception:                       # noqa: BLE001
                        _write_gui_log(f'会话收尾异常:\n{traceback.format_exc()}')
                    if hasattr(sess, 'session_summary'):
                        try:
                            summary = sess.session_summary()
                        except Exception:                   # noqa: BLE001
                            summary = None
                if summary is not None:
                    _write_gui_log(f'会话结束 summary={json.dumps(summary, ensure_ascii=False)}')
                if pl is not None:
                    pl.stop(drain=drain)
            finally:
                self._draining_player = None

        if sync:
            _do_stop()
            self._stopping = False
            self._stop_thread = None
        else:
            def _bg():
                try:
                    _do_stop()
                finally:
                    self._ui_q.put(('session_stopped', None))

            t = threading.Thread(target=_bg, name='liv-session-stop', daemon=True)
            self._stop_thread = t
            t.start()

    # ------------------------------------------------------------------ Bridge toggle
    def _on_bridge_toggle(self):
        if self.bridge_var.get():
            self._toggle_bridge_on()
        else:
            self._toggle_bridge_off()

    def _toggle_bridge_on(self):
        if self.engine is None:
            messagebox.showinfo('提示', '请先加载引擎（或勾选 Mock 演示模式后点击加载）。')
            self.bridge_var.set(False)
            return
        try:
            from server.bridge import BackgroundBridgeServer
            self.bridge_srv = BackgroundBridgeServer(
                self.engine,
                host='127.0.0.1',
                port=self.port,
                allow_lan=bool(self.lan_var.get()),
            )
            self.bridge_srv.start()
            self.bridge_var.set(True)
            self.bridge_status_var.set(f'桥接已启动：{self.bridge_srv.url}')
        except Exception as exc:                            # noqa: BLE001
            self.bridge_var.set(False)
            self.bridge_status_var.set('桥接启动失败')
            messagebox.showerror('桥接启动失败', f'{exc}\n请确认使用 .venv_rt 启动（需要 aiohttp）。')

    def _toggle_bridge_off(self):
        if self.bridge_srv is not None:
            self.bridge_srv.stop()
            self.bridge_srv = None
        self.bridge_status_var.set('桥接：未启动')

    # ------------------------------------------------------------------ Controls
    def _on_audio_toggle(self):
        if self.player is not None:
            self.player.set_muted(not self.play_audio_var.get())

    def _on_volume_change(self, _val=None):
        if self.player is not None:
            self.player.set_volume(float(self.volume_var.get()))

    def _on_float_toggle(self):
        if self.float_var.get():
            if self.floating is None:
                self.floating = FloatingCaptionWindow(self.root, on_close=lambda: (self.float_var.set(False), self._on_float_toggle()))
                self.floating.set_font_size(max(14, self.font_size_var.get() + 2))
                self.floating.set_text(self._caption_buf)
        else:
            if self.floating is not None:
                self.floating.destroy()
                self.floating = None

    def _on_font_change(self):
        sz = int(self.font_size_var.get())
        self.cap_text.configure(font=('Microsoft YaHei UI', sz))
        if self.floating is not None:
            self.floating.set_font_size(max(14, sz + 2))

    def _clear_captions(self):
        self._caption_buf = ''
        self.cap_text.delete('1.0', 'end')
        if self.floating is not None:
            self.floating.set_text('')

    def _log_caption(self, delta: str):
        self._caption_buf += delta
        self.cap_text.insert('end', delta)
        self.cap_text.see('end')
        if self.floating is not None:
            self.floating.set_text(self._caption_buf)

    def _poll_ui_queue(self):
        try:
            while True:
                kind, *payload = self._ui_q.get_nowait()
                if kind == 'text':
                    self._log_caption(payload[0])
                elif kind == 'log':
                    self._log_caption(f'[{payload[0]}]\n')
                elif kind == 'metrics':
                    m = payload[0]
                    cm = m.get('chunk_ms', 2560)
                    mem = m.get('avail_mem_mb')
                    mem_s = f'{mem:.0f} MB' if mem is not None else '—'
                    self.telemetry_var.set(
                        f'Enc: {m.get("encoder_ms", 0):.0f}ms  |  '
                        f'Thinker: {m.get("thinker_ms", 0):.0f}ms  |  '
                        f'Speech: {m.get("write_ms", 0):.0f}ms  |  '
                        f'HiFT: {m.get("hift_ms", 0):.0f}ms  |  '
                        f'Chunk: {cm}ms  |  可用内存: {mem_s}'
                    )
                elif kind == 'source_done':
                    self._stop_session(drain=True)
                elif kind == 'session_stopped':
                    self._stopping = False
                    self._stop_thread = None
                    self.start_btn.configure(state='normal')
                    self.stop_btn.configure(state='disabled')
                    if self.engine is not None and self.engine.status_dict().get('loaded'):
                        tag = 'Mock 就绪' if self.engine.status_dict().get('mock') else 'OV 就绪'
                        self.status_var.set(f'{tag} ({self.engine.status_dict()["config"]["chunk_ms"]}ms)')
                elif kind == 'engine_ready':
                    eng, auto_br = payload
                    self.engine = eng
                    self._busy_loading = False
                    self.load_btn.configure(state='normal')
                    st = eng.status_dict()
                    tag = 'Mock 就绪' if st.get('mock') else 'OV 就绪'
                    self.status_var.set(f'{tag} ({st["config"]["chunk_ms"]}ms)')
                    self._apply_cfg_to_vars(st['config'])
                    if auto_br:
                        self._toggle_bridge_on()
                elif kind == 'engine_error':
                    self._busy_loading = False
                    self.load_btn.configure(state='normal')
                    self.status_var.set('加载失败')
                    self._log_caption(f'\n[引擎加载失败] {payload[0]}\n')
                    messagebox.showerror('引擎加载失败', payload[0])
                elif kind == 'session_error':
                    self._stop_session(drain=False)
                    self.status_var.set('推理异常')
                    self._log_caption(f'\n[推理异常] {payload[0]}\n')
                    messagebox.showerror('同传推理异常', payload[0])
        except queue.Empty:
            pass
        self.root.after(80, self._poll_ui_queue)

    def on_close(self):
        self._stop_session(drain=False, sync=True)
        self._toggle_bridge_off()
        if self.floating is not None:
            self.floating.destroy()
        self.root.destroy()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description='LIVoice-Simul 桌面端 GUI')
    ap.add_argument('--mock', action='store_true', help='无权重演示模式')
    ap.add_argument('--bridge', action='store_true', help='启动后自动开启浏览器插件 WS 桥接')
    ap.add_argument('--port', type=int, default=8765)
    a = ap.parse_args(argv)

    root = tk.Tk()
    LIVoiceDesktopApp(root, mock=a.mock, start_bridge=a.bridge, port=a.port)
    root.mainloop()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
