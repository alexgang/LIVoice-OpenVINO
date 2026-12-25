"""Build standalone portable customer package: LIVoice_MVP_v1.1 (+ .zip).

Creates a zero-install Windows x64 package containing:
  - Portable Python 3.11 runtime (no pyvenv.cfg, no dev paths)
  - Standalone app/ (GUI + zero-dep WASAPI/WinMM audio), server/ (WS bridge),
    extension/ (Edge/Chrome MV3 plugin), runtime/ (5-module OV engine)
  - Lossless slimmed models/LIVoice-Simul-4B/ (4 exact host tensors in one
    model.safetensors + speech_decoder without unused 1.33 GB flow.pt)
  - Production OpenVINO IRs (encoder_c2560, thinker_v5sm, thinker_v5sf,
    talker_int8_m512, flow_int8, hift_fp16)
  - ASCII+CRLF launchers & comprehensive Chinese deployment / user guides

Usage:
  python tools/build_mvp_package.py \
      --src C:\\Users\\Trekker-PTL\\livoice_ov_src \
      --assets C:\\Users\\Trekker-PTL\\livoice_ov \
      --out C:\\Users\\Trekker-PTL\\LIVoice_MVP_v1.1 \
      --zip C:\\Users\\Trekker-PTL\\LIVoice_MVP_v1.1.zip \
      --overwrite
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from typing import Dict, List, Optional, Tuple

PKG_NAME = 'LIVoice_MVP_v1.1'
PKG_VERSION = '1.3.0'
DEFAULT_BASE_PYTHON = r'C:\Users\Trekker-PTL\AppData\Local\Programs\Python\Python311'

HOST_TENSOR_KEYS = (
    'thinker_model.model.embed_tokens.weight',
    'talker_text_embed.weight',
    'talker.decoder.embed_tokens.weight',
    'talker.llm_decoder.weight',
)

MODEL_META_FILES = (
    'config.json',
    'generation_config.json',
    'tokenizer.json',
    'tokenizer_config.json',
    'vocab.json',
    'merges.txt',
    'added_tokens.json',
    'special_tokens_map.json',
    'chat_template.jinja',
    'voxtral_processor_config.json',
    'LICENSE',
    'README.md',
    'README_ZH.md',
)

SPEECH_DECODER_FILES = (
    'hift.pt',
    'cosyvoice3.yaml',
    'campplus.onnx',
    'speech_tokenizer_v3.onnx',
    'manifest.json',
)

PROD_IR_DIRS = (
    'encoder_c2560',
    'thinker_v5sm',
    'thinker_v5sf',
    'talker_int8_m512',
    'flow_int8',
    'hift_fp16',
)

STDLIB_SKIP_DIRS = {'site-packages', 'test', 'tests', 'idlelib', 'turtledemo', 'ensurepip', '__pycache__'}
SITEPKG_SKIP_PREFIXES = ('pip', 'pytest', '_pytest', 'setuptools', 'wheel')

BASE_PY_FILES = (
    'python.exe',
    'pythonw.exe',
    'python3.dll',
    'python311.dll',
    'vcruntime140.dll',
    'vcruntime140_1.dll',
    'LICENSE.txt',
)

MUST_FILES = (
    'README.md',
    'DEPLOY_GUIDE.md',
    'USER_GUIDE.md',
    'THIRD_PARTY.md',
    'package_profile.json',
    'Start_LIVoice.bat',
    'Start_LIVoice_Console.bat',
    'Start_Bridge.bat',
    'Diagnose.bat',
    'app/__init__.py',
    'app/gui.py',
    'app/audio_io.py',
    'server/__init__.py',
    'server/bridge.py',
    'runtime/patch.py',
    'runtime/device_config.py',
    'runtime/auto_tune.py',
    'runtime/bg_separator.py',
    'extension/manifest.json',
    'extension/capture-tab.html',
    'extension/capture-tab.js',
    'extension/capture-bg-worklet.js',
    'extension/bg-scheduler.js',
    'extension/video-delay.js',
    'extension/player.html',
    'extension/player.js',
    'tools/__init__.py',
    'tools/diagnose.py',
    'export/__init__.py',
    'export/upstream_load.py',
    'models/LIVoice-Simul-4B/config.json',
    'models/LIVoice-Simul-4B/tokenizer.json',
    'models/LIVoice-Simul-4B/model.safetensors',
    'models/LIVoice-Simul-4B/speech_decoder/hift.pt',
    'models/LIVoice-Simul-4B/speech_decoder/cosyvoice3.yaml',
    'models/bgsep/htdemucs_core.xml',
    'models/bgsep/htdemucs_core.bin',
    'python/python.exe',
    'python/pythonw.exe',
) + tuple(f'ir/{d}' for d in PROD_IR_DIRS)

FORBIDDEN_DEV_RE = re.compile(r'Trekker-PTL', re.IGNORECASE)
FORBIDDEN_ID_RE = re.compile(r'\bLIV-0\d\d\b', re.IGNORECASE)
ABS_DRIVE_RE = re.compile(r'^[A-Za-z]:\\')


def _log(msg: str):
    print(f'[build-mvp] {msg}', flush=True)


def _ignore_code(_dir: str, names: List[str]) -> set:
    skip = set()
    for n in names:
        if n in ('__pycache__', '.git', '.github'):
            skip.add(n)
        elif n.endswith(('.pyc', '.pyo')) or '.bak' in n:
            skip.add(n)
    return skip


def _copy_file(src: str, dst: str):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(src, dst)


def _copy_tree(src: str, dst: str, ignore=None):
    shutil.copytree(src, dst, ignore=ignore, dirs_exist_ok=False)


def _dir_stats(path: str) -> Tuple[int, int]:
    files = 0
    total = 0
    for root, _dirs, fns in os.walk(path):
        for fn in fns:
            files += 1
            try:
                total += os.path.getsize(os.path.join(root, fn))
            except OSError:
                pass
    return files, total


def _write_text(path: str, content: str, *, crlf: bool = False):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    text = content.replace('\r\n', '\n')
    if crlf:
        text = text.replace('\n', '\r\n')
    with open(path, 'w', encoding='utf-8', newline='') as f:
        f.write(text)


# ------------------------------------------------------------------ Launchers
def _write_launchers(out_dir: str):
    _write_text(
        os.path.join(out_dir, 'Start_LIVoice.bat'),
        """@echo off
cd /d "%~dp0"
set PYTHONNOUSERSITE=1
set PYTHONUTF8=1
set PYTHONPATH=
set PYTHONHOME=
if not exist "%~dp0python\\pythonw.exe" (
  echo [LIVoice] Missing python\\pythonw.exe
  pause
  exit /b 2
)
start "" "%~dp0python\\pythonw.exe" -s -m app.gui %*
""",
        crlf=True,
    )
    _write_text(
        os.path.join(out_dir, 'Start_LIVoice_Console.bat'),
        """@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONNOUSERSITE=1
set PYTHONUTF8=1
set PYTHONPATH=
set PYTHONHOME=
if not exist "%~dp0python\\python.exe" (
  echo [LIVoice] Missing python\\python.exe
  pause
  exit /b 2
)
"%~dp0python\\python.exe" -s -m app.gui %*
if errorlevel 1 (
  echo.
  echo [LIVoice] Exited with error code %errorlevel%
  pause
)
""",
        crlf=True,
    )
    _write_text(
        os.path.join(out_dir, 'Start_Bridge.bat'),
        """@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONNOUSERSITE=1
set PYTHONUTF8=1
set PYTHONPATH=
set PYTHONHOME=
if not exist "%~dp0python\\python.exe" (
  echo [LIVoice] Missing python\\python.exe
  pause
  exit /b 2
)
title LIVoice-Simul Browser Bridge
"%~dp0python\\python.exe" -s -m server.bridge --host 127.0.0.1 --port 8765 %*
if errorlevel 1 (
  echo.
  echo [LIVoice] Bridge exited with error code %errorlevel%
  pause
)
""",
        crlf=True,
    )
    _write_text(
        os.path.join(out_dir, 'Diagnose.bat'),
        """@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONNOUSERSITE=1
set PYTHONUTF8=1
set PYTHONPATH=
set PYTHONHOME=
if not exist "%~dp0python\\python.exe" (
  echo [LIVoice] Missing python\\python.exe
  pause
  exit /b 2
)
"%~dp0python\\python.exe" -s "%~dp0tools\\diagnose.py"
echo.
pause
""",
        crlf=True,
    )


# ------------------------------------------------------------------ Customer Docs
def _write_docs(out_dir: str, total_files: int, total_bytes: int):
    readme = """# LIVoice-Simul MVP 客户部署包 (v__PKG_VERSION__)

本包是 **LIVoice-Simul-4B** 端到端实时同声传译系统的 Windows 绿色便携部署包，基于 **OpenVINO 2026.5.1** 构建，支持在 Intel Core Ultra（NPU + Arc 集显 + CPU）平台上**完全离线本地运行**。

## 特点

- **开箱即用**：内置便携 Python 3.11 运行时与 OpenVINO 2026.5.1，无需手动安装环境。
- **全设备自动编译缓存（NPU + iGPU + CPU）**：首次启动编译后缓存自动保存到用户 `%LOCALAPPDATA%\\LIVoiceOV\\{npu_cache,gpu_cache,cpu_cache}`（不污染包目录），二次启动 Thinker NPU 热加载仅约 **3 秒**，Flow / HiFT 档位预热后消除句中编译停顿。
- **一键自动测速推荐**：内置「自动测速推荐」功能，约 5–10 秒即可实测本机 NPU / iGPU / CPU 性能并自动分配 5 个模块最佳引擎。
- **防回声耳机默认输出 + 左右声道物理隔离**：桌面端与浏览器插件默认采用 **左原音 / 右配音** 分声道输出（支持切换「左配音 / 右原音」或「双耳混合」），彻底避免系统内录数字自回环；并自动优先选用耳机/头戴设备。
- **全链路同声传译**：支持 10 种双向语向、实时译文字幕与 24 kHz 语音合成播报（内置 850–900 ms 抖动缓冲与 15 ms 平滑淡入淡出）。
- **保留背景音（BGM / 人声分离，一期）**：内置 `htdemucs_core` OpenVINO 分离模型（默认 `CPU ANY_CORE, 4 线程, f32`，可选 `CPU E-Core` / `iGPU GPU.0 f32`），支持标签页、系统声音和本地音频文件模式；按固定延迟 `D`（默认 **12 s**，可选 `8/10/12/15 s`）将背景音乐与译文配音按原时间戳对齐回贴，配音期间自动轻柔压低背景音 `-4 dB`。
- **画面延后对齐（独立延迟播放器，二期）**：浏览器插件勾选 **「画面延后对齐」** 后自动打开独立全屏播放器 `player.html`，基于 **WebCodecs（VP8 720p@15fps 优先）** 环形缓冲将视频画面、原声延迟、BGM、译文配音（`0x05`）和字幕全部对齐到**同一个 `AudioContext` 时钟（`t0 + t_start + D`）**，支持全屏观看与耳机独立配音输出（`setSinkId`），并可独立开关 BGM 分离。
- **桌面端 + Edge/Chrome 多源插件**：插件支持「当前标签页 / 系统声音 / 麦克风 / 本地音频文件」4 种输入源，便于本机及远端局域网测试。
- **无损轻量化**：已剔除运行期无需使用的冗余 PyTorch 权重分片，体积更小、加载更快、精度无损。
- **硬件建议**：推荐 **Intel Core Ultra（Panther Lake）+ 32 GB 内存**（稳态运行占用约 16–18 GB 物理内存）。

## 三步快速开始

1. 将压缩包解压到**无中文、无空格**的可写目录（例如 `D:\\LIVoice_MVP_v1.1`）。
2. 双击 **`Diagnose.bat`** 执行环境、硬件、模型与音频自检，确认底部显示 `RESULT: PASS`。
3. 双击 **`Start_LIVoice.bat`** 启动桌面端（启动即后台自动编译加载全部 5 个模块，无需手动点击加载；可选 `--no-autoload` 关闭），或双击 **`Start_Bridge.bat`** 启动浏览器插件桥接服务（同样后台自动加载）。

## 浏览器插件安装方法（Edge / Chrome 116+）

1. 打开 Edge（访问 `edge://extensions`）或 Chrome（访问 `chrome://extensions`）。
2. 开启 **「开发人员模式」**（Edge 在左侧栏，Chrome 在右上角）。
3. 点击 **「加载解压缩的扩展」**（Chrome 为「加载已解压的扩展程序」），选择本包内的 **`extension\\`** 文件夹（例如 `D:\\LIVoice_MVP_v1.1\\extension`）。
4. 确认扩展列表中出现 **「LIVoice-Simul 实时同声传译」**，并点击工具栏拼图图标将其固定到工具栏。

## 浏览器插件桥接（Bridge）使用说明

### 1. 启动桥接服务（以下两种方式二选一，勿同时开启以免重复占用内存）

- **方式 A（独立使用浏览器插件）**：双击根目录下的 **`Start_Bridge.bat`**，默认监听 `http://127.0.0.1:8765`。如需调整参数，可在命令行中运行：
  - 默认启动即在后台自动编译加载全部 5 个模块（插件可实时显示各模块加载进度与就绪状态）；如需禁用自动加载可加 `--no-preload`
  - `Start_Bridge.bat --port 8766`：改用其他端口（同步在插件「桥接服务」输入框修改）
  - `Start_Bridge.bat --lan`：允许局域网设备访问（监听 `0.0.0.0`）
  - `Start_Bridge.bat --mock`：无权重演示模式
- **方式 B（配合桌面端复用已加载引擎）**：双击 `Start_LIVoice.bat` 启动桌面端后，勾选界面上的 **「启用浏览器插件 WS 桥接 (端口 8765)」**（或命令行带 `--bridge` 启动），即可直接复用桌面端已编译好的模型，无需额外占用第二份内存。

### 2. 开始网页实时同传

1. （可选校验）在浏览器打开 `http://127.0.0.1:8765/health`，看到返回 JSON 中 `"ok": true` 即表示桥接正常。
2. 打开需要同传的网页视频或在线会议标签页。
3. 点击工具栏中的 **LIVoice-Simul** 扩展图标（或按快捷键 **`Ctrl+Shift+L`**），确认弹窗显示 **「✓ 已连接真实 OV 桥接」**。
4. 在弹窗中配置：
   - **输入源**：可选「当前标签页声音」（默认）、「系统声音 (共享音频)」、「麦克风」或「本地音频文件」（适合远端局域网测试）
   - **翻译方向**：支持 10 种双向语向（如英 → 中、中 → 英等）
   - **原声压低**：默认 `-15 dB`（拖动滑块控制原网页音量，标签页模式生效）
   - **声道分配**：默认「左原音 / 右配音 (推荐)」（可随时实时切换为「左配音 / 右原音」或「双耳混合」，分离原声与译文配音更清晰且防回声）
   - **配音音量**：默认 `100%`
   - **在视频页面显示悬浮译文字幕**：默认勾选（标签页模式生效）
   - **推理设备配置（可选）**：展开即可为 Encoder / Thinker / Talker / Flow / HiFT 分别选择 NPU / iGPU / CPU，也可点击 **「自动测速推荐」** 一键分配最佳设备，修改后点击 **「应用设备配置」**。
5. 点击 **「开始同传」**，插件将实时抓取当前标签页音频，在视频上叠加译文字幕并同步播报 24 kHz 合成配音；结束后点击 **「停止」**。

> **注意**：同一时间只允许运行一个同传会话。使用浏览器插件同传时，请勿同时在桌面端开启录音推流；如果先用桌面端停止后再切到插件，则不受影响。

## 目录结构

```
LIVoice_MVP_v1.1\\
├── app\\                  桌面端 GUI 与零依赖音频 I/O
├── server\\               浏览器插件 WebSocket/HTTP 桥接服务
├── extension\\            Edge / Chrome MV3 实时同传扩展
├── runtime\\              OpenVINO 5 模块异构推理引擎与设备配置
├── tools\\                环境与资产自检工具
├── models\\               轻量化主机端权重与 tokenizer
├── ir\\                   OpenVINO 生产级推理 IR 模型
├── python\\               内置便携 Python 3.11 运行时
├── third_party\\          上游开源框架支持文件
├── Start_LIVoice.bat     启动桌面端（无黑窗）
├── Start_LIVoice_Console.bat  启动桌面端（带日志控制台，便于排查）
├── Start_Bridge.bat      启动浏览器插件桥接服务（127.0.0.1:8765）
├── Diagnose.bat          环境与模型完整性自检
├── DEPLOY_GUIDE.md       详细部署说明
├── USER_GUIDE.md         详细使用说明
└── THIRD_PARTY.md        第三方开源许可说明
```

## 文档导航

- 部署、驱动、插件安装与故障排查：请阅读 [DEPLOY_GUIDE.md](DEPLOY_GUIDE.md)
- 桌面端操作、5 模块设备调优、语向与音频源说明：请阅读 [USER_GUIDE.md](USER_GUIDE.md)
""".replace('__PKG_VERSION__', PKG_VERSION)

    deploy_guide = """# LIVoice-Simul MVP 部署说明 (DEPLOY_GUIDE)

## 1. 硬件与系统要求

| 项目 | 推荐配置（最佳体验） | 最低兼容配置 |
|---|---|---|
| 操作系统 | Windows 11 64 位 | Windows 10/11 64 位 |
| 处理器 | Intel Core Ultra（Panther Lake，含 NPU + Intel Arc 集显） | Intel Core Ultra / 带核显 x64 CPU |
| 内存 | **32 GB（推荐 / 达标配置）**（稳态运行占用约 16–18 GB 物理内存） | 16 GB（可能出现内存吃紧/换页，仅建议轻载尝试） |
| 磁盘空间 | 解压后约 **16 GB** 可用空间（建议 SSD） | 至少 20 GB 空闲空间 |
| 音频设备 | 麦克风 / 扬声器（用于系统声音回环与译文播报） | 可选 |

> **说明**：本包默认使用 Intel NPU、Intel Arc 集显（`GPU.0`）与 CPU 协同推理，不依赖 NVIDIA 独显（CUDA）。若本机装有独显，程序默认会过滤独显以避免误选。

## 2. Intel 驱动版本建议

为获得稳定的 NPU 与集显性能，建议在目标机器上安装较新的官方驱动：

- **Intel Arc / 集显驱动**：建议使用 Intel 官方最新 WHQL 驱动。
- **Intel NPU 驱动**：建议版本 **>= 32.0.100.4778**（可在「设备管理器 -> 神经处理器 -> Intel(R) AI Boost -> 属性 -> 驱动程序」中查看）。

## 3. 解压与部署步骤

1. 将发布包完整解压到任意可写目录，例如 `D:\\LIVoice_MVP_v1.1`。
   - 路径中尽量**不要包含中文或空格**。
   - **不要**放在需要管理员权限的受保护目录（如 `C:\\Program Files\\`）。
2. 本包内置完整的便携 Python 3.11 与 OpenVINO 2026.5.1，**无需**额外安装 Python 或运行 `pip install`。
3. 整个目录支持**整体移动或复制到其他路径**，程序默认使用相对路径定位 `models\\` 与 `ir\\`。

### 可选环境变量覆盖

若需要将模型或 IR 存放在其他磁盘，可在启动前设置以下环境变量：

| 环境变量 | 说明 | 默认值 |
|---|---|---|
| `LIVOICE_MODELS_DIR` | 主机端模型目录路径 | `<包目录>\\models\\LIVoice-Simul-4B` |
| `LIVOICE_IR_DIR` | OpenVINO IR 根目录路径 | `<包目录>\\ir` |
| `LIVOICE_CONFIG_PATH` | 自定义配置文件保存路径 | `%LOCALAPPDATA%\\LIVoiceOV\\config.json` |
| `LIVOICE_CACHE_DIR` | 全设备编译缓存根目录（设为 `off` 可禁用 NPU/iGPU/CPU 全部缓存） | `%LOCALAPPDATA%\\LIVoiceOV\\{npu_cache,gpu_cache,cpu_cache}` |
| `LIVOICE_NPU_CACHE_MODE` | 缓存模式（`OPTIMIZE_SIZE` 约 116 MB / NPU 热加载约 3 s；`OPTIMIZE_SPEED` 约 4.1 GB / 热加载低于 1 s） | `OPTIMIZE_SIZE` |

## 4. 部署验收自检

双击根目录下的 **`Diagnose.bat`**，自检工具会按 5 个部分逐项核验：

1. **Python & Dependencies**：确认内置 Python 与 OpenVINO / PyTorch / Transformers / 音频库等依赖可用。
2. **OpenVINO Devices**：枚举本机可用的 Intel NPU / iGPU (`GPU.0`) / CPU，并给出推荐预设。
3. **Host Model Weights**：校验 `config.json`、`tokenizer.json`、主机端轻量化 `model.safetensors` 以及 `speech_decoder` 必要组件。
4. **OpenVINO IR Assets**：校验 5 个模块的 IR 文件是否齐全（含 NPU/CPU 版与 iGPU 版 Thinker）。
5. **Audio I/O**：列出可用麦克风并确认 WASAPI 系统声音回环可用。

所有关键项显示 `[ OK ]` 且最后一行显示 **`RESULT: PASS`** 即表示部署成功。若想查看控制台实时日志，可使用 `Start_LIVoice_Console.bat` 启动桌面端。

## 5. 浏览器扩展插件安装（Edge / Chrome 116+）

如需对浏览器网页视频或线上会议进行实时同声传译：

1. 打开 Edge（访问 `edge://extensions`）或 Chrome（访问 `chrome://extensions`）。
2. 开启 **「开发人员模式」**（Edge 在左侧栏，Chrome 在右上角）。
3. 点击 **「加载解压缩的扩展」**（Chrome 为「加载已解压的扩展程序」），选择本包内的 **`extension\\`** 文件夹（例如 `D:\\LIVoice_MVP_v1.1\\extension`）。
4. 确认出现 **「LIVoice-Simul 实时同声传译」**，并固定到工具栏（快捷键 **`Ctrl+Shift+L`** 打开面板）。
5. 启动桥接服务（**二选一，勿同时开两个以免重复占用内存**）：
   - **独立模式**：双击根目录下的 **`Start_Bridge.bat`**（默认监听 `http://127.0.0.1:8765` 并**后台自动编译加载全部 5 个模块**，插件实时展示加载状态；支持 `--no-preload` 关闭自动加载、`--port 8766` 换端口、`--lan` 局域网监听、`--mock` 无权重演示）。
   - **复用桌面端引擎**：打开 `Start_LIVoice.bat` 后勾选 **「启用浏览器插件 WS 桥接 (端口 8765)」**（或命令行带 `--bridge` 启动）。
6. 可在浏览器打开 `http://127.0.0.1:8765/health`，返回 `"ok": true` 即表示桥接就绪。

## 6. 全设备编译缓存说明（NPU + iGPU + CPU）

- **全设备默认开启缓存**：本包为 **NPU、iGPU (`GPU.0`) 和 CPU** 均默认开启 OpenVINO `CACHE_DIR`（`OPTIMIZE_SIZE` 模式），分别保存在 `%LOCALAPPDATA%\\LIVoiceOV\\npu_cache`、`gpu_cache` 和 `cpu_cache`（**绝不写入包目录**）。
- **Thinker（NPU 模式）首次冷编译**：首次启动耗时约 **1.5 ~ 2.5 分钟**；二次启动热加载仅需约 **3 秒**（缓存仅约 **116 MB**），且数值与冷编译完全一致。
- **Flow / HiFT 稳态预热**：加载阶段会预先编译常用稳态档位（`flow: 200/400/600`，`hift: 256/384`），配合 `2.0 s` HiFT 因果上下文与抖动缓冲（850–900 ms），消除句中编译与声码器停顿。
- **清理与强制重建**：如需强制重新编译，直接删除 `%LOCALAPPDATA%\\LIVoiceOV\\` 下对应的缓存子目录即可；如需切换极速缓存模式，可设 `LIVOICE_NPU_CACHE_MODE=OPTIMIZE_SPEED`；运行 `Diagnose.bat --auto-tune` 可同时执行硬件测速与推荐。

## 7. 常见部署问题排查

| 现象 | 可能原因 | 解决方法 |
|---|---|---|
| `Diagnose.bat` 未检测到 NPU | 机型无 NPU 或未安装/驱动过旧 | 更新 Intel NPU 驱动；无 NPU 机型请改选「集显 + CPU」预设 |
| 启动桌面端无窗口弹出 | 环境或文件缺失 | 改用 `Start_LIVoice_Console.bat` 查看报错信息，并重新运行 `Diagnose.bat` |
| `Start_Bridge.bat` 报端口 8765 被占用 | 已有桥接服务或其它进程占用了 8765 | 关闭旧的桥接窗口，或执行 `Start_Bridge.bat --port 8766` 并在插件中修改端口 |
| 选「系统声音」无字幕输出 | 目标播放器声音未输出到当前默认播放设备 | 在播放器与 Windows 声音设置中确认使用同一播放设备，且未处于静音/DRM 保护状态 |
| 长时间运行卡顿或延迟升高 | 前台有高负载 Electron / 3D 应用抢占 Intel 集显 3D 引擎 | 关闭非必要的高 GPU 占用后台窗口（参考 `USER_GUIDE.md` 第 7 节） |
| 移动文件夹后提示找不到模型 | 旧配置文件中曾保存过绝对路径 | 重启应用会自动重置为包内相对路径，或删除 `%LOCALAPPDATA%\\LIVoiceOV\\config.json` |
"""

    user_guide = """# LIVoice-Simul MVP 使用说明 (USER_GUIDE)

## 1. 桌面端界面功能总览

双击 **`Start_LIVoice.bat`** 启动桌面端，界面包含以下核心区域：

- **顶部状态栏**：显示当前引擎状态（未加载 / 编译中 / 就绪 / 运行中）及各模块实际落点的推理设备。
- **5 模块推理设备配置面板**：提供预设一键切换，也支持分别指定 Encoder / Thinker / Talker / Flow / HiFT 的推理设备（NPU / iGPU / CPU）。
- **翻译与音频控制栏**：
  - **翻译方向**：支持 10 种双向同传语向。
  - **音频输入源**：支持麦克风、系统声音（WASAPI 内录）、本地音频文件回放。
  - **音色跟随（Speaker Follow）**：根据源说话人声纹自适应合成译文音色。
  - **悬浮字幕**：一键开启置顶半透明实时字幕窗，方便配合 PPT/会议/视频使用。
- **实时字幕与日志区**：显示实时同声传译译文；下方状态指标实时显示各阶段耗时、输入/输出时长与可用内存。

## 2. 5 模块硬件设备配置指南

本包支持按不同硬件形态自由配置推理设备，内置 3 个预设：

| 预设名称 | Encoder | Thinker | Talker | Flow | HiFT | 适用机型 |
|---|---|---|---|---|---|---|
| **Panther Lake 最优（推荐）** | CPU（E-Core） | NPU | iGPU (`GPU.0`) | iGPU (`GPU.0`) | CPU（P-Core 异步） | Intel Core Ultra 含 NPU + Arc 集显 |
| **集显 + CPU（无 NPU 机型）** | CPU | iGPU (`GPU.0`) | iGPU (`GPU.0`) | iGPU (`GPU.0`) | CPU（异步） | 无 NPU 或 NPU 不可用的核显笔记本 |
| **全 CPU 兼容模式** | CPU | CPU | CPU | CPU | CPU（异步） | 兼容兜底与调试验证 |

**自定义配置注意事项与自动回退机制**：

- 如需单独调整某一模块（例如将 Encoder 切到 iGPU 或 NPU），可在下拉框中选择后点击应用。
- **Flow @ NPU**：首次编译耗时很长，一般推荐放在 iGPU (`GPU.0`)。
- **HiFT @ iGPU**：为避免 f16 数值溢出，引擎会自动强制采用 f32 精度。
- 若某模块在所选设备上编译或自检失败，引擎会**自动安全回退**至可用设备（iGPU 或 CPU）并在日志中给出提示。

## 3. 支持的 10 种同声传译语向

| 语向代码 | 说明 | 语向代码 | 说明 |
|---|---|---|---|
| `en2zh` | 英 → 中 | `zh2en` | 中 → 英 |
| `zh2ja` | 中 → 日 | `ja2zh` | 日 → 中 |
| `zh2ko` | 中 → 韩 | `ko2zh` | 韩 → 中 |
| `en2ja` | 英 → 日 | `ja2en` | 日 → 英 |
| `en2ko` | 英 → 韩 | `ko2en` | 韩 → 英 |

## 4. 三种音频输入源

1. **麦克风**：实时采集系统默认或选定麦克风语音，适用于现场演讲、面谈口译。
2. **系统声音（WASAPI 回环内录）**：零额外驱动捕获当前正在播放的电脑系统声音，**不占用麦克风**，适用于线上会议、播客、视频课程实时同传。
3. **本地音频文件**：选择本地 WAV 等音频文件进行回放同传，适用于效果演示与回归验证。

## 5. 悬浮字幕与音色跟随

- **悬浮字幕**：点击开启后弹出置顶字幕窗，可拖动到屏幕任意位置，不影响底层演示文稿或会议窗口操作。
- **音色跟随（Speaker Follow）**：默认开启，通过内置轻量声纹与语音前端（CPU 运行）跟随说话人音色。若想降低少量 CPU 占用，可关闭该选项。

## 6. 浏览器实时网页同传插件使用流程

1. **启动桥接服务（二选一，勿同时开启以免双倍占内存）**：
   - 独立使用：双击 **`Start_Bridge.bat`**（默认 `http://127.0.0.1:8765` 并后台自动编译加载全部 5 个模块，可选 `--no-preload`、`--lan`、`--port 8766`、`--mock`）。
   - 配合桌面端：在桌面端界面勾选 **「启用浏览器插件 WS 桥接 (端口 8765)」**（直接复用已加载引擎）。
2. 在浏览器打开 `http://127.0.0.1:8765/health`（可选校验），确认返回 `"ok": true`。
3. 在 Edge 或 Chrome 中打开需要同声传译的视频或网页会议标签页。
4. 点击浏览器工具栏中的 **LIVoice-Simul** 扩展图标（或按 **`Ctrl+Shift+L`**），确认状态显示 **「✓ 已连接真实 OV 桥接」**。
5. 选择目标**语向**、**声道分配**（默认「左原音 / 右配音」，支持实时切换）、**原声压低**（默认 `-15 dB`）、**配音音量**（默认 `100%`）、是否显示悬浮字幕；如需自定义 5 模块推理设备，展开 **「推理设备配置」** 修改后点击 **「应用设备配置」**。
6. 点击 **「开始同传」**，网页将叠加显示实时译文字幕并同步播报 24 kHz 合成语音；结束后点击 **「停止」**。同一时间只支持运行一个同传会话，勿与桌面端同时录音推流。

## 7. 最佳性能与稳定性使用建议

- **避免后台高负载抢占 iGPU**：Talker 与 Flow 默认运行在 Intel 集显 (`GPU.0`) 上。在实测中，前台部分 Electron/桌面应用或 3D 渲染若持续占用 15%~25% 的 `igpu/3D`，会显著拉高语音合成耗时。正式演示时请尽量关闭无关的高 GPU 占用软件。
- **保持充足内存**：实测稳态运行占用约 **16 ~ 18 GB 物理内存**，建议目标机器配备 **32 GB 内存**，启动前预留足够空闲内存。
- **输出设备与防回声**：桌面端提供「配音输出设备」下拉选择，默认自动优先选择耳机/头戴设备，避免麦克风或系统内录产生回声循环。
- **NPU 缓存预热**：首次启动完成后，NPU / iGPU / CPU 缓存会自动保存在 `%LOCALAPPDATA%\\LIVoiceOV\\` 对应子目录，后续启动大幅提速。
- **长会话稳定性保护**：引擎已内置 **DualThinker 双缓冲无缝交接**（防止长上下文退化）、**Talker 定期/异常保护复位**以及 **450–480 ms 抖动缓冲与平滑淡入淡出**（减少偶发语音中断与爆音）。

## 8. 关键性能参数说明

| 参数 | 默认值 | 作用说明 |
|---|---|---|
| **Torch 线程** | `2` | 控制主机端 PyTorch 轻算子（采样、embedding、STFT/F0）的 CPU 线程数。设为 2 可防止与 OpenVINO Encoder / HiFT 争抢核心导致卡顿。 |
| **GPU Keepalive (ms)** | `25` | 在 iGPU 空闲间隙每 25 ms 发送一次极轻异步心跳（~0.8 ms），防止 Intel 集显进入低功耗 C-state 降频，降低 Talker/Flow 首步唤醒抖动。设为 `0` 可关闭。 |
| **GPU 高优先级** | 开启 | 向 OpenVINO GPU 插件注入 `GPU_HOST_TASK_PRIORITY=HIGH`，降低前台 Electron/桌面合成窗口对 Talker/Flow 队列的抢占延迟。 |
| **异步 HiFT** | 开启 | 将 HiFT 声码器放到独立后台线程（CPU P-Core）运行，与下一块 Thinker/Talker/Flow 重叠流水执行，提升实时吞吐并减少语音停顿。 |
| **自动测速推荐** | 一键按钮 | 使用轻量合成图在约 5–10 秒内实测本机 NPU / iGPU / CPU 算力（含混合大小核），自动分配 5 个模块最佳推理设备。 |
- **分片时长 (`chunk_ms`)**：默认 **2560 ms**（兼顾翻译完整度与实时性）；若追求更低首字延迟且机器余量充足，也可测试 **1920 ms**。

## 9. 保留背景音（BGM / 人声分离）

在桌面端或浏览器插件中勾选 **「保留背景音」**，系统会启用内置 OpenVINO `htdemucs_core` 模型将原音频实时剥离为 **背景音乐（BGM）** 与 **人声**：

- **适用输入源**：浏览器标签页、系统声音（WASAPI / 共享音频）以及本地音频文件（麦克风模式自动跳过）。
- **推理设备（默认 `CPU ANY_CORE, 4 线程, f32`）**：默认走 CPU 4 线程避免与 Talker/Flow 争抢 `GPU.0` 且更省内存；下拉菜单亦提供 `CPU (ECORE_ONLY)` 与 `iGPU (GPU.0 f32)` 供按机型切换（选择 `iGPU f32` 需至少 `3.5 GB` 额外空闲内存，否则自动回退至 CPU 防 OOM）。
- **固定延迟 `D`（默认 `12 s`，可选 `8 / 10 / 12 / 15 s`）**：BGM 块与译文配音均按原时间戳加 `D` 对齐排程，配音播报期间背景音自动压低 `-4 dB`（平滑淡入/淡出）。

## 10. 画面延后对齐（独立延迟播放器）

在浏览器插件弹窗中勾选 **「画面延后对齐 (打开独立延迟播放器，音画同步)」**（支持「当前标签页声音」与「系统声音」模式），点击「开始同传」后会打开独立的 `player.html` 延迟播放器窗口：

- **单时钟五路对齐**：基于同一个 48 kHz `AudioContext` 时钟原点 `t0`，将 **延迟视频画面 + 延迟原声 + 分离 BGM（可选）+ 带时间戳译文配音（`0x05`）+ 延迟字幕** 统一排程至 `t0 + t_start + D`（`D` 默认 `12 s`，可选 `8 / 10 / 12 / 15 s`）。
- **WebCodecs 低负载保护**：按 `VP8 (no-preference/sw) -> VP9 -> AV1 -> H.264` 顺序自动探测编码器，默认限制至 **1280×720 @ 15 fps** 与 `encodeQueueSize <= 4` 队列背压（在缩放前判定丢帧），避免抢占 Intel 集显 (`GPU.0`) 影响 Talker/Flow 实时推理；单帧防雪崩绘制与严格 `VideoFrame.close()` 内存回收保障长时间观看稳定。
- **播放器内实时控制**：支持一键全屏（含悬浮字幕）、BGM 保留开关、原声压低滑块、配音音量滑块、字幕开关、以及通过 `setSinkId` 将译文配音单独路由至耳机/头戴设备。
- **无 BGM 也可单独延后画面**：即使未勾选「保留背景音」，延迟播放器仍会使用带时间戳配音（`0x05`）与字幕完成音画字幕同步，且不启动 Demucs 分离模型。
"""

    third_party = """# Third-Party Notices

This standalone deployment package bundles and interoperates with the following open-source components (please refer to each component's license file where applicable):

- **LIVoice-Simul-4B** (Tencent) — Upstream simultaneous speech-to-speech translation model and reference code (`third_party/LIVoice-Simul/LICENSE`).
- **Fun-CosyVoice3** — Acoustic Flow Matching DiT and CausalHiFT vocoder architecture.
- **Demucs (htdemucs)** — Hybrid Transformer Demucs music source separation model (MIT License).
- **OpenVINO Runtime 2026.5.1** (Intel) — Apache License 2.0.
- **PyTorch / TorchAudio / Transformers / Safetensors / NumPy / SciPy / Librosa / SoundFile / ONNX Runtime / AIOHTTP / Silero VAD / psutil** — Respective upstream open-source licenses.
- **Python 3.11** — Python Software Foundation License (`python/LICENSE.txt`).
"""

    profile = {
        'name': PKG_NAME,
        'version': PKG_VERSION,
        'model': 'LIVoice-Simul-4B',
        'openvino_version': '2026.5.1',
        'default_preset': 'panther_lake_optimal',
        'default_devices': {
            'encoder': 'CPU',
            'thinker': 'NPU',
            'talker': 'GPU.0',
            'flow': 'GPU.0',
            'hift': 'CPU',
        },
        'directions': 10,
        'included_irs': list(PROD_IR_DIRS),
        'slimmed_model_weights': True,
        'portable_python': True,
        'npu_cache_default': {
            'enabled': True,
            'all_devices': ['NPU', 'GPU.0', 'CPU'],
            'mode': 'OPTIMIZE_SIZE',
            'location': r'%LOCALAPPDATA%\LIVoiceOV\{npu_cache,gpu_cache,cpu_cache}',
        },
        'auto_tune': True,
        'headphone_auto_default': True,
        'ext_input_sources': ['tab', 'system', 'mic', 'file'],
        'bg_separation': {
            'enabled': True,
            'model': 'htdemucs_core',
            'default_device': 'CPU',
            'default_threads': 4,
            'default_delay_sec': 12.0,
        },
        'video_delay': {
            'enabled': True,
            'default_fps': 15,
            'max_resolution': '1280x720',
            'codec_priority': ['vp8', 'vp9', 'av1', 'h264'],
        },
        'total_files': total_files,
        'total_bytes': total_bytes,
    }

    _write_text(os.path.join(out_dir, 'README.md'), readme)
    _write_text(os.path.join(out_dir, 'DEPLOY_GUIDE.md'), deploy_guide)
    _write_text(os.path.join(out_dir, 'USER_GUIDE.md'), user_guide)
    _write_text(os.path.join(out_dir, 'THIRD_PARTY.md'), third_party)
    _write_text(os.path.join(out_dir, 'package_profile.json'), json.dumps(profile, ensure_ascii=False, indent=2) + '\n')


# ------------------------------------------------------------------ Model Slimming
def _build_slimmed_model(assets_model_dir: str, out_model_dir: str):
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    os.makedirs(out_model_dir, exist_ok=True)
    for fn in MODEL_META_FILES:
        src = os.path.join(assets_model_dir, fn)
        if os.path.isfile(src):
            _copy_file(src, os.path.join(out_model_dir, fn))

    idx_path = os.path.join(assets_model_dir, 'model.safetensors.index.json')
    if not os.path.isfile(idx_path):
        raise FileNotFoundError(f'Missing checkpoint index: {idx_path}')
    with open(idx_path, encoding='utf-8') as f:
        wmap = json.load(f)['weight_map']

    extracted: Dict[str, torch.Tensor] = {}
    for key in HOST_TENSOR_KEYS:
        shard = wmap.get(key)
        if not shard:
            raise KeyError(f'Index missing required host tensor: {key}')
        shard_path = os.path.join(assets_model_dir, shard)
        with safe_open(shard_path, framework='pt', device='cpu') as sf:
            extracted[key] = sf.get_tensor(key).contiguous()
        _log(f'  extracted {key} {tuple(extracted[key].shape)} {extracted[key].dtype}')

    out_st = os.path.join(out_model_dir, 'model.safetensors')
    save_file(extracted, out_st)

    # Bit-exact verification right after saving
    with safe_open(out_st, framework='pt', device='cpu') as sf_out:
        out_keys = set(sf_out.keys())
        if out_keys != set(HOST_TENSOR_KEYS):
            raise RuntimeError(f'Slimmed safetensors keys mismatch: {out_keys}')
        for key in HOST_TENSOR_KEYS:
            reloaded = sf_out.get_tensor(key)
            if not torch.equal(reloaded, extracted[key]):
                raise RuntimeError(f'Bit-exact verification failed for {key}')
    _log(f'  slimmed model.safetensors verified bit-exact ({os.path.getsize(out_st)/1048576.0:.1f} MB)')

    # Slimmed speech_decoder (omit unused 1.33 GB flow.pt)
    src_dec = os.path.join(assets_model_dir, 'speech_decoder')
    dst_dec = os.path.join(out_model_dir, 'speech_decoder')
    os.makedirs(dst_dec, exist_ok=True)
    for fn in SPEECH_DECODER_FILES:
        src = os.path.join(src_dec, fn)
        if not os.path.isfile(src):
            raise FileNotFoundError(f'Missing speech_decoder file: {src}')
        _copy_file(src, os.path.join(dst_dec, fn))
    _log('  slimmed speech_decoder copied (flow.pt omitted)')


# ------------------------------------------------------------------ Portable Python
def _build_portable_python(base_py: str, venv_rt_dir: str, out_py: str):
    if not os.path.isdir(base_py):
        raise FileNotFoundError(f'Base Python not found: {base_py}')
    src_sp = os.path.join(venv_rt_dir, 'Lib', 'site-packages')
    if not os.path.isdir(src_sp):
        raise FileNotFoundError(f'venv_rt site-packages not found: {src_sp}')

    os.makedirs(out_py, exist_ok=True)
    for fn in BASE_PY_FILES:
        src = os.path.join(base_py, fn)
        if os.path.isfile(src):
            _copy_file(src, os.path.join(out_py, fn))

    for sub in ('DLLs', 'tcl'):
        s = os.path.join(base_py, sub)
        if os.path.isdir(s):
            _copy_tree(s, os.path.join(out_py, sub), ignore=_ignore_code)

    def _ignore_stdlib(cur: str, names: List[str]) -> set:
        skip = _ignore_code(cur, names)
        if os.path.normcase(cur) == os.path.normcase(os.path.join(base_py, 'Lib')):
            skip.update(n for n in names if n in STDLIB_SKIP_DIRS)
        return skip

    _copy_tree(os.path.join(base_py, 'Lib'), os.path.join(out_py, 'Lib'), ignore=_ignore_stdlib)

    def _ignore_sitepkg(cur: str, names: List[str]) -> set:
        skip = _ignore_code(cur, names)
        if os.path.normcase(cur) == os.path.normcase(src_sp):
            for n in names:
                nl = n.lower()
                if any(nl == p or nl.startswith(p + '-') for p in SITEPKG_SKIP_PREFIXES):
                    skip.add(n)
        return skip

    out_sp = os.path.join(out_py, 'Lib', 'site-packages')
    _copy_tree(src_sp, out_sp, ignore=_ignore_sitepkg)
    _log('  portable python copied (no pyvenv.cfg)')


# ------------------------------------------------------------------ Cleanliness Gate
def scan_package_cleanliness(pkg_dir: str) -> List[str]:
    """Return list of error messages (empty list == CLEAN)."""
    errors: List[str] = []
    if not os.path.isdir(pkg_dir):
        return [f'Package dir not found: {pkg_dir}']

    for rel in MUST_FILES:
        p = os.path.join(pkg_dir, rel.replace('/', os.sep))
        if not os.path.exists(p):
            errors.append(f'MISSING required path: {rel}')

    for root, dirs, files in os.walk(pkg_dir):
        rel_root = os.path.relpath(root, pkg_dir).replace('\\', '/')
        if rel_root == '.':
            rel_root = ''
        if rel_root.startswith('results') or 'results' in dirs and rel_root == '':
            errors.append(f'FORBIDDEN results/ directory present at {rel_root or "root"}')
        for d in dirs:
            if d in ('__pycache__', '.git', 'npu_cache', 'gpu_cache', 'cpu_cache', 'ov_cache', '~'):
                errors.append(f'FORBIDDEN dir: {rel_root}/{d}')
        for fn in files:
            rel_f = f'{rel_root}/{fn}' if rel_root else fn
            low = fn.lower()
            if low.endswith(('.pyc', '.pyo', '.blob', '.cl_cache')) or '.bak' in low:
                errors.append(f'FORBIDDEN artifact: {rel_f}')
            if low == 'flow.pt':
                errors.append(f'FORBIDDEN unused weight: {rel_f}')
            if fnmatch.fnmatch(low, 'model-000*-of-000*.safetensors'):
                errors.append(f'FORBIDDEN sharded weight: {rel_f}')
            if low == 'pyvenv.cfg':
                errors.append(f'FORBIDDEN pyvenv.cfg: {rel_f}')
            if low.endswith('.wav') and not rel_f.startswith('python/'):
                errors.append(f'FORBIDDEN wav file: {rel_f}')
            if low.endswith('.pth') and rel_f.startswith('python/'):
                full = os.path.join(root, fn)
                try:
                    txt = open(full, encoding='utf-8', errors='replace').read()
                except OSError as exc:
                    errors.append(f'Cannot read pth {rel_f}: {exc}')
                    continue
                if FORBIDDEN_DEV_RE.search(txt):
                    errors.append(f'DEV PATH LEAK in {rel_f}')
                for line in txt.splitlines():
                    ls = line.strip()
                    if ABS_DRIVE_RE.match(ls):
                        errors.append(f'ABS DRIVE PATH in {rel_f}: {ls}')
            # Scan customer-facing docs/metadata/launchers (exclude third_party & python internals)
            in_customer_scope = not rel_f.startswith(('third_party/', 'python/', 'ir/', 'models/'))
            if in_customer_scope and low.endswith(('.bat', '.md', '.json')):
                full = os.path.join(root, fn)
                try:
                    txt = open(full, encoding='utf-8', errors='replace').read()
                except OSError as exc:
                    errors.append(f'Cannot read {rel_f}: {exc}')
                    continue
                if FORBIDDEN_DEV_RE.search(txt):
                    errors.append(f'DEV PATH LEAK in {rel_f}')
                if FORBIDDEN_ID_RE.search(txt):
                    errors.append(f'INTERNAL TASK ID LEAK in {rel_f}')

    return errors


# ------------------------------------------------------------------ Isolated Verification
def _verify_isolated_runtime(out_dir: str):
    py_exe = os.path.join(out_dir, 'python', 'python.exe')
    iso_appdata = tempfile.mkdtemp(prefix='liv_iso_appdata_')
    clean_env = {
        'SYSTEMROOT': os.environ.get('SYSTEMROOT', r'C:\Windows'),
        'WINDIR': os.environ.get('WINDIR', r'C:\Windows'),
        'COMSPEC': os.environ.get('COMSPEC', r'C:\Windows\System32\cmd.exe'),
        'TEMP': os.environ.get('TEMP', os.path.join(out_dir, '_tmp')),
        'TMP': os.environ.get('TMP', os.path.join(out_dir, '_tmp')),
        'LOCALAPPDATA': iso_appdata,
        'PATH': r'C:\Windows\System32;C:\Windows',
        'PYTHONNOUSERSITE': '1',
        'PYTHONUTF8': '1',
        'PYTHONHOME': '',
        'PYTHONPATH': '',
    }

    try:
        _log('  running isolated tools/diagnose.py --json ...')
        p1 = subprocess.run(
            [py_exe, '-s', os.path.join(out_dir, 'tools', 'diagnose.py'), '--json'],
            cwd=out_dir, env=clean_env, capture_output=True, text=True,
            encoding='utf-8', errors='replace', timeout=180,
        )
        if p1.returncode != 0:
            raise RuntimeError(f'Isolated diagnose failed (rc={p1.returncode}):\n{p1.stdout}\n{p1.stderr}')
        rep = json.loads(p1.stdout)
        if not rep.get('ok'):
            raise RuntimeError(f'Isolated diagnose reported ok=False: {rep}')
        exe_got = os.path.normcase(os.path.abspath(rep['deps']['executable']))
        exe_want = os.path.normcase(os.path.abspath(py_exe))
        if exe_got != exe_want:
            raise RuntimeError(f'Isolated executable mismatch: got {exe_got}, want {exe_want}')
        _log(f'  diagnose PASS (python={rep["deps"]["python_version"]}, ir={rep["ir"]["total_size_mb"]} MB, model={rep["model"]["size_mb"]} MB)')

        _log('  running isolated host-assets + MockLiveEngine + BridgeApp smoke ...')
        inline = (
            'import os, sys\n'
            'root = os.getcwd()\n'
            'sys.path.insert(0, root)\n'
            'from runtime.patch import OVLiveEngine, MockLiveEngine\n'
            'from server.bridge import BridgeApp\n'
            'eng = OVLiveEngine(base_dir=root)\n'
            'eng._ensure_host_assets()\n'
            'assert eng._model is not None and eng._torch_hift is not None\n'
            'm = MockLiveEngine()\n'
            'm.load()\n'
            'b = BridgeApp(m)\n'
            'assert b is not None\n'
            'print("ISOLATED_HOST_SMOKE_OK")\n'
        )
        p2 = subprocess.run(
            [py_exe, '-s', '-c', inline],
            cwd=out_dir, env=clean_env, capture_output=True, text=True,
            encoding='utf-8', errors='replace', timeout=180,
        )
        if p2.returncode != 0 or 'ISOLATED_HOST_SMOKE_OK' not in p2.stdout:
            raise RuntimeError(f'Isolated host smoke failed (rc={p2.returncode}):\n{p2.stdout}\n{p2.stderr}')
        _log('  isolated host-assets (no flow.pt!) + MockLiveEngine + BridgeApp PASS')
    finally:
        shutil.rmtree(iso_appdata, ignore_errors=True)


def _create_zip(out_dir: str, zip_path: str):
    free_gb = shutil.disk_usage(os.path.dirname(os.path.abspath(zip_path))).free / (1024 ** 3)
    if free_gb < 60.0:
        raise RuntimeError(f'Insufficient disk space before zip: {free_gb:.1f} GiB free (< 60 GiB limit)')
    prefix = os.path.basename(os.path.normpath(out_dir))
    expected_files, expected_bytes = _dir_stats(out_dir)
    _log(f'creating ZIP_STORED archive {zip_path} ({expected_files} files, {expected_bytes/(1024**3):.2f} GiB)...')
    count = 0
    with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
        for root, _dirs, files in os.walk(out_dir):
            files.sort()
            for fn in files:
                full = os.path.join(root, fn)
                rel = os.path.relpath(full, out_dir).replace('\\', '/')
                zf.write(full, f'{prefix}/{rel}')
                count += 1
    if count != expected_files:
        raise RuntimeError(f'Zip entry count mismatch: {count} != {expected_files}')
    with zipfile.ZipFile(zip_path, 'r') as zf:
        names = [n for n in zf.namelist() if not n.endswith('/')]
        if len(names) != expected_files:
            raise RuntimeError(f'Zip verify count mismatch: {len(names)} != {expected_files}')
    zip_gb = os.path.getsize(zip_path) / (1024 ** 3)
    _log(f'zip created & count-verified: {count} entries, {zip_gb:.2f} GiB')


def build_package(src: str, assets: str, out_dir: str, zip_path: Optional[str] = None,
                  base_python: str = DEFAULT_BASE_PYTHON, overwrite: bool = False):
    src = os.path.abspath(src)
    assets = os.path.abspath(assets)
    out_dir = os.path.abspath(out_dir)

    if os.path.exists(out_dir):
        if not overwrite:
            raise FileExistsError(f'Output directory already exists (use --overwrite): {out_dir}')
        _log(f'removing existing {out_dir} ...')
        shutil.rmtree(out_dir)
    os.makedirs(out_dir, exist_ok=True)

    _log('1/7 copying runtime source code...')
    for d in ('app', 'runtime', 'server', 'extension'):
        _copy_tree(os.path.join(src, d), os.path.join(out_dir, d), ignore=_ignore_code)
    _copy_file(os.path.join(src, 'export', '__init__.py'), os.path.join(out_dir, 'export', '__init__.py'))
    _copy_file(os.path.join(src, 'export', 'upstream_load.py'), os.path.join(out_dir, 'export', 'upstream_load.py'))
    _copy_file(os.path.join(src, 'tools', '__init__.py'), os.path.join(out_dir, 'tools', '__init__.py'))
    _copy_file(os.path.join(src, 'tools', 'diagnose.py'), os.path.join(out_dir, 'tools', 'diagnose.py'))

    _log('2/7 copying third_party/LIVoice-Simul...')
    def _ignore_tp(cur: str, names: List[str]) -> set:
        skip = _ignore_code(cur, names)
        if os.path.normcase(cur) == os.path.normcase(os.path.join(assets, 'third_party', 'LIVoice-Simul')):
            for n in ('tests', '.dockerignore', '.gitattributes', '.gitignore', 'UPSTREAM_COMMIT'):
                if n in names:
                    skip.add(n)
        return skip
    _copy_tree(
        os.path.join(assets, 'third_party', 'LIVoice-Simul'),
        os.path.join(out_dir, 'third_party', 'LIVoice-Simul'),
        ignore=_ignore_tp,
    )

    _log('3/7 assembling lossless slimmed models/LIVoice-Simul-4B...')
    _build_slimmed_model(
        os.path.join(assets, 'models', 'LIVoice-Simul-4B'),
        os.path.join(out_dir, 'models', 'LIVoice-Simul-4B'),
    )
    src_bgsep = os.path.join(assets, 'models', 'bgsep')
    if os.path.isdir(src_bgsep):
        for fn in ('htdemucs_core.xml', 'htdemucs_core.bin'):
            sf = os.path.join(src_bgsep, fn)
            if os.path.isfile(sf):
                _copy_file(sf, os.path.join(out_dir, 'models', 'bgsep', fn))
        _log('  copied models/bgsep/htdemucs_core.{xml,bin}')

    _log('4/7 copying production OpenVINO IRs...')
    for name in PROD_IR_DIRS:
        s = os.path.join(assets, 'ir', name)
        if not os.path.isdir(s):
            raise FileNotFoundError(f'Missing production IR directory: {s}')
        _copy_tree(s, os.path.join(out_dir, 'ir', name), ignore=_ignore_code)
        _log(f'  copied ir/{name}')

    _log('5/7 building self-contained portable Python 3.11 runtime...')
    _build_portable_python(base_python, os.path.join(assets, '.venv_rt'), os.path.join(out_dir, 'python'))

    _log('6/7 writing launchers & customer documentation...')
    _write_launchers(out_dir)
    # Write docs first with placeholder stats, then update final exact file/byte counts
    _write_docs(out_dir, 0, 0)
    total_files, total_bytes = _dir_stats(out_dir)
    _write_docs(out_dir, total_files, total_bytes)

    _log('7/7 running fail-closed cleanliness gate & isolated runtime verification...')
    errs = scan_package_cleanliness(out_dir)
    if errs:
        raise RuntimeError('Cleanliness gate FAILED:\n  - ' + '\n  - '.join(errs))
    _log('  cleanliness gate PASS (0 errors)')
    _verify_isolated_runtime(out_dir)
    n_clean = _strip_pycache(out_dir)
    if n_clean:
        _log(f'  removed {n_clean} post-smoke __pycache__/.pyc entries')
    # Re-write final exact stats after stripping pycache
    total_files, total_bytes = _dir_stats(out_dir)
    _write_docs(out_dir, total_files, total_bytes)
    errs_after = scan_package_cleanliness(out_dir)
    if errs_after:
        raise RuntimeError('Post-smoke cleanliness gate FAILED:\n  - ' + '\n  - '.join(errs_after))

    final_files, final_bytes = _dir_stats(out_dir)
    _log(f'PACKAGE READY: {out_dir} ({final_files} files, {final_bytes/(1024**3):.2f} GiB)')

    if zip_path:
        _create_zip(out_dir, os.path.abspath(zip_path))

    free_gb = shutil.disk_usage(out_dir).free / (1024 ** 3)
    _log(f'DONE. C:/target free space: {free_gb:.2f} GiB')
    return {'out_dir': out_dir, 'zip_path': zip_path, 'files': final_files, 'bytes': final_bytes}


def _strip_pycache(root_dir: str) -> int:
    removed = 0
    for root, dirs, files in os.walk(root_dir, topdown=False):
        for fn in files:
            if fn.lower().endswith(('.pyc', '.pyo')):
                try:
                    os.remove(os.path.join(root, fn))
                    removed += 1
                except OSError:
                    pass
        for d in dirs:
            if d == '__pycache__':
                p = os.path.join(root, d)
                try:
                    shutil.rmtree(p)
                    removed += 1
                except OSError:
                    pass
    return removed


def refresh_docs(out_dir: str, zip_path: Optional[str] = None):
    out_dir = os.path.abspath(out_dir)
    if not os.path.isdir(out_dir):
        raise FileNotFoundError(f'Package directory not found: {out_dir}')
    _log(f'refreshing customer docs in {out_dir} ...')
    n_clean = _strip_pycache(out_dir)
    if n_clean:
        _log(f'  removed {n_clean} runtime __pycache__/.pyc entries')
    _write_docs(out_dir, 0, 0)
    total_files, total_bytes = _dir_stats(out_dir)
    _write_docs(out_dir, total_files, total_bytes)
    errs = scan_package_cleanliness(out_dir)
    if errs:
        raise RuntimeError('Cleanliness gate FAILED:\n  - ' + '\n  - '.join(errs))
    _log('  cleanliness gate PASS (0 errors)')
    final_files, final_bytes = _dir_stats(out_dir)
    _log(f'DOCS REFRESHED: {out_dir} ({final_files} files, {final_bytes/(1024**3):.2f} GiB)')
    if zip_path:
        _create_zip(out_dir, os.path.abspath(zip_path))
    free_gb = shutil.disk_usage(out_dir).free / (1024 ** 3)
    _log(f'DONE. C:/target free space: {free_gb:.2f} GiB')
    return {'out_dir': out_dir, 'zip_path': zip_path, 'files': final_files, 'bytes': final_bytes}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description='Build LIVoice-Simul MVP customer package')
    ap.add_argument('--src', required=True, help='livoice_ov_src path')
    ap.add_argument('--assets', required=True, help='livoice_ov path (models/ir/.venv_rt/third_party)')
    ap.add_argument('--out', required=True, help='Output package directory')
    ap.add_argument('--zip', dest='zip_path', default=None, help='Optional output .zip archive path')
    ap.add_argument('--base_python', default=DEFAULT_BASE_PYTHON, help='Base Python 3.11 directory')
    ap.add_argument('--overwrite', action='store_true')
    ap.add_argument('--refresh_docs_only', action='store_true', help='Regenerate docs, scan cleanliness, and re-zip existing --out')
    args = ap.parse_args(argv)
    if args.refresh_docs_only:
        refresh_docs(out_dir=args.out, zip_path=args.zip_path)
        return 0
    build_package(
        src=args.src,
        assets=args.assets,
        out_dir=args.out,
        zip_path=args.zip_path,
        base_python=args.base_python,
        overwrite=args.overwrite,
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
