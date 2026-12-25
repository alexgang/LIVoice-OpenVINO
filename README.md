# LIVoice-OpenVINO (`v1.3.0`)

**LIVoice-Simul-4B on Intel Core Ultra (NPU + Arc iGPU + CPU) with OpenVINO 2026.5.1**

基于 **OpenVINO 2026.5.1** 的腾讯 **LIVoice-Simul-4B** 端到端实时同声传译系统，支持在 Intel Core Ultra（NPU + Intel Arc 集显 + CPU）平台上**完全离线本地运行**。上游代码保持原样位于 `third_party/LIVoice-Simul`（Apache-2.0），本仓库仅提供 OpenVINO 导出、异构推理运行时适配、桌面端 GUI、HTTP/WebSocket 桥接服务、Edge/Chrome MV3 扩展以及便携部署打包工具。

---

## 核心特性（v1.3.0）

- **5 模块异构推理与一键自动测速**：支持为 `Encoder`、`Thinker`、`Talker`、`Flow`、`HiFT` 独立分配 `NPU` / `iGPU (GPU.0)` / `CPU`（内置 `Panther Lake 最优`、`集显 + CPU`、`全 CPU` 预设），并提供约 5–10 秒的轻量自动测速推荐（`runtime/auto_tune.py`、`POST /api/auto_tune`）。
- **全设备 OpenVINO 编译缓存**：默认开启 `NPU`、`GPU.0` 与 `CPU` 的 `CACHE_DIR`（`OPTIMIZE_SIZE` 模式，存放在 `%LOCALAPPDATA%\LIVoiceOV\{npu_cache,gpu_cache,cpu_cache}`），二次启动大幅缩短编译时间。
- **10 种双向同声传译语向**：`en2zh` / `zh2en` / `zh2ja` / `ja2zh` / `zh2ko` / `ko2zh` / `en2ja` / `ja2en` / `en2ko` / `ko2en`。
- **4 级异步流式管线与稳定性保护**：`Encoder` / `Thinker` / `Talker+Flow` / `HiFT` 解耦流水执行，配合空闲态异步 `GPUKeepAlive`、DualThinker 双缓冲交接、Talker 塌缩/复读/静电噪声护栏、以及播放端自适应倍速追赶。
- **桌面端 GUI（`app/gui.py`）**：零额外驱动 Windows WASAPI 系统声音回环采集、耳机优先默认输出、左右声道原音/配音物理隔离（防数字自回环）、实时悬浮字幕与 `--bridge` 引擎复用模式。
- **Edge/Chrome MV3 扩展与桥接（`extension/` + `server/bridge.py`）**：支持「当前标签页 / 系统声音 / 麦克风 / 本地音频文件」4 种输入源，提供实时 5 模块加载状态、声道隔离与局域网模式（`--lan`）。
- **保留背景音 BGM 分离（一期）**：基于 OpenVINO `htdemucs_core`（`f32`，默认 `CPU ANY_CORE, 4 线程` 防 `GPU.0` 争抢与内存溢出），将立体声背景音乐（`0x04`）与带时间戳译文配音（`0x05`）按固定延迟 `D`（默认 `12 s`，可选 `8/10/12/15 s`）对齐回贴，配音期间自动压低背景音 `-4 dB`。
- **画面延后对齐（二期，独立延迟播放器 `extension/player.html`）**：基于 **WebCodecs**（`VP8` 优先、`1280×720 @ 15 fps`、缩放前 `encodeQueueSize <= 4` 背压保护 `GPU.0`、关键帧安全环形缓冲、单帧防雪崩绘制与严格 `VideoFrame.close()` 回收），在**同一个 48 kHz `AudioContext` 时钟（`t0 + t_start + D`）**上同步延迟视频画面、延迟原声、分离 BGM（可选）、带时间戳译文配音（`0x05`）与延迟字幕，支持全屏观看（含字幕）及 `setSinkId` 耳机独立配音输出。

---

## 目录结构

```text
LIVoice-OpenVINO/
├── app/                桌面端 GUI 与零依赖 Windows 音频 I/O（WASAPI / WinMM / BGM 混音）
├── server/             aiohttp HTTP + WebSocket 同传桥接服务（支持 0x01–0x05 二进制协议）
├── extension/          Edge / Chrome MV3 扩展（含独立延迟视频播放器 player.html）
├── runtime/            OpenVINO 5 模块异构推理适配、设备配置、异步保活、自动测速与 BGM 分离
├── export/             PyTorch -> OpenVINO IR 导出与 NNCF 量化脚本
├── bench/              精度对拍、G1 速度门槛、并发稳态与端到端评测工具
├── tools/              环境与模型自检（diagnose.py）、便携包构建器（build_mvp_package.py）等
├── tests/              本地 pytest 单元/集成测试与扩展 Node.js 测试（无需真实权重）
└── third_party/        上游开源代码 LIVoice-Simul（Apache-2.0，原样保留）
```

> 注：模型权重（`models/`）、OpenVINO IR（`ir/`）、运行结果（`results/`）与虚拟环境（`.venv*/`）均在 `.gitignore` 中排除，不会提交到仓库。

---

## 快速开始

### 1. 运行单元测试（无需真实模型权重）

```powershell
python -m pytest -q tests/test_liv_app_ext.py tests/test_liv021.py tests/test_bg_separator.py tests/test_video_delay.py
```

### 2. 启动桌面端 GUI

```powershell
python -m app.gui
# 或开启调试/无自动加载/复用桥接模式：
python -m app.gui --bridge --no-autoload
```

### 3. 启动浏览器插件桥接服务并加载扩展

```powershell
python -m server.bridge --host 127.0.0.1 --port 8765
# 无权重演示模式：--mock；允许局域网访问：--lan；关闭启动预加载：--no-preload
```

在 Edge（`edge://extensions`）或 Chrome（`chrome://extensions`）开启「开发人员模式」，点击「加载解压缩的扩展」，选择本仓库的 `extension/` 目录即可使用（快捷键 `Ctrl+Shift+L`）。

### 4. 构建 Windows 绿色便携客户包

```powershell
python tools/build_mvp_package.py --src <源码目录> --assets <资产目录> --out <输出目录> --zip <输出压缩包> --overwrite
```

---

## Key Features (English Summary)

- **Heterogeneous 5-Module OpenVINO Inference**: Independently assign `Encoder`, `Thinker`, `Talker`, `Flow`, and `HiFT` across Intel `NPU`, `iGPU (GPU.0)`, and `CPU`, with built-in presets and a 5–10 s auto-tune benchmark.
- **Full-Device Compile Caching**: Automatic `CACHE_DIR` (`OPTIMIZE_SIZE`) for `NPU`, `GPU.0`, and `CPU` stored under `%LOCALAPPDATA%\LIVoiceOV`.
- **4-Stage Async Streaming Pipeline**: Overlaps Encoder, Thinker, Talker+Flow, and CausalHiFT with idle-only async `GPUKeepAlive`, DualThinker handoff, collapse/repeat/noise guards, and adaptive playback catch-up.
- **Desktop GUI & Edge/Chrome MV3 Extension**: 10 bidirectional language pairs (`en`/`zh`/`ja`/`ko`), zero-dep Windows WASAPI loopback, headphone-first routing, and L/R stereo channel isolation.
- **BGM Separation (Phase 1)**: Streaming OpenVINO `htdemucs_core` (`f32`, CPU 4-thread default) aligns stereo BGM (`0x04`) and timestamped dubbing (`0x05`) at configurable delay `D` (`8/10/12/15 s`) with `-4 dB` ducking.
- **Delayed Video Alignment (Phase 2)**: Standalone WebCodecs player (`extension/player.html`, `VP8` 720p@15fps default) locks delayed video, original audio, optional BGM, translated dubbing, and subtitles onto one single 48 kHz `AudioContext` clock (`t0 + t_start + D`).

---

## 致谢与许可

- **LIVoice-Simul-4B** (Tencent) — Apache License 2.0（详见 `third_party/LIVoice-Simul/LICENSE`）
- **Fun-CosyVoice3** — Acoustic Flow Matching DiT & CausalHiFT 声码器架构
- **Demucs (`htdemucs`)** — MIT License
- **OpenVINO Runtime** (Intel) — Apache License 2.0
