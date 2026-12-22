# LIVoice-Simul 桌面 GUI 与浏览器插件使用说明

> 本套件参考 LiveCaption 与 EXT 的工程经验构建，完全独立于 LiveCaption/EXT 目录；核心特性是 **Encoder / Thinker / Talker / Flow / HiFT 五个模块均可在界面或配置中独立选择推理设备**，以便在不同硬件（Panther Lake / 无 NPU 核显本 / 纯 CPU）上实现最优部署。

## 1. 启动桌面 GUI

```powershell
# 推荐：使用带 aiohttp 的运行环境（同时支持内置浏览器插件 WS 桥接）
app\launch_gui.bat

# 或命令行指定无权重演示模式（用于 UI / 音频 / 插件联调）
.venv_rt\Scripts\python.exe -m app.gui --mock --bridge
```

### 桌面端主要功能
- **硬件预设**：一键切换 `Panther Lake 最优 (推荐)`、`集显 + CPU (无 NPU 机型)`、`全 CPU 兼容模式`。
- **5 模块独立设备配置**：
  - `Encoder (Voxtral)`：可选设备 + CPU 核类型（推荐 `ECORE_ONLY`）
  - `Thinker (Qwen3.5-4B)`：可选设备 + `NPU Turbo`
  - `Talker (0.6B)`：可选设备 + `GPU 高优先级`
  - `Flow (CosyVoice3 DiT)`：可选设备 + `Flow 上下文(s)`（推荐 `7.4`）
  - `HiFT (声码器)`：可选设备 + CPU 核类型（推荐 `PCORE_ONLY`）+ `异步 HiFT`
- **即时校验与安全回退**：选择不支持的组合（如 Flow/HiFT 放 NPU）会立即提示并自动回退到可用设备。
- **音频输入/输出**：支持零依赖 Windows 麦克风实时采音（WinMM）、本地 `.wav/.flac` 实时/快速回放、24 kHz 扬声器播放、音量调节与输出 WAV 保存。
- **悬浮置顶字幕窗**：支持字号调节与实时滚动显示。
- **共享浏览器插件桥接**：勾选「启用浏览器插件 WS 桥接」即可复用同一个已加载引擎服务 Edge/Chrome 插件。

## 2. 启动独立桥接服务 + 安装浏览器插件

### 启动桥接服务
```powershell
app\launch_bridge.bat              # 真实 OV 引擎，仅监听 127.0.0.1:8765
app\launch_bridge.bat --lan        # 允许同局域网访问（监听 0.0.0.0:8765）
app\launch_bridge.bat --mock       # 无权重演示模式
```

### 在 Edge / Chrome 中加载插件
1. 打开 `edge://extensions`（或 `chrome://extensions`）。
2. 开启 **开发人员模式**。
3. 点击 **加载解压缩的扩展**，选择本仓库下的 `extension` 目录。
4. 在播放视频的标签页点击扩展图标（快捷键 `Ctrl+Shift+L`）：
   - 确认「桥接服务」地址（默认 `http://127.0.0.1:8765`）；
   - 展开 **「推理设备配置（5 模块独立可配）」** 可直接读取/修改/应用 `Encoder / Thinker / Talker / Flow / HiFT` 的推理设备、核类型与异步 HiFT 开关；
   - 点击 **「开始同传」** 即可抓取标签页音频、实时压低原声、叠加页内可拖拽译文字幕并播放 24 kHz 同传配音。

## 3. 不同硬件推荐摆放

| 硬件形态 | Encoder | Thinker | Talker | Flow | HiFT | 核隔离 / 备注 |
|---|---|---|---|---|---|---|
| **Panther Lake (NPU+iGPU+混合核)** | `CPU` | `NPU` | `GPU.0` | `GPU.0` | `CPU` | Encoder `ECORE_ONLY` + HiFT `PCORE_ONLY` 异步 + `NPU Turbo` + `GPU 高优先级` |
| **无 NPU 机型 (iGPU+CPU)** | `CPU` | `GPU.0` | `GPU.0` | `GPU.0` | `CPU` | Thinker 自动切 `thinker_v5sf`（若存在） |
| **纯 CPU 兼容模式** | `CPU` | `CPU` | `CPU` | `CPU` | `CPU` | 低速验证与功能调试 |

配置文件默认持久化至 `%LOCALAPPDATA%\LIVoiceOV\config.json`（桌面 GUI 与浏览器插件共用同一份配置）。

## 4. 注意事项
- HiFT 在 GPU 上会强制使用 `f32`（避开 Snake f16 NaN）；建议固定放 CPU + `PCORE_ONLY`。
- Flow 与 HiFT 不支持 NPU（系统会自动回退）。
- 同一时间仅允许一个会话连接桥接服务；运行期间切换设备会返回 HTTP `409`，请先停止会话后再应用新配置。
