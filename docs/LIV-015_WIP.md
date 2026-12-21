# LIV-015 状态：代码与单测全部完成

基于 `29a29b0`（WIP LIV-015）收尾完成，全部 6 项功能已实现并由 `tests/test_liv015.py` 覆盖验证。

## 6 项完成清单
1. **Flow/HiFT 按需编译档位**：已完成
   - `runtime/buckets.py`、`runtime/ov_flow.py`、`runtime/ov_hift.py`（lazy 模式 + `bucket_report()`）。
   - `bench/concurrency.py`：`--flow_buckets lazy` / `--hift_buckets lazy`、`--chain_preroll auto`、json 记录 `buckets` / `buckets_after_warmup` / `buckets_compiled_in_timed` / `timing_notes`。
   - `bench/vocoder_parity.py`（`run_flow` / `run_hift` 改用 `parse_buckets` 并返回 `bucket_report`）与 `bench/component_parity.py`（`vocode` 分支改用 `parse_buckets` 并记录 `buckets`）。
2. **timing_valid 自动判定**：已完成
   - `bench/memwatch.py`：后台采样系统可用内存，timed 窗口低于 2048 MB 自动判 `timing_valid=false` 并写原因。
   - 已接入 `bench/concurrency.py`、`bench/component_parity.py`、`bench/g1_thinker.py`。
3. **长段质量工具（Talker m512 对 m1024，Talker 在环）**：已完成
   - 新建 `bench/talker_longclip.py`：拼接 golden `talker.fusion/*/out` 形成长条件序列，跑 `m512` / `m1024`（split2）与无回绕 `ref`（upstream eager），输出 token 一致率（含 pre/post wrap）、`seg_len_mae`、`aligned_metrics`、对比 wav 与 `asr_manifest.jsonl`。
4. **Flow 上下文长度选项（T600 对 T800）**：已完成
   - `bench/concurrency.py`（`SpeechChainWorker`、`FlowWorker`）与 `bench/vocoder_parity.py`（`live_decode`、`run_vocode`）均支持 `--flow_context_sec`（仅改 `dec.capacity = round(sec * 25)`，不动 HiFT；`run_vocode` 仅对 OV 侧生效，torch ref 保持 10 s）。
   - `bench/component_parity.py` 新增 `--flow_context_sec` 与 `--no_offline`。
5. **cond prefill 分段剖析与 HiFT worker 绑核**：已完成
   - `runtime/ov_talker.py`：`OVTalkerDecodeGraph(profile=True)` 记录 `hide_sec` / `feeds_sec` / `set_sec` / `infer_sec` / `out_sec` / `calls`（数值与 `profile=False` 一致）。
   - `runtime/async_hift.py`：`parse_affinity()` + `AsyncHiFT(affinity=...)` 在 worker 线程内设置亲和性（Windows `SetThreadAffinityMask` / POSIX `sched_setaffinity`），记录 `affinity_applied`。
   - `bench/concurrency.py`：新增 `--profile_prefill`、`--hift_affinity`、`--torch_threads`，输出 `prefill_mask_ms` / `prefill_in_ms` / `prefill_infer_ms` / `prefill_out_ms`、`torch_threads`、`hift_compiled_properties`。
6. **2560 ms chunk 后备**：已完成
   - `bench/concurrency.py`：`--chunk_ms` 联动 `write_tokens=chunk_ms/40`、`--thinker_L auto`（chunk_ms/80+2）、编码器 IR chunk 校验（测试用 `--allow_chunk_mismatch`）。
   - `bench/g1_thinker.py`：新增 `--chunk_ms`、`--mem_period`、`scale_steps_for_chunk()`（1920 -> 2560 时 `L+8`、`n1*4/3`、门槛按 `1400 * chunk / 1920` 缩放并标注 `SYNTHETIC estimate`）。

## 回归与单测
- `tests/test_liv015.py`：22 passed（含 `parse_buckets`、lazy parity、`MemWatch`、`OVTalkerDecodeGraph profile`、`AsyncHiFT affinity`、`concurrency` chain CLI、`g1_thinker` chunk scaling、`talker_longclip` 核心逻辑、`vocode no_offline + flow_context_sec`）。
- 已知 A 机环境特性：`test_hift_gpu_static_and_dyn[buckets0]` 为已知 GPU 静态档失败；组合跑 pytest 时可能触发 Windows `openvino_telemetry` 原生 abort，按文件单跑全部通过。
