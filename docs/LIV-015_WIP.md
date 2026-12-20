# LIV-015 交接（WIP，基于 1c8b98f，WIP 提交 51b3cf0）

中途停下，代码未完成，本地测试也没跑完。任务卡 DRAFT_LIV-015.md 和 zip 都还没做。

## 6 项进度
1. **Flow/HiFT 按需编译档位**：大部分完成
   - runtime 和 bench.concurrency 已做。
   - vocoder_parity、component_parity 未接（见下一步）。
   - 没有新增单测。
2. **timing_valid 自动判定**：部分完成
   - bench.concurrency 已做。
   - bench/component_parity.py 未接。
   - 没有新增单测。
3. **长段质量工具**（Talker m512 对 m1024，Talker 在环）：未开始。
4. **Flow 上下文长度选项**（T600 对 T800）：未开始。
5. **cond prefill 分段计时、HiFT worker 绑核**：未开始。
6. **2560 ms chunk 后备**：部分完成
   - concurrency 已加 --chunk_ms 联动。
   - G1 replay（bench/g1_thinker.py）未改。
   - 可行性已调研完，结论见文末。

## 新增 / 改动文件
- **runtime/buckets.py**（新）
  - parse_buckets 解析档位参数：None 表示 meta 全档预编译（旧默认）；dyn；lazy；lazy 加候选；显式列表。
  - bucket_report 输出 mode、candidates、compiled、compile_sec、on_demand_compiles、lazy_compiles、calls_by_bucket、cpu_fallback。
- **runtime/ov_flow.py、runtime/ov_hift.py**
  - 构造参数新增 lazy=False，buckets 也可直接写 'lazy' 或 ['lazy', 800]。
  - lazy 模式下，候选档在首次用到时才编译，记入 stats['on_demand_compiles']。
  - 超出最大档仍按 bucket_step 上取整编译，记入 lazy_compiles，语义不变。
  - 新增 bucket_report()。
- **bench/memwatch.py**（新）
  - MemWatch：后台线程每 0.2 s 采样系统可用内存（Windows 用 GlobalMemoryStatusEx），按命名窗口（run / timed）记录最小值。
  - apply(res, watch, arg)：timed 窗口最小值低于 2048 MB 时 timing_valid=false 并写原因；否则沿用 --timing_valid。
  - 写入 json 的字段：timing_valid_arg、timing_valid_reason、min_sys_avail_mb、min_sys_avail_mb_run、memwatch。
- **bench/concurrency.py**
  - --flow_buckets / --hift_buckets 支持 lazy [候选]。
  - --chain_preroll（auto：lazy 时先跑够填满 Flow 上下文的 WRITE 数，把稳态档位编译掉）。
  - json 新增 buckets（各组件已编译集合）、buckets_after_warmup、buckets_compiled_in_timed、timing_notes。
  - 计时窗口内的内存监视与自动 timing_valid。
  - --chunk_ms 联动：--write_tokens 默认 chunk_ms/40；flow worker 新 token 数；hift worker 块长 chunk_ms/20。
  - --thinker_L N|auto（auto=chunk_ms/80+2，1920 为 26，2560 为 34）。
  - encoder IR 的 chunk_ms 与 --chunk_ms 不一致时停下；--allow_chunk_mismatch 可放行，只给测试用。
- **tests/test_concurrency.py**：paced 测试加了 --allow_chunk_mismatch（tiny encoder 是 160 ms，测试用 400 ms 节拍）。

## 接手后的下一步（按顺序）
1. **跑测试**：`.venv\Scripts\python -m pytest -q tests`，先看 test_concurrency、test_flow_hift_tiny、test_liv011、test_liv013 是否全过。
2. **补单测**（新建 tests/test_liv015.py，只用 CPU）：
   - parse_buckets 各种写法。
   - OVFlow 和 OVHiFT 的 lazy 模式：构造后 compiled 为空，首次调用后只有用到的档，输出与 eager 相同。
   - MemWatch.judge 在低于和不低于 2048 时的判定。
   - concurrency chain 带 --flow_buckets lazy：json 有 buckets.flow.compiled，chain_preroll 大于 0。
3. **component_parity 接入**：照 concurrency 的写法接 MemWatch 和 apply（timed 窗口包住计时段），vocode 分支的 buckets 用 parse_buckets 解析。vocoder_parity 的 run_flow/run_hift 目前把 buckets 转成 int，碰到 'lazy' 会出错，要改为 parse_buckets。
4. **第 4 项**：SlidingSpeechDecoder 的 capacity = round(context_sec × 25)，它同时决定 HiFT 的上下文。
   - 只改 Flow：构造后设 dec.capacity。
   - T600 约对应 --flow_context_sec 7.9（2 s prompt + 48 token + 3 lookahead）；8.0 会得到 602 帧，落到 800 档。
   - 加到 concurrency 的 chain（SpeechChainWorker）和 vocoder_parity 的 live_decode。
   - 质量对比：同一组 token 分别用 context 10 和 7.9 做 live 解码，与 ref 比 mel/env/F0。
5. **第 5 项**：在 ov_talker 的 _piece 加可选 profile。
   - 分段计时：feeds 构建（含 _hide_later）、set_tensor、start_async+wait、取输出，存入 stats。
   - TalkerWorker.cond_prefill 取增量，记 prefill_mask_ms、prefill_in_ms、prefill_infer_ms、prefill_out_ms。
   - AsyncHiFT 加 affinity 参数（worker 线程内 SetThreadAffinityMask），另加 --torch_threads。
   - json 里记 HiFT 已编译模型的实际 INFERENCE_NUM_THREADS / SCHEDULING_CORE_TYPE（compiled.get_property）。
   - --hift_config 已经作用在同一个 OVHiFT 上，异步时同样生效。
6. **第 3 项**：长段工具 bench/talker_longclip.py。
   - 输入：golden 或上游结果 jsonl 拼接成 30 s 以上的语音 token 条件序列。
   - m1024 和 m512（split2），另加一个不回绕的大环 upstream-exact 参考。
   - 指标：token 一致率；vocoder_parity.aligned_metrics；输出 wav 和 asr_manifest（A 不跑 ASR）。
7. **第 6 项 G1**：g1_thinker 加 --chunk_ms。
   - 1920 的 golden 只能做合成估算（L 加 8，n1 乘 4/3），门槛按 1400×chunk/1920 缩放，并标注为估算。
   - 真实值要在 A 上跑 `bench.golden --chunk_ms 2560` 重录 golden（CPU torch，耗时长）。
8. **任务卡**：最后写 DRAFT_LIV-015.md 和 zip（git archive bench/export/runtime/tests/tools）。
   - 用户新裁定：Flow INT8 作为 chain 主测速候选（J + INT8 + LIV-014 最佳 HiFT 线程设置，1920 与 2560 各一臂）；异步 HiFT 保留为主线；不做 dGPU（不加 GPU.1）。
   - 格式：无尖括号；无 SHA；A 不做 ASR；正文不超过 15 KB；计时步一律 machine_lock.py run。

## 2560 ms 可行性（调研结论）
- **上游支持，无需重训**：infer_offline.py 的 --chunk_ms 可选 640/1280/1920/2560，README 也写明支持。但发布权重最后一次微调用的是 1920（3×640），2560 没有评测，准确率和 WAIT/WRITE 行为要实测。
- **encoder**：IR 的 chunk 是固定的，要重新导出：`python -m export.export_encoder --model_dir M --out ir\encoder_c2560 --chunk_ms 2560`。每块 256 mel 帧、32 个 adapter token。
- **Thinker**：IR 不用重新导出。每块前向 L 为 33/34，用现有 L10/L1 拼。如果要提速，可以用 --lens 1 11 重新导出，但 NPU 编译代价高。
- **Talker / Flow / HiFT**：IR 都不用改；每次 WRITE 约 64 个 token。
- **golden**：不能从 1920 推导，要用 --chunk_ms 2560 重新录制。
