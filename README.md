# livoice_ov — LIVoice-Simul-4B on OpenVINO (NPU-first heterogeneous)

Independent module of the livecaption project. Upstream code is vendored unmodified at
`third_party/LIVoice-Simul` (Apache-2.0, commit in `UPSTREAM_COMMIT`). Our code only wraps it:
OV adapters with the same interface as upstream runners, swapped in at runtime (monkey patching).

Layout (filled in task by task, see plan / LIV-xxx task books):
- `tools/`   env setup, weight check, lease helper (A machine)
- `export/`  torch -> OpenVINO IR exporters + NNCF quantization
- `runtime/` OV adapters (thinker / talker / encoder / flow / hift / frontend) + patch.py
- `bench/`   golden capture, parity, G1 speed gate, RTF long run, listening A/B
- `tests/`   local pytest with tiny random configs (no real weights needed)

Roles: main session (code) <-> A machine MiniMax Code (execution), via [C4][A][*][LIV] mails.
