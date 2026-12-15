# qwen4srv

Minimal stdlib-only OpenAI-compatible server for the Qwen4 C engine.

Run from the repo root:

```sh
python3 server/qwen4_server.py \
  --model ~/colibri-models/qwen4-35b \
  --port 8080 --ctx 65536
```

Options: `--host` (default `127.0.0.1`), `--engine` (default `bin/qwen4`
relative to the repo root), `--lock-file` (exclusive `flock` around startup).
`QWEN4_MODEL_ID` overrides the served model id (default `qwen4-35b-a3b`).

Routes: `GET /health`, `GET /v1/health`, `GET /v1/models`,
`GET /v1/models/{id}`, `POST /v1/chat/completions` (streaming and
non-streaming). `GET /debug` serves the browser debug UI.

`/v1/chat/completions` supports text-only `tools` / `tool_choice` (function
calling), assistant `tool_calls` history and `tool` result messages. Calls are
emitted as standard OpenAI `tool_calls` with `finish_reason: "tool_calls"`. The
model's textual `<tool_call>` blocks are parsed into structured argument JSON;
streaming sends `tool_calls` deltas and suppresses the markup from content.

Modules:
- `proto.py` – line protocol encode/decode (`generate`, `token`, `done`, ...).
- `tokenizer.py` – local byte-level BPE tokenizer from `tokenizer.json`
  (Qwen4 split regex emulated with `unicodedata`; incremental UTF-8 detokenizer).
- `chat.py` – text-only Qwen4 chat template (thinking enabled, reasoning effort low).
- `engine.py` – `bin/qwen4` subprocess manager and generation lock.
- `openai.py` – request validation, prompt/history handling, stop sequences,
  response and SSE chunk construction.
- `serve.py` – `ThreadingHTTPServer` HTTP/1.1 endpoints.
- `main.py` – CLI startup, model/GGUF resolution, signal handling.

Engine invocation: `[bin/qwen4, "--model", <model_dir>, "--ctx", <ctx>]`.
Main GGUF is located via `gguf.json["gguf"]` (fallback: first recursively
sorted `*.gguf`) for diagnostics, while the engine receives the model directory.

Performance controls:

- `make bench-qwen4-64` runs the fixed prefill-64 / decode-64 benchmark
  (`bench/qwen4_decode.py` now defaults to the same shape).
- `QW4_PROFILE=1 bin/qwen4 ...` prints per-phase decode milliseconds per token
  to stderr (`profile hc=... moe_routed=...`); it is off by default.
- Lossy fast paths default to the measured-safe subset:
  - AVX-VNNI with per-32 int8 activations is enabled. `QW4_ACT_I8=0` disables
    it and restores the float-activation path.
  - Dense GDN projections are converted at load time to a per-32 asymmetric
    4-bit block format (`QW4_DENSE_Q4=gdn`, the default). `QW4_DENSE_Q4=0`
    keeps the original GGUF weights; `hc`, `hc+gdn`, and `all` are available
    but measured worse for quality (HC conversion is the sensitive part).
