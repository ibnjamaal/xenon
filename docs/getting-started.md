# Getting started

## 0. What you need

- Linux (built and verified on Ubuntu with an AMD Strix Halo laptop; anything
  with x86-64 works)
- Python ≥ 3.10
- ~2 GB disk for a smoke-test model; more for real ones
- For GPU acceleration: an AMD GPU (Vulkan via Mesa RADV is the easiest path —
  no ROCm install needed) or NVIDIA (CUDA), or just CPU

## 1. Build the engine (xenon-engine)

xenon drives **xenon-engine** — its own inference core (KV pool, branch
resume, disk tier, streaming) built on llama.cpp's open kernels. One engine
process per model, standard GGUF weights.

```bash
scripts/build-xenon-engine.sh --backend vulkan --prefix ~/.xenon
```

Flags: `--backend vulkan` (default; AMD iGPU/dGPU via Mesa, incl. Strix
Halo, no ROCm needed), `--backend hip` (ROCm — needs `hipcc`,
`librocblas-dev`, `libhipblas-dev`; Ubuntu packages them), `--backend cpu`,
`--backend cuda`. The script shallow-clones llama.cpp into
`~/workspace/xenon/llm-src` (override with `XENON_LLAMA_SRC`), builds, and —
with `--prefix` — installs the binary to `~/.xenon/bin/xenon-engine`.

Verify the engine before going further:

```bash
~/.xenon/bin/xenon-engine --version
```

## 2. Install xenon

```bash
scripts/install.sh            # plain (xenon backend only)
scripts/install.sh --npu      # also installs tokenizers for the NPU bridge
```

This creates a venv at `~/.xenon/venv` and installs the package into it.

## 3. Fetch a model

Any GGUF works. For a first smoke test, take something tiny:

```bash
scripts/fetch-model.sh ~/models/SmolLM2-135M-Instruct-Q8_0.gguf \
    bartowski/SmolLM2-135M-Instruct-GGUF SmolLM2-135M-Instruct-Q8_0.gguf
```

For a real daily driver, any instruct GGUF in the size your RAM/GPU allows
(e.g. a 4B Q4_K_M is ~2.5 GB). Gated repos: `export HF_TOKEN=*** first.

## 4. Write the registry

Copy `examples/models.yaml` to `models.yaml` and edit paths. Minimal example:

```yaml
server:
  host: 127.0.0.1
  port: 8731

engines:
  xenon_engine: /home/YOU/.xenon/bin/xenon-engine

eviction:
  enabled: true
  max_loaded: 2

models:
  - id: small-chat
    backend: xenon
    task: chat
    path: /home/YOU/models/SmolLM2-135M-Instruct-Q8_0.gguf
    ctx_size: 8192
    gpu_layers: 999        # full offload; omit or lower on CPU-only boxes
```

Validate it (prints the registry, changes nothing):

```bash
~/.xenon/venv/bin/xenon check -c models.yaml
```

## 5. Serve

```bash
~/.xenon/venv/bin/xenon serve -c models.yaml
```

Startup prints the registry and loads **nothing** — that's the design. Verify:

```bash
curl -s http://127.0.0.1:8731/health | jq '.models'
# "ready": []   <- cold start, as intended
```

## 6. First request (this is where the model loads)

```bash
curl -s http://127.0.0.1:8731/v1/chat/completions \
  -H 'Content-Type: application/json' -d '{
    "model": "small-chat",
    "messages": [{"role": "user", "content": "Say hi in one word."}],
    "max_tokens": 16
  }' | jq -r '.choices[0].message.content'
```

The first call pays the load time (a 135M model: seconds; a 4B model on
NVMe: tens of seconds — `engines.load_timeout_s` defaults to 900 s). Subsequent
calls are warm. Check residency any time:

```bash
curl -s http://127.0.0.1:8731/health | jq '.models.ready'
```

With `max_loaded: 2`, requesting a third registered model evicts the
least-recently-used one automatically — watch `/health` and the engine log
directory (`engines.engine_log_dir`, default `~/.xenon/logs`).

## 7. Embeddings

Register an embedding GGUF with `task: embedding` and call
`/v1/embeddings` — same lazy-load semantics.

## 8. (Optional) bridge a halogen NPU engine

See [npu-bridge.md](npu-bridge.md). Short version: run
`pip install "xenon[npu]"`, register models with `backend: npubridge`,
point `tokenizer_dir` at the engine's tokenizer folders, and the NPU side
models appear next to your GGUF models under the same API.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `xenon-engine not found` | build it (step 1) or set `engines.xenon_engine` to an absolute path |
| model load times out | check `~/.xenon/logs/<model-id>.log`; huge models on slow disks need a bigger `load_timeout_s` |
| `no GGUF at ...` | path in the registry is wrong or the download didn't finish (look for `.part` files) |
| Vulkan engine sees no GPU | `vulkaninfo --summary`; on some boxes you need `VK_ICD_FILENAMES` or the RADV mesa driver installed |
| port already in use | change `server.port`; each loaded model also takes a private ephemeral port (127.0.0.1 only) |
| 401 on every request | you set `server.api_key`; send `Authorization: Bearer <key>` |
