# xenon

**An open-source, multi-model, OpenAI-compatible inference server with its
own engine.** Standard GGUF models served by **xenon-engine** — a purpose-built
inference core (resident KV pool, named conversation branches, disk-tier state,
stop-aware streaming) on llama.cpp's open kernels — plus an optional bridge to
the halogen NPU engine for AMD Strix Halo, and the part stock servers don't
give you: **lazy loading for every model, main LLM included.**

xenon is a clean-room replacement for the serving stack behind
[halogen-flash-server](https://github.com/peonist-ai) (peonist-ai), reverse
engineered from version 0.22.4: same idea (one OpenAI-compatible front, main
LLM on the GPU, small side models on the NPU, everything loaded on demand),
built entirely on open formats and open code. No proprietary checkpoint
format, no closed inference engine.

```
                    ┌────────────────────────────────────────────┐
  OpenAI / Anthropic│              xenon front                   │
  clients ────────▶ │  FastAPI: routing, auth, lazy-load manager │
                    │  + LRU eviction                             │
                    └───────┬────────────────────────┬───────────┘
                            │                        │
                     backend: xenon           backend: npubridge
                            │                        │
              one xenon-engine process       halogen-npu line protocol
              per model, standard GGUF       (GEN / EMB verbs) for NPU
              (CPU / Vulkan / HIP / CUDA)    side models (optional)
```

## Why

halogen 0.22.4 serves its main model from **HGN1 v2 checkpoints** — a
proprietary container (magic `HGN1`, tensor table, 64-byte-aligned entries)
holding **HT4** quantized weights (a Hess-transform/codebook scheme in the
EXL3 family) plus optional n-gram lookup tables and a drafter overlay. None
of it loads in Transformers, vLLM, or llama.cpp — by design. The engine
(`flash_serve`) and the NPU engine (`halogen-npu`, weights in `.hnpw`) are
closed binaries.

xenon keeps everything that makes that stack good and swaps the proprietary
parts for open ones:

| halogen 0.22.4 | xenon 0.2 |
|---|---|
| HGN1/HT4 checkpoints, `halogen quant` | **standard GGUF** (any quant llama.cpp supports) |
| closed `flash_serve` GPU engine | **xenon-engine** — own core: batch-1 single-flight decode, resident KV position pool, named branches with LRU + disk tier, stop-aware streaming; llama.cpp's open kernels underneath (CPU / Vulkan / HIP / CUDA) |
| closed `halogen-npu` engine + `.hnpw` | optional **npu bridge** speaking the engine's own line protocol (works with the real halogen-npu today) |
| one fixed main model per server | **any number of models, each lazy-loaded on first request, LRU-evicted under a budget** |
| KV pool / branches / disk cache | the same mechanics, reimplemented: position pool, branch resume, evicted state persisted to disk |
| OpenAI surface (chat, tools, embeddings, …) | engine-native OpenAI surface: `/v1/chat/completions` (streaming SSE, tool calls, reasoning deltas, grammar-constrained JSON), `/v1/embeddings`, `/tokenize`, `/detokenize` |
| `/v1/moderations` (qwen3guard on NPU) | prompt-driven moderation on any registered chat model |
| speculative drafter overlay | roadmap (see below) |
| `/v1/rerank`, `/v1/audio/*`, `/v1/images/*`, `/v1/systemone`, `/v1/responses`, `/v1/messages` | 501 + roadmap pointer (bridge covers rerank-free paths; see below) |

Full reverse-engineering notes (HGN1 layout, NPU wire protocol, engine
topology): [docs/halogen-reverse-engineering.md](docs/halogen-reverse-engineering.md).

## The lazy-load manager

Stock multi-model servers make you pick one model at startup. halogen lazy
loads its *NPU side models*; xenon generalizes that to **every** model:

- Nothing is resident at startup (unless you mark a model `preload`).
- The first request naming a model loads it — for `xenon` that means spawning
  a dedicated `xenon-engine` process for that GGUF on a private port and
  waiting for readiness; requests queue while it loads.
- When residency exceeds `eviction.max_loaded` (or the optional RAM budget),
  the least-recently-used model is unloaded — its process is terminated and
  memory freed. Models with in-flight requests are never evicted mid-request.
- `pin: true` models survive eviction; `preload: true` models warm at startup.
- `/health` shows exactly what is resident, what is cold, and what is loading.

One box can serve a 4B daily driver and a 0.6B side model and still evict the
side model when a big job needs the RAM — and load a third model on request.

## Install

Requirements: Linux, Python ≥ 3.10, and a build toolchain for the engine.
Vulkan works on AMD iGPUs (incl. Strix Halo) with no ROCm install; the HIP
backend needs ROCm (`hipcc`, `librocblas-dev`, `libhipblas-dev` — packaged
by Ubuntu and AMD alike).

```bash
git clone https://github.com/ibnjamaal/xenon.git
cd xenon

# 1) the engine (pick one backend)
scripts/build-xenon-engine.sh --backend vulkan --prefix ~/.xenon
#   or: --backend hip | cpu | cuda

# 2) the server
scripts/install.sh                 # add --npu only if you want the NPU bridge

# 3) a model to prove it
scripts/fetch-model.sh ~/models/SmolLM2-135M-Instruct-Q8_0.gguf \
    bartowski/SmolLM2-135M-Instruct-GGUF SmolLM2-135M-Instruct-Q8_0.gguf
```

Then write a `models.yaml` (see [examples/models.yaml](examples/models.yaml))
and:

```bash
~/.xenon/venv/bin/xenon serve -c models.yaml
```

Full walkthrough with verification steps: [docs/getting-started.md](docs/getting-started.md).

## Quick taste

```bash
curl -s http://127.0.0.1:8731/health | jq '.models.ready'   # [] — nothing loaded yet

curl -s http://127.0.0.1:8731/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "small-chat",
  "messages": [{"role": "user", "content": "Say hi in one word."}]
}' | jq -r '.choices[0].message.content'
# -> the model lazy-loads on this first request, then answers

curl -s http://127.0.0.1:8731/health | jq '.models.ready'   # ["small-chat"]
```

Streaming, tool calls, grammar-constrained JSON (`response_format`),
embeddings and the tokenizer routes all work the same way — requests are
proxied to the model's own `xenon-engine` process, which serves the OpenAI
surface itself (templates, tool-call parsing and grammars come from
llama-common, the same machinery llama.cpp's server uses).

## NPU bridge (optional, AMD Strix Halo)

If you run a `halogen-npu listen` engine (from any halogen-flash-server
container), xenon can route side models to it over its native line
protocol — embeddings, generation heads — while the main models stay on
GGUF:

```yaml
models:
  - id: qwen3-embedding-4b
    backend: npubridge
    task: embedding
    npu: { host: 127.0.0.1, port: 8740 }
    tokenizer_dir: /models/npu/qwen3-embedding-4b/tokenizer
```

The NPU engine lazy-loads its own `.hnpw` weights exactly as it does under
halogen. Details + protocol reference: [docs/npu-bridge.md](docs/npu-bridge.md).

## Using it from Hermes (or anything else)

Point an OpenAI-compatible provider at `http://127.0.0.1:8731/v1`. Each
registry entry becomes a model id; `context_length` is advertised per model in
`/v1/models` so agent frameworks can size their prompts. Set
`server.api_key` if the port is not localhost-only.

## Docs

- [docs/getting-started.md](docs/getting-started.md) — install, first model, first request, verification
- [docs/configuration.md](docs/configuration.md) — every config key
- [docs/api.md](docs/api.md) — endpoints, request/response shapes, examples
- [docs/npu-bridge.md](docs/npu-bridge.md) — bridging a halogen NPU engine
- [docs/halogen-reverse-engineering.md](docs/halogen-reverse-engineering.md) — what was reverse engineered, and how

## Measured performance

Strix Halo (Ryzen AI MAX+ 395, Radeon 8060S/gfx1151), Ubuntu 26.04,
ROCm/HIP 7.1, model = Qwen4-35B-A3B UD-Q4_K_M (standard GGUF),
xenon-engine `--backend hip`, pool 4096. Numbers are client-side
(`scripts/compare-bench.py`) and server session-wall metrics, cross-checked
to within a few percent:

| Metric | Value |
|---|---|
| Prefill (1001-token prompt) | 1719 tok/s |
| Decode (128 tokens, chat) | 38.5 tok/s |
| TTFT (chat, 60-token prompt, streaming) | 0.57 s |
| Model load (34 GB, warm page cache) | 27 s |

Head-to-head against a proprietary NPU-optimized server (halogen) on the
same box, same prompt, same client-side methodology (128 tokens, temp 0):

| Metric | halogen (NPU) | xenon (iGPU/HIP, GGUF) |
|---|---|---|
| TTFT | 1.60 s | **0.57 s** |
| Decode | ~82 tok/s | ~39 tok/s |

The decode gap is the honest state of 0.2: halogen's proprietary NPU kernels
are ~2x faster per token than standard GGUF on the iGPU. xenon wins TTFT,
runs stock GGUFs, and owns its scheduler (resident KV pool, branch resume).
Closing decode parity is the roadmap's speculative-decoding/drafter item.

## Roadmap (honest gaps in 0.2)

- Reasoning separation: `<think>` content currently streams inside `content`;
  halogen splits it into `reasoning_content`. Needs a parse channel in the
  chat surface.
- `/v1/completions` (raw, untemplated), `/v1/rerank`,
  `/v1/audio/transcriptions`, `/v1/audio/speech`, `/v1/images/generations`,
  `/v1/systemone`: open backends (cross-encoder reranking, whisper.cpp,
  stable-diffusion.cpp) — the bridge currently covers rerank-free NPU paths.
- `/v1/responses`, `/v1/messages` (Anthropic wire): translation layers.
- Speculative decoding (halogen's drafter overlay equivalent) and LoRA.
- NPU bridge verbs beyond GEN/EMB (rerank, guard streams).
- A GGUF-side equivalent of halogen's quant pipeline (calibrated exports from
  BF16 sources).

## License

Apache-2.0 — see [LICENSE](LICENSE). llama.cpp is MIT; halogen-npu protocol
notes derive from reverse engineering peonist-ai's 0.22.4 client code.