# halogen 0.22.4 — reverse engineering notes

Everything below was pulled off the live box: the 0.22.4 container image
(`ghcr.io/peonist-ai/halogen-flash-server:0.22.4`), its shipped Python
sources (`/halogen/tools/*.py`, ~18k lines, "source shipped as-is"), the
binary headers of the two engines, a live model's `.hgn` files, and the
running engine's own `/health` and `/v1/models` reports.

## Topology

```
client ──HTTP──▶ serve_api.py (FastAPI, :8731)   ← the ONLY public surface
                   │  routes by model name:
                   │    main model  ──▶ flash_serve / flash_serve-qwen4a3 (:8730, internal)
                   │    NPU models  ──▶ halogen-npu listen (:8740, internal, line protocol)
                   └  embed/rerank/moderate/ASR/TTS/images/systemone for NPU models are
                      served by the same :8731 front (npu_api.py installed routes)
```

- `entrypoint.sh` (128 KB): boot orchestration — engine selection by
  checkpoint filename, `halogen-npu` argument assembly from `HALOGEN_NPU_MODELS`
  (each model = `devices/` dir + `.hnpw` weight file, optional `vis/`, `enc/`,
  `aud/` sub-weights), memlock accounting (`_hg_memlock` is a KiB ceiling),
  agent-guard wiring, OOM-score adjustment.
- `flash_serve` / `flash_serve-qwen4a3`: ELF x86-64 GPU engine (ROCm/HIP;
  the image carries the full AMD toolchain). Speaks an internal HTTP-ish API
  on :8730 (`/health`, `/props`, `/slots`, `/tokenize`, generation endpoints)
  — deliberately llama.cpp-shaped, but the weights format is not.
- `halogen-npu`: ELF x86-64 NPU engine (XRT/XDNA). **Not HTTP** — a custom
  line protocol over TCP (below).
- `serve_api.py` (8,714 lines) + `npu_api.py` (4,687): the front. Public
  routes observed on a live 0.22.4 instance: `/health`, `/metrics`, `/cache`,
  `/v1/models`, `/v1/completions`, `/v1/chat/completions`, `/v1/responses`,
  `/v1/messages`, `/v1/messages/count_tokens`, `/tokenize`,
  `/apply-template`, `/detokenize`, `/props`, `/slots`, `/halogen/handles`,
  plus NPU-installed routes: `/v1/embeddings`, `/v1/rerank`,
  `/v1/moderations`, `/classify`, `/v1/systemone`, `/v1/images/generations`,
  `/v1/images/edits`, `/v1/images/variations`, `/v1/audio/transcriptions`,
  `/v1/audio/speech`.

## The HGN1 v2 checkpoint format

From the shipped `ht_hgn_ref.py` reader and a live 18.4 GB checkpoint:

```
header  <4sIQQQQ64s>:  magic "HGN1" | version u32 | n_tensors u64 |
                       table_off u64 | data_off u64 | file_bytes u64 |
                       model_id 64s (NUL-padded, e.g. "qwen4-35b-a3b-ht4-abliterated")
entry   <96sII4QQQII> × n_tensors (table at table_off):
        name 96s | dtype u32 | ndim u32 | dims 4×u64 | off u64 | nbytes u64 |
        xor32 u32 | qparam u32          — 64-byte aligned payload at off
```

Observed dtypes: `0` BF16, `1` F32, `2` F16, `3` I32, `4` I64, `16` **HT**
(the proprietary quant), `28` I8; store types `10` = FP8G n-gram table,
`13` = IQ4_NL n-gram table (per the model README). HT entries carry
`qparam` (2K codebook size in the low byte, variant bits above) and are
paired with `.suh`/`.svh` F16 scale tensors — a Hess-transform + codebook
scheme in the EXL3/exllamav3 family. Payload geometry for HT linears:
`TK×TN×16×K×2` bytes with K a multiple of 16, N a multiple of 128.

Side files: n-gram lookup tables (separate `.hgn`, e.g. IQ4_NL
`[128, 1250028, 128]`), a drafter overlay (`--ck-overlay`, 55 MB draft head),
a vision tower (893 MB), and a tokenizer directory. **None of it loads in
Transformers, vLLM, or llama.cpp** — that is the lock-in xenon removes
by serving standard GGUF instead.

## Notable front-end features (what "all the features" means)

- **KV management**: position pools (`HALOGEN_KV_POOL_POSITIONS`), KV slots
  (batch-1 with a queue), cache *branches* (parent + subagent children keep
  separate resume tracks), prompt-cache modes (`0` off / `1` byte-identical /
  `2` agent-oriented), and a disk KV tier (`HALOGEN_CACHE_DIR`, ~27 KiB/token,
  survives restarts/eviction; tmpfs refused).
- **Sampling controls**: server-side `max_tokens` caps, per-model filters
  (top_k/top_p/eos ids from the tokenizer + generation_config), a "sampled
  schema arbiter" that reshapes first-token mass for JSON-schema outputs,
  stop-token handling from the model's declared end-of-turn ids.
- **NPU side-model routing**: `npu_api.Front` owns embeddings (batched, with
  image/audio heads via `EMBV`/`EMBA`), rerank (`score` head, pair templates
  with instruction substitution), moderation/classification (`CLS` head with
  row labels), ASR (`ASR` verb, ≤20 min), TTS (`SPEAK` verb, 9 voices),
  image gen (`IMG` verb, 256–1024 px, 4-step FLUX), and LFM3-family omni
  models (`LGEN`/`LGENM`/`LGENS` verbs, video frames, tool calls, think
  blocks). Decision models answer one choice with logprobs; "a decision is
  not sampled".
- **Ops**: request records (JSONL audit), agent guard (watch/hold modes with
  spotter models), handles API (`/halogen/handles`), metrics, warm-start
  probes, engine/API version-match warnings, keepalives on streams, 499 on
  client disconnect.

## The halogen-npu line protocol

(Also documented in [npu-bridge.md](npu-bridge.md) from the client side.)

- Transport: raw TCP, newline-delimited ASCII; client assigns request ids.
- Handshake: `INFO <id>` → `INFO <id> <json>` — engine version, limits
  (queue depth, `max_S` contexts), model list with per-model `head.kind`
  (`embedding|score|generate|classify|image|transcribe|speech|states`),
  `tokens.pad/eos`, stop ids, template info, file fingerprints, live stats.
- Requests: `VERB <id> <space-separated ints/floats...>`; verb set observed:
  `GEN`, `LGEN`, `LGENM`, `LGENS`, `GENM`, `EMB`, `EMBA`, `EMBV`, `CLS`,
  `PFX`, `GSR`, `GSB`, `ASR`, `SPEAK`, `IMG`, `STORE`, `QSET*`, `CANCEL`.
  When two models share a task class the client disambiguates as `VERB@name`.
- Replies: one line `VERB <id> ...`, or `ERR <id> <why...>` (`busy ...` →
  503 engine_busy; `not enough NPU memory` → 503 npu_memory).
- Streaming: `TOK <id> <new-token-ids...>` lines (client appends and decodes
  cumulatively, holding back partial UTF-8), finished by
  `OK <id> <?> <completion-tokens> <finish|length>`; audio/image payloads
  arrive as `AUD`/`FRM` lines.
- Client-side tokenization is mandatory — the engine never sees text.
- Embedding values are **uint32 bit patterns of float32** (`np.uint32.view(np.float32)`).
- GEN sampling defaults (client): temperature 1.0, top_k 20, top_p 1.0,
  min_p 0.0, presence_penalty 2.0, random 48-bit seed per request.
- Chat rendering for `generate` heads is a qwen3.5-style template rendered
  client-side (`<|im_start|>`/`<|im_end|>`, system-first, assistant think
  blocks reconstructed from `reasoning_content`).

## What xenon keeps vs. replaces

| halogen piece | xenon answer |
|---|---|
| HGN1/HT4 + n-gram tables + drafter overlay | standard GGUF quants (any quant llama.cpp supports; speculative drafting is roadmap) |
| flash_serve GPU engine | xenon-engine (own core on llama.cpp's open kernels; Vulkan/HIP/CUDA/CPU) |
| halogen-npu + .hnpw | npubridge to the real engine (optional); open side-model backends on the roadmap |
| serve_api.py routing | xenon server (same public routes that matter in 0.2, 501 elsewhere) |
| lazy NPU loading | lazy loading generalized to **every** model + LRU eviction budgets |
| KV pools/branches/disk tier | **implemented in xenon-engine**: resident position pool, named branch resume with LRU, evicted state persisted to a disk tier |
