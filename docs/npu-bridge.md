# NPU bridge (halogen-npu compatibility)

The halogen NPU engine (`halogen-npu listen`, shipped inside every
halogen-flash-server container) runs small side models — embeddings,
rerankers, guards, ASR, TTS, image gen, decision models — on the AMD XDNA
NPU of Strix Halo. Its weights (`.hnpw`) and wire protocol are proprietary,
but the engine is already on your machine, so openhalogen bridges to it
instead of reimplementing it.

## Setup

1. Install the extra: `pip install "openhalogen[npu]"` (pulls `tokenizers`;
   the bridge tokenizes client-side because the engine consumes token ids).
2. Make sure an engine is running and reachable. Inside a halogen container
   it listens on `127.0.0.1:8740`; from the host you must either run
   openhalogen in a network shared with the engine (e.g. the same quadlet
   container, or `podman run --net container:halogen`) or have the engine's
   port published.
3. Register models:

```yaml
models:
  - id: qwen3-embedding-4b        # must match the engine's model name exactly
    backend: npubridge
    task: embedding
    npu: { host: 127.0.0.1, port: 8740 }
    tokenizer_dir: /models/npu/qwen3-embedding-4b/tokenizer

  - id: qwen3.5-2b
    backend: npubridge
    task: generation              # answered on /v1/chat/completions
    npu: { host: 127.0.0.1, port: 8740 }
    tokenizer_dir: /models/npu/qwen3.5-2b/tokenizer
```

`tokenizer_dir` must contain `tokenizer.json` for that model (halogen keeps
them beside each checkpoint). The bridge never loads NPU weights itself —
the engine lazy-loads `.hnpw` files on first pass and evicts under memory
pressure, exactly as it does under halogen.

## What works in 0.1

| engine head kind | openhalogen route | status |
|---|---|---|
| `embedding` | `POST /v1/embeddings` | ✅ text inputs (image/audio heads: roadmap) |
| `generate` (qwen3.5-style chat template) | `POST /v1/chat/completions` | ✅ streaming + non-streaming |
| `score` (rerankers) | `/v1/rerank` | ❌ roadmap |
| `classify` (guards/deciders) | `/v1/moderations`, `/classify` | ❌ roadmap |
| `transcribe` / `speech` / `image` | `/v1/audio/*`, `/v1/images/*` | ❌ roadmap |

## The wire protocol (reverse engineered)

Line-based text over raw TCP, one connection, request ids assigned by the
client:

```
client → engine:  VERB <reqid> [body words separated by single spaces]
engine → client:  VERB <reqid> ...        (single-line reply)
                  ERR <reqid> <why...>    (refusal; "busy ..." → 503)
streams:          TOK <reqid> <token-id> <token-id> ...   (newly produced ids)
                  OK  <reqid> <field> <completion-tokens> <finish|"length">
                  AUD/FRM <reqid> ...     (audio/frame payloads, unused here)
cancel:           CANCEL <reqid>
```

- `INFO <reqid>` → `INFO <reqid> <json>`: the engine's full report — model
  list (`model.name`, `head.kind`, `head.dims`, `head.stop` ids,
  `tokens.pad`, `tokens.eos`, `limits.max_S`, `generate.max_prompt`,
  template info), queue limits, and live stats. openhalogen performs this
  handshake per engine connection and reads model metadata from it — nothing
  is hardcoded.
- `GEN <reqid> <max_tokens> <temperature> <top_k> <top_p> <min_p>
  <presence_penalty> <seed> <n_stop_ids> <stop ids...> <n_ids> <ids...>` —
  client-rendered qwen3.5 chat template; replies stream `TOK` lines with
  cumulative decoding client-side (partial UTF-8 is held back, never shown).
  Defaults match halogen's client: temperature 1.0, top_k 20, top_p 1.0,
  min_p 0, presence_penalty 2.0, random seed per request; request-level
  sampling overrides map across.
- `EMB <reqid> <n> <max_len> <dims> <len_1..len_n> <padded ids...>` →
  `EMB <reqid> <f2> <f3> <values...> <tail>` where each value is a **uint32
  bit pattern of a float32** (`struct.pack("<I")` → `view(float32)`); padding
  uses the engine-reported `tokens.pad`.

Verified against a live 0.22.4 engine (INFO handshake + EMB pass) on Strix
Halo; see [halogen-reverse-engineering.md](halogen-reverse-engineering.md)
for the full teardown.
