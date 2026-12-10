# API reference

Base URL: `http://127.0.0.1:8731` (or your `server.host:port`). All bodies are
JSON unless noted. If `server.api_key` is set, send
`Authorization: Bearer <key>` on everything except `/health` and `/v1/models`.

Errors use the OpenAI envelope everywhere:

```json
{"error": {"message": "...", "type": "...", "code": "..."}}
```

## `GET /health`

Server + registry state. The `models.registry` map shows every model's state
(`cold` / `loading` / `ready` / `error`), backend, task, pin status, and
`in_use` count — this is the lazy-load contract made observable.

```bash
curl -s http://127.0.0.1:8731/health | jq '{status, models: {total: .models.total, ready: .models.ready}}'
```

## `GET /v1/models`

OpenAI model list. Each entry carries `meta.backend`, `meta.task`,
`meta.pinned`, and (when set) `context_length` / `max_model_len`.

## `POST /v1/chat/completions`

Full OpenAI chat semantics for `xenon` chat models — streaming (`stream:
true`, SSE), tool calls, `response_format` (including `json_schema`; the
engine enforces it with GBNF grammars), `temperature`, `stop`, etc. The
request is proxied verbatim to the model's private xenon-engine process,
which renders the model's chat template and parses tool output with
llama-common's machinery — so nothing is stripped on the way through.

```bash
curl -s http://127.0.0.1:8731/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "daily-chat",
  "messages": [{"role": "user", "content": "Hello"}],
  "max_tokens": 256
}'
```

`npubridge` models with `task: generation` are served here too, translated to
the NPU engine's `GEN` verb (qwen3.5-style chat template; sampling params
`temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty` map across;
tools/grammars are not supported on that path — halogen's own client refuses
them too).

## `POST /v1/completions`

Raw (untemplated) completions are not served yet — this route answers an
honest `501` with a roadmap pointer. Models registered with
`task: completion` should call `/v1/chat/completions` instead; the engine
applies the model's chat template there.

## `POST /v1/embeddings`

`input` as a string or list of strings. `xenon` embedding models are
proxied to the engine's own `/v1/embeddings` (pooling semantics come from
the model metadata and the engine's `--pooling` flag). `npubridge`
embedding models go through the engine's `EMB` verb, batched, with the
engine's pad id and dims from its `INFO` report.

```bash
curl -s http://127.0.0.1:8731/v1/embeddings -H 'Content-Type: application/json' -d '{
  "model": "embeddings", "input": "the quick brown fox"
}' | jq '.data[0].embedding | length'
```

## `POST /tokenize` · `POST /detokenize`

Tokenizer access for `xenon` models — the engine owns the real tokenizer:

```bash
curl -s http://127.0.0.1:8731/tokenize -H 'Content-Type: application/json' \
  -d '{"model": "small-chat", "content": "Hello world"}'
# -> {"tokens": [19556, 905]}

curl -s http://127.0.0.1:8731/detokenize -H 'Content-Type: application/json' \
  -d '{"model": "small-chat", "tokens": [19556, 905]}'
# -> {"content": "Hello world"}
```

Unlike llama-server's per-process endpoints, these require `"model"`: xenon
serves many models from one front and tokenizers are per-model. Optional
`add_special` / `parse_special` booleans (both default `true`) pass through
to the engine on `/tokenize`.

## `POST /v1/moderations`

OpenAI moderations shape (`results[].flagged`, `.categories`,
`.category_scores`), implemented as prompt-driven classification on the model
named by `moderation.model`. `category_scores` are 0.0/1.0 verdicts, not
calibrated probabilities.

```bash
curl -s http://127.0.0.1:8731/v1/moderations -H 'Content-Type: application/json' -d '{
  "model": "modcheck", "input": "you are a complete clown"
}'
```

(Here `"model"` in the body is informational; the classified model comes from
config. `input` may be a string or list of strings.)

## Not implemented in 0.2 (explicit 501)

`/v1/completions` (raw), `/v1/rerank`, `/v1/audio/transcriptions`,
`/v1/audio/speech`, `/v1/images/generations`, `/v1/images/edits`,
`/v1/images/variations`, `/v1/systemone`, `/v1/responses`, `/v1/messages`,
`/v1/messages/count_tokens`, `/classify`, `/apply-template`, `/props`,
`/slots`, `/metrics`, `/cache` — each answers `501` with a pointer to the
roadmap rather than a confusing partial result. (Each model's engine
process also exposes its own native routes — `/generate`, `/embed`,
`/grammar`, `/branch/*`, `/props`, `/metrics` — on its private port.)
