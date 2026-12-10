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

Full OpenAI chat semantics for `llamacpp` chat models — streaming (`stream:
true`, SSE), tool calls, `response_format` (including `json_schema`;
llama-server enforces it with grammars), `temperature`, `stop`, etc. The
request is proxied verbatim to the model's private llama-server, so nothing is
stripped on the way through.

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

OpenAI completions for models registered with `task: completion` (llamacpp
only). Proxied verbatim.

## `POST /v1/embeddings`

`input` as a string or list of strings. `llamacpp` embedding models are
proxied to llama-server's own embeddings endpoint (with pooling semantics as
llama.cpp implements them). `npubridge` embedding models go through the
engine's `EMB` verb, batched, with the engine's pad id and dims from its
`INFO` report.

```bash
curl -s http://127.0.0.1:8731/v1/embeddings -H 'Content-Type: application/json' -d '{
  "model": "embeddings", "input": "the quick brown fox"
}' | jq '.data[0].embedding | length'
```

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

## Not implemented in 0.1 (explicit 501)

`/v1/rerank`, `/v1/audio/transcriptions`, `/v1/audio/speech`,
`/v1/images/generations`, `/v1/images/edits`, `/v1/images/variations`,
`/v1/systemone`, `/v1/responses`, `/v1/messages`, `/v1/messages/count_tokens`,
`/classify`, `/tokenize`, `/detokenize`, `/apply-template`, `/props`,
`/slots`, `/metrics`, `/cache` — each answers `501` with a pointer to the
roadmap rather than a confusing partial result. (Tokenize-style utilities are
reachable by pointing a client straight at a model's private llama-server
port when needed.)
