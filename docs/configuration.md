# Configuration reference

One YAML file (`models.yaml`) describes everything. Validate anytime with
`openhalogen check -c models.yaml`.

## `server`

| key | default | meaning |
|---|---|---|
| `host` | `127.0.0.1` | bind address (`0.0.0.0` to expose on LAN) |
| `port` | `8731` | public API port (same as halogen's, for drop-in familiarity) |
| `api_key` | none | when set, every request except `/health` and `/v1/models` needs `Authorization: Bearer <key>` |
| `cors` | `false` | (reserved) |

## `engines`

| key | default | meaning |
|---|---|---|
| `llama_server` | `llama-server` | binary path or a name resolved on `PATH` |
| `llama_log_dir` | `~/.openhalogen/logs` | where each model's llama-server log goes (`<model-id>.log`) |
| `load_timeout_s` | `900` | how long a lazy load may take before it fails |
| `stop_grace_s` | `15` | SIGTERM→SIGKILL grace when unloading a model |

## `eviction`

| key | default | meaning |
|---|---|---|
| `enabled` | `true` | LRU eviction on/off |
| `max_loaded` | `4` | max resident models; exceeded → least-recently-used non-pinned model unloads. Pinned models count toward the limit but are never evicted themselves |
| `ram_budget_gib` | none | optional second ceiling; resident GGUF sizes (+ a KV ballpark from `ctx_size`×`parallel`) are summed against it |

Eviction never touches a model with in-flight requests; it runs after each
request completes.

## `models[]`

| key | required | meaning |
|---|---|---|
| `id` | yes | the model name clients send; unique |
| `backend` | yes | `llamacpp` or `npubridge` |
| `task` | no (`chat`) | `chat`, `completion`, `embedding`, or `generation` — decides which route answers it and what meta `/v1/models` advertises |
| `path` | llamacpp: yes | GGUF file path |
| `ctx_size` | no | passed to llama-server as `--ctx-size` |
| `parallel` | no | llama-server slots (`--parallel`) |
| `gpu_layers` | no | `--n-gpu-layers` (e.g. `999` for full offload); omit to let llama.cpp decide |
| `lora` | no | list of LoRA adapter paths, each passed as `--lora` |
| `extra_args` | no | raw extra llama-server flags (e.g. `["--model-draft", "draft.gguf"]` for speculative decoding) |
| `pin` | no | `true` = never evicted |
| `preload` | no | `true` = load at server start (still evictable unless pinned) |
| `aliases` | no | extra names that resolve to this model |
| `context_length` | no | advertised in `/v1/models` so clients can size prompts |
| `npu` | npubridge: yes | `{host, port}` of a running `halogen-npu listen` |
| `tokenizer_dir` | npubridge: yes | dir containing `tokenizer.json` (the NPU engine consumes token ids, so the bridge tokenizes client-side) |

Rules enforced at load time: llamacpp models need `path` and reject
NPU fields; npubridge models reject `path`, need `npu` + `tokenizer_dir`, and
cannot take `task: completion`; ids and aliases must be globally unique;
`moderation.model` must name a registered chat/generation model.

## `moderation`

Optional block enabling `/v1/moderations` as a prompt-driven classifier:

```yaml
moderation:
  model: small-chat            # any registered chat/generation model
  # categories: [...]          # defaults to the OpenAI category set
```

Each input text is classified by that model with a strict JSON verdict;
unparseable answers degrade to `flagged: false` rather than erroring, so a
moderation step never breaks a pipeline. (halogen's dedicated qwen3guard NPU
models are the proprietary answer; this is the open one.)

## Environment

| var | meaning |
|---|---|
| `OPENHALOGEN_HOME` | state dir (logs default to `<state>/logs`); default `~/.openhalogen` |
| `HF_TOKEN` | used by `scripts/fetch-model.sh` for gated repos |
| `OPENHALOGEN_LLAMA_SRC` | where `build-llama-cpp.sh` clones llama.cpp; default `~/workspace/llama.cpp` |
| `OPENHALOGEN_VENV` | where `install.sh` creates the venv; default `~/.openhalogen/venv` |
