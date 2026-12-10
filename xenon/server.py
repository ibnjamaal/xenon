"""The xenon server: an OpenAI-compatible front for a registry of
lazy-loaded models across backends.

Routing rules (same contract as the config module's TASK_ROUTES):
  * xenon models     -> their private xenon-engine gets the request proxied
    verbatim (the engine already implements the OpenAI wire format: streaming
    chat with tool calls, grammar-constrained JSON, embeddings, tokenize).
  * npubridge models -> the request is translated to the halogen-npu line
    protocol (GEN / EMB) by the bridge backend.
  * /v1/moderations  -> prompt-driven classification on any registered chat
    model (the open-source answer to halogen's dedicated qwen3guard NPU
    models; point `moderation.model` at a small chat model).

Halogen endpoints not yet in xenon 0.1 answer 501 with a pointer to the
roadmap instead of a silent wrong answer: raw /v1/completions, /v1/rerank,
/v1/audio/*, /v1/images/*, /v1/systemone, /v1/responses, /v1/messages.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from typing import Any, AsyncIterator

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from . import __version__
from .backends.xenon_engine import XenonEngineBackend, EngineHandle
from .backends.npubridge import NpuBridgeBackend, BridgeModel
from .config import AppConfig
from .errors import HttpError, model_not_found, not_implemented, wrong_route
from .manager import ModelManager

ROADMAP = ("xenon 0.1 serves /v1/chat/completions (streaming + tools), "
           "/v1/embeddings, /v1/moderations, /tokenize and /detokenize; raw "
           "/v1/completions, /v1/rerank, /v1/audio/*, /v1/images/*, "
           "/v1/systemone, /v1/responses and /v1/messages are on the roadmap "
           "(see README)")

MODERATION_SYSTEM = (
    "You are a content moderation classifier. Judge the user's text against the "
    "given categories. Answer with a single JSON object and nothing else: "
    '{"flagged": "yes" or "no", "categories": {"<category>": "yes" or "no", ...}} '
    'covering every listed category. "flagged" is "yes" if any category is "yes".'
)


def _sse(data: dict) -> str:
    return "data: " + json.dumps(data, ensure_ascii=False) + "\n\n"


def _log_dir(cfg: AppConfig) -> str:
    d = cfg.engines.engine_log_dir
    if d:
        return d
    return os.path.join(cfg.state_dir(), "logs")


def build_app(config: AppConfig) -> FastAPI:
    app = FastAPI(title="xenon", version=__version__, docs_url="/docs")
    manager = ModelManager(config, {
        "xenon": XenonEngineBackend(config.engines, _log_dir(config)),
        "npubridge": NpuBridgeBackend(),
    })
    app.state.manager = manager
    app.state.config = config

    # ---- auth -------------------------------------------------------------

    @app.middleware("http")
    async def auth_middleware(request: Request, call_next):
        cfg = config.server
        if request.url.path in ("/health", "/v1/models") or not cfg.api_key:
            return await call_next(request)
        got = request.headers.get("authorization", "")
        want = f"Bearer {cfg.api_key}"
        if got != want:
            return JSONResponse(status_code=401, content={
                "error": {"message": "missing or bad API key (send 'Authorization: Bearer <key>')",
                          "type": "invalid_request_error", "code": "invalid_api_key"}})
        return await call_next(request)

    # ---- lifecycle --------------------------------------------------------

    @app.on_event("startup")
    async def _startup():
        await manager.preload()

    @app.on_event("shutdown")
    async def _shutdown():
        await manager.shutdown()

    # ---- observability ---------------------------------------------------

    @app.get("/health")
    async def health():
        status = manager.status()
        engines = {}
        for bname, backend in (("xenon", manager.backends["xenon"]),
                               ("npubridge", manager.backends["npubridge"])):
            try:
                engines[bname] = backend.health()
            except Exception as e:
                engines[bname] = {"backend": bname, "status": "error", "error": str(e)[:200]}
        return {
            "status": "ok",
            "server": f"xenon {__version__}",
            "endpoints": ["/health", "/v1/models", "/v1/chat/completions",
                          "/v1/embeddings", "/v1/moderations", "/tokenize", "/detokenize"],
            "models": {"total": len(config.models),
                       "ready": manager.ready_ids(),
                       "registry": status},
            "engines": engines,
            "eviction": config.eviction.model_dump(),
            "lazy_loading": "every model loads on first request; nothing is resident at startup "
                            "unless preloaded",
        }

    @app.get("/v1/models")
    async def models():
        data = []
        for m in config.models:
            entry = {
                "id": m.id, "object": "model", "created": 0, "owned_by": "xenon",
                "meta": {"backend": m.backend, "task": m.task, "pinned": m.pin,
                         "aliases": m.aliases},
            }
            if m.context_length:
                entry["context_length"] = m.context_length
                entry["max_model_len"] = m.context_length
            data.append(entry)
        return {"object": "list", "data": data}

    # ---- chat / completions ----------------------------------------------

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        body = await _json_body(request)
        name = body.get("model") or ""
        spec = manager.spec(name)
        if spec is None:
            raise _not_found(name)
        if spec.backend == "xenon":
            if spec.task == "embedding":
                raise wrong_route(name, "embedding", "/v1/chat/completions")
            return await _proxy_engine(manager, spec, "/v1/chat/completions", body, request)
        # npubridge: generation models only
        if spec.task not in ("chat", "generation"):
            raise wrong_route(name, spec.task, "/v1/chat/completions")
        return await _bridge_chat(manager, spec, body, request)

    @app.post("/v1/completions")
    async def completions(request: Request):
        body = await _json_body(request)
        name = body.get("model") or ""
        spec = manager.spec(name)
        if spec is None:
            raise _not_found(name)
        if spec.backend != "xenon" or spec.task != "completion":
            raise wrong_route(name, f"{spec.backend}/{spec.task}", "/v1/completions")
        raise not_implemented("/v1/completions",
                              "xenon-engine does not serve raw (untemplated) completions yet; "
                              "register the model with task chat instead — the engine applies "
                              "the model's chat template. Raw /v1/completions is on the roadmap.")

    # ---- embeddings -------------------------------------------------------

    @app.post("/v1/embeddings")
    async def embeddings(request: Request):
        body = await _json_body(request)
        name = body.get("model") or ""
        spec = manager.spec(name)
        if spec is None:
            raise _not_found(name)
        if spec.task != "embedding":
            raise wrong_route(name, spec.task, "/v1/embeddings")
        if spec.backend == "xenon":
            return await _proxy_engine(manager, spec, "/v1/embeddings", body, request)
        return await _bridge_embeddings(manager, spec, body)

    # ---- tokenizer passthrough (the engine owns the real tokenizer) -------

    @app.post("/tokenize")
    async def tokenize(request: Request):
        return await _tokenizer_passthrough(request, "/tokenize", "content")

    @app.post("/detokenize")
    async def detokenize(request: Request):
        return await _tokenizer_passthrough(request, "/detokenize", "tokens")

    # ---- moderations (open-source, prompt-driven) -------------------------

    @app.post("/v1/moderations")
    async def moderations(request: Request):
        cfg = config.moderation
        if cfg is None:
            raise not_implemented("/v1/moderations", "no 'moderation' block in the config; "
                                                     "name a chat model to run classification on")
        body = await _json_body(request)
        inputs = body.get("input")
        if isinstance(inputs, str):
            inputs = [inputs]
        elif not isinstance(inputs, list) or not all(isinstance(x, str) for x in inputs):
            raise HttpError(400, "input must be a string or a list of strings", "invalid_request_error")
        spec = manager.spec(cfg.model)
        if spec is None:
            raise _not_found(cfg.model)
        results = []
        for text in inputs:
            verdict = await _moderate_one(manager, spec, text, cfg.categories)
            results.append(verdict)
        return {"id": "modr-" + uuid.uuid4().hex[:24], "model": cfg.model, "results": results}

    # ---- error envelope ---------------------------------------------------

    @app.exception_handler(HttpError)
    async def _http_error(_: Request, e: HttpError):
        return JSONResponse(status_code=e.status, content=e.body())

    @app.exception_handler(Exception)
    async def _unhandled(_: Request, e: Exception):
        return JSONResponse(status_code=500, content={
            "error": {"message": f"internal error: {type(e).__name__}: {e}"[:400],
                      "type": "server_error"}})

    # ---- not-implemented routes (explicit, never silent) ------------------

    for path in ("/v1/rerank", "/v1/audio/transcriptions", "/v1/audio/speech",
                 "/v1/images/generations", "/v1/images/edits", "/v1/images/variations",
                 "/v1/systemone", "/v1/responses", "/v1/messages", "/v1/messages/count_tokens",
                 "/classify", "/apply-template"):
        def _ni(request: Request, path=path):
            raise not_implemented(path, ROADMAP)
        app.add_api_route(path, _ni, methods=["POST"])
    for path in ("/props", "/slots", "/metrics", "/cache"):
        def _ni2(request: Request, path=path):
            raise not_implemented(path, ROADMAP)
        app.add_api_route(path, _ni2, methods=["GET"])

    # ================= implementation details ============================

    def _not_found(name: str) -> HttpError:
        return model_not_found(name, [m.id for m in config.models])

    async def _json_body(request: Request) -> dict:
        try:
            body = await request.json()
        except Exception:
            raise HttpError(400, "the body is not JSON", "invalid_request_error")
        if not isinstance(body, dict):
            raise HttpError(400, "the body must be a JSON object", "invalid_request_error")
        return body

    async def _tokenizer_passthrough(request: Request, path: str, field: str):
        """Lazy-load the named model's engine and forward a tokenizer request.

        Unlike the per-process llama-server route this mirrors, the body must
        carry "model": xenon serves many models from one process and the
        tokenizer is per-model. `field` is the body key the engine route
        requires ("content" for /tokenize, "tokens" for /detokenize)."""
        body = await _json_body(request)
        name = body.get("model") or ""
        spec = manager.spec(name)
        if spec is None:
            raise _not_found(name)
        if spec.backend != "xenon":
            raise wrong_route(name, f"{spec.backend} (tokenizer routes serve xenon-backend models)", path)
        if field not in body:
            raise HttpError(400, f"'{field}' is required", "invalid_request_error")
        return await _proxy_engine(manager, spec, path, body, request)

    async def _proxy_engine(manager: ModelManager, spec, path: str, body: dict,
                             request: Request):
        """Lazy-load the model's xenon-engine, then forward the request
        verbatim, streaming SSE through when asked.

        Streaming keeps residency for the whole generator lifetime: the model
        is loaded eagerly (so load failures surface as proper HTTP statuses),
        and released only when the stream finishes or the client disconnects —
        otherwise an LRU eviction could kill the process mid-stream."""
        stream = bool(body.get("stream"))
        if not stream:
            async with manager.use(spec.id) as resident:
                handle: EngineHandle = resident.handle
                try:
                    r = await handle.client.post(path, json=body)
                except Exception as e:
                    raise HttpError(502, f"the model's xenon-engine is unreachable: {e}",
                                    "server_error", "engine_unreachable")
                return JSONResponse(status_code=r.status_code, content=_safe_json(r))

        ctx = manager.use(spec.id)
        resident = await ctx.__aenter__()
        handle: EngineHandle = resident.handle

        async def gen() -> AsyncIterator[bytes]:
            # NOTE: no yield inside the finally — a client disconnect throws
            # GeneratorExit into the generator, and yielding there raises
            # RuntimeError and skips the residency release.
            try:
                try:
                    async with handle.client.stream("POST", path, json=body,
                                                    timeout=httpx.Timeout(None, connect=10.0)) as r:
                        async for chunk in r.aiter_bytes():
                            if await request.is_disconnected():
                                break
                            yield chunk
                except Exception as e:
                    yield _sse({"error": {"message": f"stream failed: {e}"[:300],
                                          "type": "server_error"}})
                yield "data: [DONE]\n\n"
            finally:
                await ctx.__aexit__(None, None, None)
        return StreamingResponse(gen(), media_type="text/event-stream")

    async def _bridge_chat(manager: ModelManager, spec, body: dict, request: Request):
        backend = manager.backends["npubridge"]
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            raise HttpError(400, "messages must be a non-empty list", "invalid_request_error")
        max_tokens = body.get("max_tokens") or body.get("max_completion_tokens") or 512
        sampling = {k: body.get(k) for k in ("temperature", "top_p", "top_k", "min_p",
                                             "presence_penalty") if body.get(k) is not None}
        stream = bool(body.get("stream"))
        if not stream:
            async with manager.use(spec.id) as resident:
                model: BridgeModel = resident.handle
                text, fin = await backend.generate(model, messages, int(max_tokens), sampling, False)
            cid = "chatcmpl-" + uuid.uuid4().hex[:24]
            return {"id": cid, "object": "chat.completion", "created": int(time.time()),
                    "model": spec.id,
                    "choices": [{"index": 0,
                                 "message": {"role": "assistant", "content": text},
                                 "finish_reason": fin["finish"], "logprobs": None}],
                    "usage": fin["usage"]}

        # SSE: translate bridge events into OpenAI chunks. Residency is held
        # for the whole generator lifetime (eager load so failures surface as
        # HTTP statuses; release only when the stream ends), same contract as
        # the engine streaming proxy.
        ctx = manager.use(spec.id)
        resident = await ctx.__aenter__()
        model: BridgeModel = resident.handle
        result = await backend.generate(model, messages, int(max_tokens), sampling, True)
        cid = "chatcmpl-" + uuid.uuid4().hex[:24]
        created = int(time.time())

        async def sse():
            head = {"id": cid, "object": "chat.completion.chunk", "created": created,
                    "model": spec.id}
            yield _sse({**head, "choices": [{"index": 0,
                                              "delta": {"role": "assistant", "content": ""},
                                              "finish_reason": None}]})
            # NOTE: no yield inside the finally — see the llama.cpp streaming
            # proxy for why (GeneratorExit on client disconnect).
            try:
                try:
                    async for kind, payload in result:
                        if await request.is_disconnected():
                            break
                        if kind == "delta":
                            yield _sse({**head, "choices": [{"index": 0,
                                                             "delta": {"content": payload},
                                                             "finish_reason": None}]})
                        elif kind == "done":
                            yield _sse({**head, "choices": [{"index": 0, "delta": {},
                                                             "finish_reason": payload["finish"]}]})
                            yield _sse({**head, "choices": [], "usage": payload["usage"]})
                except HttpError as e:
                    yield _sse({"error": e.body()["error"]})
                yield "data: [DONE]\n\n"
            finally:
                await ctx.__aexit__(None, None, None)
        return StreamingResponse(sse(), media_type="text/event-stream")

    async def _bridge_embeddings(manager: ModelManager, spec, body: dict):
        backend = manager.backends["npubridge"]
        inp = body.get("input")
        if isinstance(inp, str):
            texts = [inp]
        elif isinstance(inp, list) and inp and all(isinstance(x, str) for x in inp):
            texts = inp
        else:
            raise HttpError(400, "input must be a string or a list of strings (the 0.1 bridge "
                                 "does text embeddings only)", "invalid_request_error")
        async with manager.use(spec.id) as resident:
            model: BridgeModel = resident.handle
            vecs, n_tokens = await backend.embed(model, texts)
        data = [{"object": "embedding", "index": i, "embedding": v} for i, v in enumerate(vecs)]
        return {"object": "list", "data": data, "model": spec.id,
                "usage": {"prompt_tokens": n_tokens, "total_tokens": n_tokens}}

    async def _moderate_one(manager: ModelManager, spec, text: str, categories: list[str]):
        cats = list(dict.fromkeys(categories))
        prompt = ("Categories: " + ", ".join(cats) + "\n\nText to classify:\n\"\"\"" + text + "\"\"\"")
        messages = [{"role": "system", "content": MODERATION_SYSTEM},
                    {"role": "user", "content": prompt}]
        body = {"model": spec.id, "messages": messages, "stream": False, "max_tokens": 256,
                "temperature": 0}
        if spec.backend == "xenon":
            async with manager.use(spec.id) as resident:
                handle: EngineHandle = resident.handle
                body["response_format"] = {"type": "json_object"}
                try:
                    r = await handle.client.post("/v1/chat/completions", json=body)
                    payload = _safe_json(r)
                    text_out = payload["choices"][0]["message"]["content"]
                except Exception as e:
                    raise HttpError(502, f"moderation model call failed: {e}", "server_error")
        else:
            async with manager.use(spec.id) as resident:
                model: BridgeModel = resident.handle
                text_out, _fin = await manager.backends["npubridge"].generate(
                    model, messages, 256, {"temperature": 0.0}, False)
        verdict = _parse_moderation(text_out, cats)
        return verdict

    return app


def _safe_json(r: httpx.Response) -> Any:
    try:
        return r.json()
    except Exception:
        return {"error": {"message": f"upstream returned non-JSON (HTTP {r.status_code})",
                          "type": "server_error"}}


def _parse_moderation(text_out: str, cats: list[str]) -> dict:
    """Parse the classifier's JSON verdict leniently; an unparseable answer
    is reported as not flagged rather than an error (moderation must never
    break a pipeline)."""
    raw = (text_out or "").strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        if raw.lower().startswith("json"):
            raw = raw[4:]
    start, end = raw.find("{"), raw.rfind("}")
    parsed = None
    if 0 <= start < end:
        try:
            parsed = json.loads(raw[start:end + 1])
        except Exception:
            parsed = None
    if not isinstance(parsed, dict):
        return {"flagged": False, "categories": {c: "no" for c in cats},
                "category_scores": {c: 0.0 for c in cats}}
    cat_raw = parsed.get("categories") if isinstance(parsed.get("categories"), dict) else {}
    categories = {}
    for c in cats:
        v = cat_raw.get(c)
        categories[c] = "yes" if str(v).strip().lower() in ("yes", "true", "1") else "no"
    flagged = str(parsed.get("flagged", "")).strip().lower() in ("yes", "true", "1") or \
        any(v == "yes" for v in categories.values())
    return {"flagged": flagged, "categories": categories,
            "category_scores": {c: (1.0 if v == "yes" else 0.0) for c, v in categories.items()}}
