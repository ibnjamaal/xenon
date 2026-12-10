"""halogen-npu bridge backend (optional accelerator).

The halogen NPU engine (``halogen-npu listen``) speaks a line-based text
protocol over raw TCP — not HTTP. Reverse-engineered from the 0.22.x client
(npu_api.py) and verified against a live engine:

  request:   ``VERB <reqid> [body words...]\\n``
  reply:     ``VERB <reqid> ...``          (one line, or ERR <reqid> <why...>)
  stream:    ``TOK <reqid> <token-id>...`` lines (cumulative ids), terminated
             by ``OK <reqid> <w2> <completion-tokens> <finish>``
  cancel:    ``CANCEL <reqid>``
  handshake: ``INFO <reqid>`` -> ``INFO <reqid> <json>`` with the engine's
             model list (head.kind, tokens.pad/eos, limits.max_S, stop ids)

Verbs implemented here: INFO, GEN (chat generation, qwen3.5-style template),
EMB (text embeddings; values arrive as uint32 bit patterns of float32).
Tokenization is client-side (the engine receives token ids), so a bridge
model needs its tokenizer_dir.

The engine itself lazy-loads its hnpw weights on first pass and evicts them
under memory pressure; this backend adds no lifecycle of its own beyond the
handshake — which is exactly the behavior openhalogen generalizes to every
model via the manager.
"""

from __future__ import annotations

import asyncio
import itertools
import json
import os
import struct
from typing import Any, AsyncIterator, Optional

from ..config import ModelSpec
from ..errors import HttpError
from .base import Backend

GEN_SAMPLING = dict(temperature=1.0, top_p=1.0, top_k=20, min_p=0.0, presence_penalty=2.0)


class NpuError(HttpError):
    pass


def _refused(w: list[str]) -> NpuError:
    why = " ".join(w[2:])
    if why.startswith("busy"):
        return NpuError(503, f"the NPU engine is busy: {why}", "server_error", "engine_busy")
    if why.startswith("not enough NPU memory"):
        return NpuError(503, why, "server_error", "npu_memory")
    if "closed the connection" in why:
        return NpuError(503, why, "server_error", "engine_unavailable")
    if why.startswith("a line longer than"):
        return NpuError(400, f"this request is too long for the NPU engine: {why}",
                        "invalid_request_error")
    return NpuError(500, f"the NPU engine refused the pass: {why}", "server_error")


class NpuConn:
    """One connection to a halogen-npu listener; mirrors the 0.22.x client."""

    def __init__(self, host: str, port: int):
        self.host, self.port = host, port
        self.ids = itertools.count(1)
        self.pending: dict[str, asyncio.Future] = {}
        self.streams: dict[str, asyncio.Queue] = {}
        self.dead = False
        self.r = self.w = self.task = None

    async def open(self):
        self.r, self.w = await asyncio.open_connection(self.host, self.port, limit=1 << 25)
        self.task = asyncio.get_running_loop().create_task(self._read())

    async def _read(self):
        try:
            while True:
                line = await self.r.readline()
                if not line:
                    break
                s = line.decode("utf-8", "replace").rstrip("\n")
                w = s.split(" ", 2)
                rid = w[1] if len(w) > 1 else "0"
                q = self.streams.get(rid)
                if q is not None:
                    if w[0] not in ("TOK", "AUD", "FRM"):
                        self.streams.pop(rid, None)
                    q.put_nowait(s)
                    continue
                fut = self.pending.pop(rid, None)
                if fut is not None and not fut.done():
                    fut.set_result(s)
        except Exception:
            pass
        finally:
            self.dead = True
            for q in self.streams.values():
                q.put_nowait("ERR 0 the NPU engine closed the connection")
            self.streams.clear()
            for fut in self.pending.values():
                if not fut.done():
                    fut.set_exception(NpuError(503, "the NPU engine closed the connection",
                                               "server_error", "engine_unavailable"))
            self.pending.clear()

    async def ask(self, verb: str, body: str = "", timeout: float = 30.0) -> str:
        if self.dead:
            raise NpuError(503, "the NPU engine closed the connection", "server_error",
                           "engine_unavailable")
        req = str(next(self.ids))
        fut = asyncio.get_running_loop().create_future()
        self.pending[req] = fut
        self.w.write((f"{verb} {req} {body}\n" if body else f"{verb} {req}\n").encode())
        await self.w.drain()
        try:
            return await asyncio.wait_for(fut, timeout)
        except asyncio.TimeoutError:
            self.pending.pop(req, None)
            raise NpuError(503, f"the NPU engine did not answer {verb} within {timeout:.0f}s",
                           "server_error", "engine_timeout")

    async def ask_stream(self, verb: str, body: str):
        if self.dead:
            raise NpuError(503, "the NPU engine closed the connection", "server_error",
                           "engine_unavailable")
        req = str(next(self.ids))
        q: asyncio.Queue = asyncio.Queue()
        self.streams[req] = q
        self.w.write(f"{verb} {req} {body}\n".encode())
        await self.w.drain()
        return req, q

    def cancel(self, req: str):
        if not self.dead:
            try:
                self.w.write(f"CANCEL {req}\n".encode())
            except Exception:
                pass

    def close(self):
        try:
            if self.w:
                self.w.close()
        except Exception:
            pass


class BridgeModel:
    """What the handshake learned about one engine-side model."""

    def __init__(self, host: str, port: int, info: dict, tok):
        self.host, self.port = host, port
        self.name = (info.get("model") or {}).get("name", "?")
        self.kind = (info.get("head") or {}).get("kind", "")
        self.info = info
        self.tok = tok
        self.max_S = int((info.get("limits") or {}).get("max_S", 0))
        self.max_prompt = int((info.get("generate") or {}).get("max_prompt", 0))
        self.stop = [int(v) for v in ((info.get("head") or {}).get("stop") or [])]
        self.pad = int((info.get("tokens") or {}).get("pad", 0))
        self.dims = int((info.get("head") or {}).get("dims", 0))


class NpuBridgeBackend(Backend):
    name = "npubridge"

    def __init__(self):
        self._conns: dict[tuple[str, int], NpuConn] = {}
        self._lock = asyncio.Lock()
        self._engine_info: dict[tuple[str, int], dict] = {}

    def estimate_ram(self, spec: ModelSpec) -> int:
        return 0  # weights live in the engine's own memory, outside this process

    async def _connect(self, host: str, port: int) -> NpuConn:
        key = (host, port)
        async with self._lock:
            conn = self._conns.get(key)
            if conn is not None and not conn.dead:
                return conn
            conn = NpuConn(host, port)
            await conn.open()
            try:
                r = await conn.ask("INFO", "", timeout=10.0)
            except Exception:
                conn.close()
                raise
            w = r.split(" ", 2)
            if w[0] != "INFO" or len(w) < 3:
                conn.close()
                raise NpuError(503, f"the NPU engine at {host}:{port} answered INFO with: {r[:200]}",
                               "server_error", "engine_unavailable")
            self._engine_info[key] = json.loads(w[2])
            self._conns[key] = conn
            return conn

    def _engine_entry(self, host: str, port: int, model_id: str) -> dict:
        info = self._engine_info.get((host, port)) or {}
        entries = info.get("models") or [info]
        for m in entries:
            if (m.get("model") or {}).get("name") == model_id:
                return m
        known = ", ".join(sorted((m.get("model") or {}).get("name", "?") for m in entries))
        raise HttpError(404, f"the NPU engine at {host}:{port} does not serve {model_id!r} (it has: {known})",
                        "invalid_request_error", "model_not_found")

    def _verb_for(self, host: str, port: str, base_verb: str, name: str, kinds: tuple) -> str:
        """Verb disambiguation, same rule as halogen's own client: when two or
        more models on the engine share a task class, the engine wants the
        verb suffixed with the model name (``EMB@<model>``); with exactly one
        it accepts the bare verb. Confirmed live: the engine refuses a bare
        EMB with 'several models have a embedding head: name one'."""
        info = self._engine_info.get((host, port)) or {}
        entries = info.get("models") or [info]
        n = sum(1 for m in entries if (m.get("head") or {}).get("kind") in kinds)
        return base_verb if n < 2 else f"{base_verb}@{name}"

    async def load(self, spec: ModelSpec) -> BridgeModel:
        ep = spec.npu
        host, port = ep.host, ep.port
        await self._connect(host, port)
        entry = self._engine_entry(host, port, spec.id)
        kind = (entry.get("head") or {}).get("kind")
        if kind not in ("generate", "embedding"):
            raise HttpError(400, f"NPU model {spec.id!r} has head kind {kind!r}; openhalogen 0.1 "
                                 "bridges generation and embedding heads only",
                            "invalid_request_error")
        tdir = spec.tokenizer_dir or ""
        tjson = os.path.join(tdir, "tokenizer.json")
        if not os.path.isfile(tjson):
            raise HttpError(400, f"NPU model {spec.id!r}: no tokenizer.json at {tdir!r} "
                                 "(the engine receives token ids, so the bridge must tokenize)",
                            "invalid_request_error")
        try:
            from tokenizers import Tokenizer
        except ImportError:
            raise HttpError(500, "the npubridge backend needs the 'tokenizers' package "
                                 "(pip install 'openhalogen[npu]')", "server_error")
        tok = Tokenizer.from_file(tjson)
        tok.no_truncation()
        tok.no_padding()
        return BridgeModel(host, port, entry, tok)

    async def unload(self, handle: Any) -> None:
        return None  # the engine holds its own weights; nothing to tear down here

    def health(self) -> dict:
        engines = {}
        for (h, p), info in self._engine_info.items():
            entries = info.get("models") or [info]
            engines[f"{h}:{p}"] = {"models": sorted((m.get("model") or {}).get("name", "?") for m in entries)}
        return {"backend": self.name, "status": "ok", "engines": engines}

    # ---- generation (GEN verb) -------------------------------------------

    def _render_qwen35(self, messages: list[dict]) -> str:
        """Client-side chat rendering matching the engine's qwen3.5 template
        (system first, assistant turns rendered with their think blocks left
        as plain text; the engine's stop ids end the generation)."""
        ms = []
        for i, m in enumerate(messages or []):
            role = "system" if m.get("role") == "developer" else m.get("role")
            if role not in ("system", "user", "assistant"):
                raise HttpError(400, f"messages[{i}]: role {m.get('role')!r} is not taken by the "
                                     "NPU's generation model (system, developer, user, assistant)",
                                "invalid_request_error")
            c = m.get("content")
            if isinstance(c, list):
                c = "".join(p if isinstance(p, str) else str(p.get("text", "")) for p in c)
            ms.append((role, (c or "").strip()))
        if not ms:
            raise HttpError(400, "No messages provided.", "invalid_request_error")
        out = []
        if ms[0][0] == "system":
            out.append("<|im_start|>system\n" + ms[0][1] + "<|im_end|>\n")
        if not any(role == "user" for role, _ in ms):
            raise HttpError(400, "No user query found in messages.", "invalid_request_error")
        for i, (role, content) in enumerate(ms):
            if role == "system":
                if i:
                    raise HttpError(400, "System message must be at the beginning.", "invalid_request_error")
                continue
            if role == "user":
                out.append("<|im_start|>user\n" + content + "<|im_end|>\n")
            else:
                out.append("<|im_start|>assistant\n" + content + "<|im_end|>\n")
        out.append("<|im_start|>assistant\n")
        return "".join(out)

    async def _gen_stream(self, model: BridgeModel, messages: list[dict], max_tokens: int,
                          sampling: Optional[dict]) -> AsyncIterator[tuple[str, Any]]:
        """Yields ("delta", str) and ends with ("done", {"finish", "usage"})."""
        conn = await self._connect(model.host, model.port)
        prompt = self._render_qwen35(messages)
        ids = model.tok.encode(prompt, add_special_tokens=False).ids
        if model.max_prompt and len(ids) > model.max_prompt:
            raise HttpError(400, f"this prompt is {len(ids)} tokens; {model.name} takes at most "
                                 f"{model.max_prompt}", "invalid_request_error", "context_length_exceeded")
        room = (model.max_S or 1 << 30) - len(ids)
        if room < 1:
            raise HttpError(400, f"this prompt leaves no room for an answer ({model.max_S} positions)",
                            "invalid_request_error", "context_length_exceeded")
        want = max(1, min(int(max_tokens or 512), room))
        s = dict(GEN_SAMPLING)
        if sampling:
            s.update({k: v for k, v in sampling.items() if v is not None})
        seed = int.from_bytes(os.urandom(6), "little")
        stops = [str(v) for v in model.stop]
        body = " ".join([str(want), repr(float(s["temperature"])), str(int(s["top_k"] or 0)),
                         repr(float(s["top_p"])), repr(float(s["min_p"] or 0)),
                         repr(float(s["presence_penalty"] or 0)), str(seed),
                         str(len(stops))] + stops + [str(len(ids))] + [str(v) for v in ids])
        req_id, q = await conn.ask_stream(
            self._verb_for(model.host, model.port, "GEN", model.name, ("generate",)), body)
        out: list[int] = []
        sent = ""
        try:
            while True:
                line = await q.get()
                w = line.split(" ", 2)
                verb = w[0]
                if verb == "TOK":
                    # TOK lines carry newly produced token ids (the 0.22.x
                    # client appends them); decode cumulatively and emit only
                    # the tail that is safe to show (no partial UTF-8).
                    toks = [int(v) for v in w[2].split(" ")] if len(w) > 2 and w[2] else []
                    if toks:
                        out.extend(toks)
                        text = model.tok.decode(out, skip_special_tokens=True)
                        if text.startswith(sent) and not text.endswith("\ufffd"):
                            new = text[len(sent):]
                            if new:
                                sent = text
                                yield ("delta", new)
                elif verb == "OK":
                    finish = "length" if len(w) > 4 and w[4] == "length" else "stop"
                    n_ct = int(w[3]) if len(w) > 3 and w[3].isdigit() else len(out)
                    yield ("done", {"finish": finish,
                                    "usage": {"prompt_tokens": len(ids), "completion_tokens": n_ct,
                                              "total_tokens": len(ids) + n_ct}})
                    return
                elif verb == "ERR":
                    raise _refused(w)
                # other lines (progress notices) are ignored
        finally:
            conn.cancel(req_id)

    async def generate(self, model: BridgeModel, messages: list[dict], max_tokens: int,
                       sampling: Optional[dict] = None, stream: bool = False) -> Any:
        if not stream:
            parts, fin = [], None
            async for kind, payload in self._gen_stream(model, messages, max_tokens, sampling):
                if kind == "delta":
                    parts.append(payload)
                elif kind == "done":
                    fin = payload
            if fin is None:
                raise NpuError(500, "the NPU engine ended the generation without a final line",
                               "server_error")
            return "".join(parts), fin
        return self._gen_stream(model, messages, max_tokens, sampling)

    # ---- embeddings (EMB verb) -------------------------------------------

    async def embed(self, model: BridgeModel, texts: list[str]) -> tuple[list[list[float]], int]:
        """Returns (vectors, total prompt tokens encoded)."""
        conn = await self._connect(model.host, model.port)
        if not model.dims:
            raise HttpError(500, f"NPU model {model.name!r}: the engine reports no embedding dims",
                            "server_error")
        encoded = [model.tok.encode(t, add_special_tokens=True).ids for t in texts]
        for i, ids in enumerate(encoded):
            if model.max_S and len(ids) > model.max_S:
                raise HttpError(400, f"input {i} is {len(ids)} tokens; {model.name} takes at most "
                                     f"{model.max_S}", "invalid_request_error", "context_length_exceeded")
        n = len(encoded)
        L = max(len(x) for x in encoded)
        body = " ".join([str(n), str(L), str(model.dims)]
                        + [str(len(x)) for x in encoded]
                        + [str(v) for x in encoded for v in x + [model.pad] * (L - len(x))])
        r = await conn.ask(
            self._verb_for(model.host, model.port, "EMB", model.name, ("embedding", "transcribe")),
            body, timeout=300.0)
        w = r.split(" ")
        if w[0] == "ERR":
            raise _refused(w)
        if w[0] != "EMB" or len(w) < 4 + model.dims * n:
            raise NpuError(500, f"the NPU engine answered: {r[:200]}", "server_error")
        # values are uint32 bit patterns of float32 (as the 0.22.x client reads them)
        raw = struct.pack(f"<{model.dims * n}I", *[int(x) for x in w[4:4 + model.dims * n]])
        vals = list(struct.unpack(f"<{model.dims * n}f", raw))
        return ([vals[j * model.dims:(j + 1) * model.dims] for j in range(n)],
                sum(len(x) for x in encoded))
