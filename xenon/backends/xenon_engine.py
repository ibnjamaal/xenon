"""llama.cpp backend: one llama-server process per model, spawned lazily on
first request and torn down on eviction.

llama-server already speaks the OpenAI wire format (chat/completions,
completions, embeddings, tokenize, streaming, tool calls, grammar-constrained
JSON), so this backend is process lifecycle + routing, not a re-implementation
of inference. Everything halogen's proprietary flash engine does with HGN1/HT4
checkpoints, the open stack does with standard GGUF quants.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import signal
import socket
import time
from typing import Any, Optional

import httpx

from ..config import EnginesConfig, ModelSpec
from ..errors import HttpError
from .base import Backend, gguf_bytes


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class LlamaHandle:
    def __init__(self, spec: ModelSpec, port: int, proc: asyncio.subprocess.Process,
                 log_path: Optional[str], client: httpx.AsyncClient):
        self.spec = spec
        self.port = port
        self.proc = proc
        self.log_path = log_path
        self.client = client
        self.base_url = f"http://127.0.0.1:{port}"


class LlamaCppBackend(Backend):
    name = "llamacpp"

    def __init__(self, engines: EnginesConfig, log_dir: str):
        self.engines = engines
        self.log_dir = log_dir
        self._binary: Optional[str] = None

    def resolve_binary(self) -> str:
        if self._binary:
            return self._binary
        configured = self.engines.llama_server
        found = configured if os.path.isabs(configured) else shutil.which(configured)
        if not found or not os.access(found, os.X_OK):
            raise HttpError(500, f"llama-server not found ({configured!r}); set engines.llama_server "
                                 "to an absolute path or put llama-server on PATH "
                                 "(scripts/build-llama-cpp.sh builds one)",
                            "server_error", "engine_not_found")
        self._binary = found
        return found

    def estimate_ram(self, spec: ModelSpec) -> int:
        # GGUF file size is the dominant resident term (weights are mmap'd but
        # touched); KV cache is accounted through ctx_size * parallel.
        base = gguf_bytes(spec)
        kv = 0
        if spec.ctx_size:
            kv = spec.ctx_size * (spec.parallel or 1) * 4096  # ~4 KiB/pos ballpark
        return base + kv

    async def load(self, spec: ModelSpec) -> LlamaHandle:
        binary = self.resolve_binary()
        if not os.path.isfile(spec.path or ""):
            raise HttpError(400, f"model {spec.id}: no GGUF at {spec.path!r} "
                                 "(scripts/fetch-model.sh downloads one from Hugging Face)",
                            "invalid_request_error", "model_file_missing")
        port = _free_port()
        args = [binary,
                "--model", spec.path,
                "--host", "127.0.0.1",
                "--port", str(port),
                "--no-webui"]
        if spec.ctx_size:
            args += ["--ctx-size", str(spec.ctx_size)]
        if spec.parallel:
            args += ["--parallel", str(spec.parallel)]
        if spec.task == "embedding":
            # current llama-server builds gate /v1/embeddings behind an
            # explicit flag even for embedding-arch models
            args += ["--embeddings"]
        if spec.gpu_layers is not None:
            args += ["--n-gpu-layers", str(spec.gpu_layers)]
        for lora in spec.lora:
            args += ["--lora", lora]
        args += list(spec.extra_args)

        os.makedirs(self.log_dir, exist_ok=True)
        log_path = os.path.join(self.log_dir, f"{spec.id}.log")
        log = open(log_path, "ab")
        proc = await asyncio.create_subprocess_exec(
            *args, stdout=log, stderr=asyncio.subprocess.STDOUT,
            start_new_session=True)
        client = httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}",
                                    timeout=httpx.Timeout(None, connect=5.0))
        # Wait for readiness: llama-server binds only once the model is up.
        deadline = time.time() + self.engines.load_timeout_s
        last_err = ""
        while time.time() < deadline:
            if proc.returncode is not None:
                tail = _log_tail(log_path)
                raise HttpError(503, f"model {spec.id}: llama-server exited rc={proc.returncode} during load.\n{tail}",
                                "server_error", "engine_crash")
            try:
                r = await client.get("/health")
                if r.status_code == 200:
                    return LlamaHandle(spec, port, proc, log_path, client)
                last_err = f"HTTP {r.status_code}"
            except Exception as e:
                last_err = str(e)[:120]
            await asyncio.sleep(0.5)
        await _terminate(proc, self.engines.stop_grace_s)
        raise HttpError(503, f"model {spec.id}: llama-server not ready within {self.engines.load_timeout_s:.0f}s "
                             f"(last: {last_err}); log: {log_path}",
                        "server_error", "engine_timeout")

    async def unload(self, handle: Any) -> None:
        try:
            await handle.client.aclose()
        except Exception:
            pass
        await _terminate(handle.proc, self.engines.stop_grace_s)

    def health(self) -> dict:
        return {"backend": self.name, "status": "ok",
                "binary": self._binary or self.engines.llama_server,
                "log_dir": self.log_dir}


def _log_tail(path: str, lines: int = 12) -> str:
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - 4096))
            data = f.read().decode("utf-8", "replace")
        return "\n".join(data.splitlines()[-lines:])
    except OSError:
        return "(no log)"


async def _terminate(proc: asyncio.subprocess.Process, grace: float) -> None:
    if proc.returncode is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        proc.terminate()
    try:
        await asyncio.wait_for(proc.wait(), timeout=grace)
    except asyncio.TimeoutError:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            proc.kill()
        await asyncio.wait_for(proc.wait(), timeout=5)
