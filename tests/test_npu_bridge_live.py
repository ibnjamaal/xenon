"""Live tests for the halogen-NPU bridge.

These run against a real `halogen-npu listen` engine (0.22.x line protocol)
and SKIP automatically when no engine is reachable — they are proof-of-bridge
tests, not unit tests. Force them on/off with:

    OPENHALOGEN_NPU_LIVE=1        require an engine (fail when absent)
    OPENHALOGEN_NPU_ADDR=host:port   (default 127.0.0.1:8740)

The tokenizer dirs default to the halogen on-disk layout
(/models/npu/<name>/tokenizer inside a halogen container); override with
OPENHALOGEN_NPU_TOKENIZER_ROOT.
"""

import os
import socket
import sys

import pytest

from openhalogen.backends.npubridge import NpuBridgeBackend
from openhalogen.config import ModelSpec

ADDR = os.environ.get("OPENHALOGEN_NPU_ADDR", "127.0.0.1:8740")
TOKROOT = os.environ.get("OPENHALOGEN_NPU_TOKENIZER_ROOT", "/models/npu")
FORCE = os.environ.get("OPENHALOGEN_NPU_LIVE") == "1"

EMBED_CANDIDATES = ("qwen3-embedding-0.6b", "qwen3-embedding-4b")
GEN_CANDIDATES = ("qwen3.5-2b",)


def _reachable() -> bool:
    host, _, port = ADDR.rpartition(":")
    try:
        with socket.create_connection((host, int(port)), timeout=2):
            return True
    except OSError:
        return False


pytestmark = pytest.mark.skipif(
    not _reachable() and not FORCE,
    reason=f"no halogen-npu engine at {ADDR} (set OPENHALOGEN_NPU_LIVE=1 to require one)")


def _engine_names(backend: NpuBridgeBackend) -> list[str]:
    host, _, port = ADDR.rpartition(":")
    import asyncio
    asyncio.get_event_loop().run_until_complete(backend._connect(host, int(port)))
    info = backend._engine_info[(host, int(port))]
    entries = info.get("models") or [info]
    return sorted((m.get("model") or {}).get("name", "?") for m in entries)


def _spec(model_id: str, task: str) -> ModelSpec:
    host, _, port = ADDR.rpartition(":")
    h, p = host, int(port)
    return ModelSpec(id=model_id, backend="npubridge", task=task,
                     npu={"host": h, "port": p},
                     tokenizer_dir=os.path.join(TOKROOT, model_id, "tokenizer"))


@pytest.mark.asyncio
async def test_info_handshake_discovers_models():
    backend = NpuBridgeBackend()
    names = _engine_names(backend)
    assert names, "the engine reported no models"
    # whatever it serves, the handshake must parse (head.kind present)
    host, _, port = ADDR.rpartition(":")
    info = backend._engine_info[(host, int(port))]
    entries = info.get("models") or [info]
    assert all((m.get("head") or m.get("kind")) for m in entries)


@pytest.mark.asyncio
async def test_embed_through_live_engine():
    backend = NpuBridgeBackend()
    names = _engine_names(backend)
    pick = next((c for c in EMBED_CANDIDATES if c in names), None)
    if pick is None:
        pytest.skip("no embedding-head model on this engine")
    model = await backend.load(_spec(pick, "embedding"))
    assert model.kind == "embedding"
    assert model.dims > 0
    vecs, n_tokens = await backend.embed(model, ["the quick brown fox", "open source inference"])
    assert n_tokens > 0
    assert len(vecs) == 2
    for v in vecs:
        assert len(v) == model.dims
        assert all(x == x for x in v), "NaN in embedding"
        norm = sum(x * x for x in v) ** 0.5
        assert 0.1 < norm < 10.0, f"implausible norm {norm}"
    # distinct texts must not collapse to the same vector
    cos = sum(a * b for a, b in zip(*vecs)) / (
        (sum(a * a for a in vecs[0]) ** 0.5) * (sum(b * b for b in vecs[1]) ** 0.5))
    assert cos < 0.999


@pytest.mark.asyncio
async def test_generate_through_live_engine():
    backend = NpuBridgeBackend()
    names = _engine_names(backend)
    pick = next((c for c in GEN_CANDIDATES if c in names), None)
    if pick is None:
        pytest.skip("no generation-head model on this engine")
    model = await backend.load(_spec(pick, "generation"))
    messages = [{"role": "user", "content": "Reply with exactly: bridge works"}]
    text, fin = await backend.generate(model, messages, 48, {"temperature": 0.0}, stream=False)
    assert text.strip(), "empty generation"
    assert fin["finish"] in ("stop", "length")
    assert fin["usage"]["prompt_tokens"] > 0

    deltas = []
    async for kind, payload in await backend.generate(model, messages, 48,
                                                      {"temperature": 0.0}, stream=True):
        if kind == "delta":
            deltas.append(payload)
        elif kind == "done":
            break
    assert "".join(deltas).strip(), "empty stream"
