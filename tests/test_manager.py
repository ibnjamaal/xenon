"""Lazy-load + LRU eviction semantics, exercised with a fake backend (no
llama-server, no models on disk — this is the contract the real backends
plug into)."""

import asyncio

import pytest

from openhalogen.config import AppConfig
from openhalogen.manager import ModelManager, ModelState


class FakeBackend:
    name = "fake"

    def __init__(self):
        self.loads = []
        self.unloads = []
        self.ram = 1024

    async def load(self, spec):
        self.loads.append(spec.id)
        return object()

    async def unload(self, handle):
        self.unloads.append(handle)

    def estimate_ram(self, spec):
        return self.ram

    def health(self):
        return {"backend": self.name}


def make_config(n, **eviction):
    from openhalogen.config import ModelSpec
    return AppConfig(models=[
        ModelSpec(id=f"m{i}", backend="llamacpp", task="chat", path=f"/m{i}.gguf",
                  **({"pin": True} if eviction.get("pin_first") and i == 0 else {}))
        for i in range(n)])


@pytest.fixture
def mgr():
    backend = FakeBackend()
    config = make_config(4)
    m = ModelManager(config, {"llamacpp": backend, "npubridge": FakeBackend()})
    return m, backend


@pytest.mark.asyncio
async def test_cold_start_nothing_loaded(mgr):
    m, backend = mgr
    assert m.ready_ids() == []
    assert backend.loads == []


@pytest.mark.asyncio
async def test_lazy_load_on_first_use(mgr):
    m, backend = mgr
    async with m.use("m0"):
        pass
    assert backend.loads == ["m0"]


@pytest.mark.asyncio
async def test_second_use_does_not_reload(mgr):
    m, backend = mgr
    async with m.use("m0"):
        pass
    async with m.use("m0"):
        pass
    assert backend.loads == ["m0"]  # loaded once


@pytest.mark.asyncio
async def test_lru_eviction_over_max_loaded(mgr):
    m, backend = mgr
    m.config.eviction.max_loaded = 2
    for name in ("m0", "m1", "m2"):
        async with m.use(name):
            pass
        await asyncio.sleep(0.01)  # distinct last_used timestamps
    assert sorted(backend.unloads) and len(m.ready_ids()) == 2
    assert "m0" not in m.ready_ids()  # least recently used went first
    assert set(m.ready_ids()) == {"m1", "m2"}


@pytest.mark.asyncio
async def test_pinned_models_never_evicted(mgr):
    m, backend = mgr
    m.config.models[0].pin = True
    m.config.eviction.max_loaded = 1
    for name in ("m0", "m1", "m2", "m3"):
        async with m.use(name):
            pass
        await asyncio.sleep(0.01)
    assert "m0" in m.ready_ids()  # pinned survives
    assert len(m.ready_ids()) <= 2


@pytest.mark.asyncio
async def test_in_use_model_not_evicted(mgr):
    m, backend = mgr
    m.config.eviction.max_loaded = 1
    async with m.use("m0"):
        # while m0 is held by a request, loading m1 must not evict m0
        async with m.use("m1"):
            assert m.ready_ids() == ["m0", "m1"] or "m0" in m.ready_ids()
    assert "m0" in backend.loads


@pytest.mark.asyncio
async def test_ram_budget_eviction(mgr):
    m, backend = mgr
    backend.ram = 500
    m.config.eviction.max_loaded = 100
    m.config.eviction.ram_budget_gib = 1 / (1024 ** 2)  # ~0.5 MiB -> 2 models fit
    for name in ("m0", "m1", "m2"):
        async with m.use(name):
            pass
        await asyncio.sleep(0.01)
    assert len(m.ready_ids()) == 2


@pytest.mark.asyncio
async def test_load_failure_marked_error_and_retried(mgr):
    m, backend = mgr

    async def boom(spec):
        backend.loads.append(spec.id)
        raise RuntimeError("disk on fire")

    backend.load = boom
    from openhalogen.errors import HttpError
    with pytest.raises(HttpError):
        async with m.use("m0"):
            pass
    assert m._residents["m0"].state is ModelState.ERROR

    async def ok(spec):
        backend.loads.append(spec.id)
        return object()

    backend.load = ok
    async with m.use("m0"):
        pass
    assert backend.loads == ["m0", "m0"]  # retried after the failure


@pytest.mark.asyncio
async def test_unknown_model_404(mgr):
    m, _ = mgr
    from openhalogen.errors import HttpError
    with pytest.raises(HttpError) as ei:
        async with m.use("nope"):
            pass
    assert ei.value.status == 404
