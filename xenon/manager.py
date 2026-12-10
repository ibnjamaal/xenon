"""The lazy-load + LRU model manager.

This is xenon's headline difference from a stock single-model server:
every registered model — main LLM included — starts COLD. The first request
naming it loads it (xenon: spawns a xenon-engine for that GGUF; npubridge:
verifies the engine and tokenizer), and once the residency budget is exceeded
the least-recently-used non-pinned model is unloaded. This mirrors how halogen
lazy-loads its NPU side models, generalized to every model the server serves.
"""

from __future__ import annotations

import asyncio
import os
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional

from .config import AppConfig, ModelSpec
from .errors import HttpError, model_not_found


class ModelState(str, Enum):
    COLD = "cold"          # registered, not in memory
    LOADING = "loading"    # load in progress; requests queue
    READY = "ready"        # resident and serving
    ERROR = "error"        # last load failed; retry on next request


@dataclass
class Resident:
    spec: ModelSpec
    state: ModelState = ModelState.COLD
    handle: Any = None             # backend-specific loaded handle (opaque to the manager)
    loaded_at: float = 0.0
    last_used: float = 0.0
    in_use: int = 0                # active requests holding this model
    error: str = ""
    _load_lock: asyncio.Lock = field(default_factory=asyncio.Lock)


class ModelManager:
    def __init__(self, config: AppConfig, backends: dict):
        self.config = config
        self.backends = backends
        self._residents: dict[str, Resident] = {m.id: Resident(spec=m) for m in config.models}
        self._evict_lock = asyncio.Lock()
        self._ram_bytes = 0

    # ---- registry surface -------------------------------------------------

    def spec(self, name: str) -> Optional[ModelSpec]:
        return self.config.resolve(name)

    def status(self) -> dict:
        out = {}
        for mid, r in self._residents.items():
            out[mid] = {"state": r.state.value, "backend": r.spec.backend, "task": r.spec.task,
                        "last_used": r.last_used or None, "in_use": r.in_use,
                        "pinned": r.spec.pin, "error": r.error or None}
        return out

    def ready_ids(self) -> list[str]:
        return sorted(mid for mid, r in self._residents.items() if r.state is ModelState.READY)

    # ---- request path -----------------------------------------------------

    @asynccontextmanager
    async def use(self, name: str):
        """Acquire a model for one request: lazy-load if cold, track use,
        release and run the eviction check afterwards."""
        spec = self.spec(name)
        if spec is None:
            raise model_not_found(name, [m.id for m in self.config.models])
        r = self._residents[spec.id]
        if r.state is not ModelState.READY:
            await self._load(r)
        r.last_used = time.time()
        r.in_use += 1
        try:
            yield r
        finally:
            r.in_use -= 1
            await self._maybe_evict()

    async def _load(self, r: Resident):
        async with r._load_lock:
            if r.state is ModelState.READY:
                return
            backend = self.backends.get(r.spec.backend)
            if backend is None:
                raise HttpError(500, f"no backend registered for {r.spec.backend!r}", "server_error")
            r.state = ModelState.LOADING
            r.error = ""
            try:
                r.handle = await backend.load(r.spec)
                r.state = ModelState.READY
                r.loaded_at = time.time()
                r.last_used = r.loaded_at
                self._ram_bytes += backend.estimate_ram(r.spec)
            except Exception as e:
                r.state = ModelState.ERROR
                r.error = str(e)[:500]
                raise HttpError(503, f"loading {r.spec.id} failed: {e}", "server_error", "model_load_failed") from e
            await self._maybe_evict()

    async def _maybe_evict(self):
        ev = self.config.eviction
        if not ev.enabled:
            return
        async with self._evict_lock:
            while True:
                resident = [r for r in self._residents.values()
                            if r.state is ModelState.READY and not r.spec.pin and r.in_use == 0]
                over_count = len(resident) + self._pinned_count() > ev.max_loaded
                over_ram = (ev.ram_budget_gib is not None
                            and self._ram_bytes > ev.ram_budget_gib * (1024 ** 3))
                if not (over_count or over_ram):
                    return
                victim = min(resident, key=lambda r: r.last_used) if resident else None
                if victim is None:
                    return  # everything resident is pinned or in use
                await self._unload(victim)

    def _pinned_count(self) -> int:
        return sum(1 for r in self._residents.values()
                   if r.state is ModelState.READY and r.spec.pin)

    async def _unload(self, r: Resident):
        backend = self.backends.get(r.spec.backend)
        r.state = ModelState.COLD
        handle, r.handle = r.handle, None
        if backend is not None and handle is not None:
            self._ram_bytes -= backend.estimate_ram(r.spec)
            try:
                await backend.unload(handle)
            except Exception:
                pass

    async def preload(self):
        """Load every model marked preload at startup (best effort: a failure
        is logged by the caller and does not stop the server)."""
        for r in self._residents.values():
            if r.spec.preload and r.state is ModelState.COLD:
                try:
                    await self._load(r)
                except HttpError as e:
                    print(f"xenon: preload of {r.spec.id} failed: {e.message}", flush=True)

    async def shutdown(self):
        for r in list(self._residents.values()):
            if r.handle is not None:
                await self._unload(r)
