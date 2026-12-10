"""Backend interface. A backend owns one model's lifecycle: load (spawn /
connect), unload, and an approximate RAM estimate for the eviction budget.
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from typing import Any

from ..config import ModelSpec


class Backend(ABC):
    name: str = "base"

    @abstractmethod
    async def load(self, spec: ModelSpec) -> Any:
        """Bring the model to ready state; return an opaque handle."""

    @abstractmethod
    async def unload(self, handle: Any) -> None:
        """Release the model. Must be idempotent."""

    @abstractmethod
    def estimate_ram(self, spec: ModelSpec) -> int:
        """Approximate resident bytes, for the eviction budget."""

    def health(self) -> dict:
        return {"backend": self.name, "status": "ok"}


def gguf_bytes(spec: ModelSpec) -> int:
    """File size of a model's GGUF (0 when unknown) — the RAM estimate's base."""
    try:
        if spec.path and os.path.isfile(spec.path):
            return os.path.getsize(spec.path)
    except OSError:
        pass
    return 0
