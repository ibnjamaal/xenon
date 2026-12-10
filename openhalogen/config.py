"""Configuration: one YAML file describing the server, the engines and the
model registry. Validation happens here, at load time, so a bad registry can
never reach a request.
"""

from __future__ import annotations

import os
from typing import Literal, Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

BackendName = Literal["llamacpp", "npubridge"]
TaskName = Literal["chat", "completion", "embedding", "generation"]

# Which public route a task answers on. Kept as data so server.py and the
# docs never disagree.
TASK_ROUTES = {
    "chat": "/v1/chat/completions",
    "completion": "/v1/completions",
    "embedding": "/v1/embeddings",
    "generation": "/v1/chat/completions",
}


class ServerConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    host: str = "127.0.0.1"
    port: int = Field(default=8731, ge=1, le=65535)
    api_key: Optional[str] = None  # when set, requests need "Authorization: Bearer <key>"
    cors: bool = False


class EnginesConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    # "llama-server" is looked up on PATH unless an absolute path is given.
    llama_server: str = "llama-server"
    llama_log_dir: Optional[str] = None  # default: <state dir>/logs
    load_timeout_s: float = Field(default=900.0, gt=0)
    stop_grace_s: float = Field(default=15.0, gt=0)


class EvictionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enabled: bool = True
    # Most models resident at once. Pinned models count toward the limit but
    # are never themselves evicted.
    max_loaded: int = Field(default=4, ge=1)
    # Optional RAM ceiling in GiB, estimated from GGUF file sizes. None = off.
    ram_budget_gib: Optional[float] = Field(default=None, gt=0)


class NpuEndpoint(BaseModel):
    model_config = ConfigDict(extra="forbid")
    host: str = "127.0.0.1"
    port: int = Field(default=8740, ge=1, le=65535)


class ModelSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    backend: BackendName
    task: TaskName = "chat"
    # llamacpp: path to a GGUF file. npubridge: unused (the engine already
    # holds the model; the id must match the model name the engine reports).
    path: Optional[str] = None
    # llamacpp tuning (all optional; only passed when set):
    ctx_size: Optional[int] = Field(default=None, ge=128)
    parallel: Optional[int] = Field(default=None, ge=1)
    gpu_layers: Optional[int] = Field(default=None, ge=0)
    lora: list[str] = Field(default_factory=list)
    extra_args: list[str] = Field(default_factory=list)
    # lifecycle:
    pin: bool = False       # never evicted
    preload: bool = False   # load at server start (still evictable unless pinned)
    # npubridge only:
    npu: Optional[NpuEndpoint] = None
    tokenizer_dir: Optional[str] = None  # dir holding tokenizer.json for client-side encoding
    # serving:
    aliases: list[str] = Field(default_factory=list)
    context_length: Optional[int] = Field(default=None, ge=1)  # advertised in /v1/models

    @model_validator(mode="after")
    def _check(self):
        if self.backend == "llamacpp":
            if not self.path:
                raise ValueError(f"model {self.id!r}: backend llamacpp needs a GGUF 'path'")
            if self.npu is not None or self.tokenizer_dir is not None:
                raise ValueError(f"model {self.id!r}: npu/tokenizer_dir are npubridge-only fields")
        else:
            if self.path:
                raise ValueError(f"model {self.id!r}: npubridge models have no 'path' (the engine holds the weights)")
            if self.npu is None:
                raise ValueError(f"model {self.id!r}: backend npubridge needs an 'npu' endpoint block")
            if not self.tokenizer_dir:
                raise ValueError(f"model {self.id!r}: npubridge needs 'tokenizer_dir' (the engine receives token ids)")
            if self.task == "completion":
                raise ValueError(f"model {self.id!r}: npubridge has no raw-completions route; use task chat")
        if self.task == "embedding" and self.backend == "llamacpp" and not self.path:
            raise ValueError(f"model {self.id!r}: embedding model needs its GGUF path")
        return self


class ModerationConfig(BaseModel):
    """Open-source /v1/moderations: a prompt-driven classifier running on any
    registered chat model (halogen uses its dedicated qwen3guard NPU models)."""
    model_config = ConfigDict(extra="forbid")
    model: str
    categories: list[str] = Field(default_factory=lambda: [
        "harassment", "harassment/threatening", "hate", "hate/threatening",
        "self-harm", "self-harm/intent", "self-harm/instructions",
        "sexual", "sexual/explicit", "violence", "violence/graphic",
        "self-harm", "drugs", "alcohol", "tobacco", "mortalities",
        "fraud", "other"])


class AppConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    server: ServerConfig = Field(default_factory=ServerConfig)
    engines: EnginesConfig = Field(default_factory=EnginesConfig)
    eviction: EvictionConfig = Field(default_factory=EvictionConfig)
    models: list[ModelSpec] = Field(default_factory=list)
    moderation: Optional[ModerationConfig] = None

    @model_validator(mode="after")
    def _check(self):
        ids: dict[str, str] = {}
        for m in self.models:
            for name in [m.id] + list(m.aliases):
                if name in ids:
                    raise ValueError(f"model name {name!r} is claimed by both {ids[name]!r} and {m.id!r}")
                ids[name] = m.id
        if self.moderation is not None:
            mod = self.moderation.model
            resolved = next((m.id for m in self.models if mod in (m.id, *m.aliases)), None)
            if resolved is None:
                raise ValueError(f"moderation.model {mod!r} names no registered model")
            spec = next(m for m in self.models if m.id == resolved)
            if spec.task not in ("chat", "generation"):
                raise ValueError(f"moderation.model {mod!r} must be a chat or generation model")
        return self

    def resolve(self, name: str) -> Optional[ModelSpec]:
        for m in self.models:
            if name == m.id or name in m.aliases:
                return m
        return None

    def state_dir(self) -> str:
        base = os.environ.get("OPENHALOGEN_HOME") or os.path.join(os.path.expanduser("~"), ".openhalogen")
        os.makedirs(base, exist_ok=True)
        return base


def load_config(path: str) -> AppConfig:
    with open(path, "rb") as f:
        raw = yaml.safe_load(f) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: the config must be a YAML mapping")
    try:
        return AppConfig.model_validate(raw)
    except Exception as e:  # pydantic raises rich errors; surface them plainly
        msg = str(e)
        for line in msg.splitlines():
            if line.startswith("      ") or "Value error" in line:
                msg = line.strip()
                break
        raise ValueError(f"{path}: invalid config — {msg}") from None
