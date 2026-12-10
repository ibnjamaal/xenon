import pytest

from openhalogen.config import AppConfig, load_config


def write(tmp_path, text):
    p = tmp_path / "models.yaml"
    p.write_text(text)
    return str(p)


def test_minimal_config_loads(tmp_path):
    cfg = load_config(write(tmp_path, """
models:
  - id: a
    backend: llamacpp
    task: chat
    path: /models/a.gguf
"""))
    assert len(cfg.models) == 1
    assert cfg.server.port == 8731
    assert cfg.eviction.max_loaded == 4


def test_llamacpp_without_path_rejected(tmp_path):
    with pytest.raises(ValueError):
        load_config(write(tmp_path, """
models:
  - id: a
    backend: llamacpp
    task: chat
"""))


def test_npubridge_requires_endpoint_and_tokenizer(tmp_path):
    with pytest.raises(ValueError):
        load_config(write(tmp_path, """
models:
  - id: a
    backend: npubridge
    task: generation
"""))
    with pytest.raises(ValueError):
        load_config(write(tmp_path, """
models:
  - id: a
    backend: npubridge
    task: generation
    npu: {host: 127.0.0.1, port: 8740}
"""))


def test_npubridge_rejects_gguf_fields(tmp_path):
    with pytest.raises(ValueError):
        load_config(write(tmp_path, """
models:
  - id: a
    backend: npubridge
    task: generation
    path: /models/a.gguf
    npu: {host: 127.0.0.1, port: 8740}
    tokenizer_dir: /tok
"""))


def test_duplicate_ids_and_aliases_rejected(tmp_path):
    with pytest.raises(ValueError):
        load_config(write(tmp_path, """
models:
  - id: a
    backend: llamacpp
    task: chat
    path: /a.gguf
  - id: b
    backend: llamacpp
    task: chat
    path: /b.gguf
    aliases: [a]
"""))


def test_alias_resolution(tmp_path):
    cfg = load_config(write(tmp_path, """
models:
  - id: a
    backend: llamacpp
    task: chat
    path: /a.gguf
    aliases: [tiny]
"""))
    assert cfg.resolve("tiny").id == "a"
    assert cfg.resolve("nope") is None


def test_moderation_must_name_a_chat_model(tmp_path):
    with pytest.raises(ValueError):
        load_config(write(tmp_path, """
models:
  - id: emb
    backend: llamacpp
    task: embedding
    path: /e.gguf
moderation:
  model: emb
"""))


def test_example_config_is_valid():
    import os
    path = os.path.join(os.path.dirname(__file__), "..", "examples", "models.yaml")
    cfg = load_config(path)
    assert len(cfg.models) >= 3
