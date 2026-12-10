"""Command line: openhalogen serve / check / models."""

from __future__ import annotations

import argparse
import sys

from . import __version__
from .config import load_config


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="openhalogen",
                                 description="open-source multi-model OpenAI-compatible inference server")
    ap.add_argument("--version", action="version", version=f"openhalogen {__version__}")
    sub = ap.add_subparsers(dest="cmd")

    serve = sub.add_parser("serve", help="run the server (default)")
    serve.add_argument("-c", "--config", required=True, help="path to models.yaml")
    serve.add_argument("--host", default=None, help="override server.host")
    serve.add_argument("--port", type=int, default=None, help="override server.port")
    serve.add_argument("--check-only", action="store_true", help="validate the config and exit")

    check = sub.add_parser("check", help="validate a config and print the registry")
    check.add_argument("-c", "--config", required=True)

    sub.add_parser("version", help="print the version")

    args = ap.parse_args(argv)

    if args.cmd in (None, "serve"):
        cfg_path = getattr(args, "config", None)
        if not cfg_path:
            ap.error("serve needs -c/--config models.yaml")
        config = load_config(cfg_path)
        if getattr(args, "host", None):
            config.server.host = args.host
        if getattr(args, "port", None):
            config.server.port = args.port
        if getattr(args, "check_only", False):
            _print_registry(config)
            return 0
        return _serve(config)

    if args.cmd == "check":
        config = load_config(args.config)
        _print_registry(config)
        return 0

    print(f"openhalogen {__version__}")
    return 0


def _print_registry(config) -> None:
    print(f"openhalogen {__version__} — config OK")
    print(f"  listen:   {config.server.host}:{config.server.port}"
          + ("  (api key required)" if config.server.api_key else ""))
    ev = config.eviction
    print(f"  eviction: {'on' if ev.enabled else 'off'}, max_loaded={ev.max_loaded}, "
          + (f"ram_budget={ev.ram_budget_gib} GiB" if ev.ram_budget_gib else "ram_budget=off"))
    print(f"  models ({len(config.models)}), all lazy-load on first request:")
    for m in config.models:
        extra = []
        if m.backend == "llamacpp":
            extra.append(f"gguf={m.path}")
            if m.ctx_size:
                extra.append(f"ctx={m.ctx_size}")
        else:
            extra.append(f"npu={m.npu.host}:{m.npu.port}")
            extra.append(f"tokenizer={m.tokenizer_dir}")
        if m.pin:
            extra.append("pinned")
        if m.preload:
            extra.append("preload")
        print(f"    - {m.id:<28} {m.backend:<10} {m.task:<10} {'; '.join(extra)}")
        for a in m.aliases:
            print(f"      alias: {a}")
    if config.moderation:
        print(f"  moderations: prompt-driven on model {config.moderation.model!r}")


def _serve(config) -> int:
    import uvicorn
    from .server import build_app
    app = build_app(config)
    _print_registry(config)
    print("openhalogen: serving (Ctrl-C to stop; loaded models unload by LRU "
          "when the eviction budget is exceeded)", flush=True)
    uvicorn.run(app, host=config.server.host, port=config.server.port,
                log_level="info")
    return 0


if __name__ == "__main__":
    sys.exit(main())
