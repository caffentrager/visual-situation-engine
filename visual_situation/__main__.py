"""Command line entry point. Model downloads are deferred until first use."""

import argparse
import importlib
import os
from pathlib import Path

from .config import EngineConfig, load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.local.json"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--allow-remote", action="store_true")
    parser.add_argument("--enricher", metavar="MODULE:FUNCTION",
                        help="Opt in to running this trusted callable on redacted scene-change frames")
    args = parser.parse_args()
    runtime = Path(".runtime").resolve()
    os.environ.setdefault("HF_HOME", str(runtime / "huggingface"))
    os.environ.setdefault("TORCH_HOME", str(runtime / "torch"))
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

    from .api import create_app, is_loopback
    from .engine import Engine
    import uvicorn

    token = os.environ.get("VISION_API_TOKEN")
    if not is_loopback(args.host) and not args.allow_remote:
        parser.error("Non-loopback binding requires --allow-remote")
    if args.allow_remote and (not token or len(token) < 24):
        parser.error("Set VISION_API_TOKEN to at least 24 characters for --allow-remote")
    enricher = None
    if args.enricher:
        module, sep, function = args.enricher.partition(":")
        if not sep:
            parser.error("Expected --enricher MODULE:FUNCTION")
        enricher = getattr(importlib.import_module(module), function)
        if not callable(enricher):
            parser.error("The enricher must be callable")
    config = load_config(args.config) if args.config.exists() else EngineConfig()
    engine = Engine(config, args.config, enricher=enricher)
    app = create_app(token=token, allow_remote=args.allow_remote, engine=engine)
    uvicorn.run(app, host=args.host, port=args.port, proxy_headers=False, ws_max_size=65536)


if __name__ == "__main__":
    main()
