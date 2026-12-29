"""CLI launcher for the vendor-neutral FedLoRA Music local web studio.

fedlora-web --client-dir clients/client-0 --model-backend toy
fedlora-web --client-dir clients/client-0 --model-backend acestep --model-root ../ACE-Step-1.5
"""

from __future__ import annotations

import argparse
import sys
import webbrowser
from pathlib import Path

from fedlora_music.cli import add_model_args
from fedlora_music_web.app import create_app
from fedlora_music_web.service import LocalStudioService


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    ap.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    ap.add_argument(
        "--client-dir",
        type=Path,
        default=Path("./clients/client-0"),
        help="Client data directory (default: ./clients/client-0)",
    )
    ap.add_argument(
        "--server-output-dir",
        type=Path,
        default=Path("./server_out"),
        help="Server global adapter output directory (default: ./server_out)",
    )
    ap.add_argument(
        "--app-dir",
        type=Path,
        default=Path("."),
        help="Repository/app folder containing pyproject.toml",
    )
    add_model_args(ap)
    ap.add_argument("--open", action="store_true", help="Open the UI in the default browser")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.host not in {"127.0.0.1", "localhost", "::1"}:
        print(
            f"WARNING: binding to {args.host} exposes local training and generation controls "
            "beyond loopback. Prefer 127.0.0.1.",
            file=sys.stderr,
        )
    backend = args.model_backend or ("acestep" if args.model_root else "toy")
    service = LocalStudioService(
        client_dir=args.client_dir,
        server_output_dir=args.server_output_dir,
        app_dir=args.app_dir,
        model_backend=backend,
        model_root=args.model_root,
        model_variant=args.model_variant or "",
    )
    app = create_app(service)
    url = f"http://{args.host}:{args.port}"
    print(f"FedLoRA Music Local Studio running at {url} (backend={backend})")
    if args.open:
        webbrowser.open(url)
    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    sys.exit(main())
