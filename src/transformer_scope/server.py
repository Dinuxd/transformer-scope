"""Dependency-free local HTTP server for the TransformerScope dashboard."""

from __future__ import annotations

import argparse
import json
import mimetypes
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from .predictor import Predictor
from .paths import default_model_path
from .web_api import APIError, DashboardAPI


WEB_ROOT = Path(__file__).with_name("web")
STATIC_FILES = {
    "/": "index.html",
    "/index.html": "index.html",
    "/app.js": "app.js",
    "/styles.css": "styles.css",
}
MAX_REQUEST_BYTES = 1_000_000


def make_handler(api: DashboardAPI) -> type[BaseHTTPRequestHandler]:
    class DashboardHandler(BaseHTTPRequestHandler):
        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/api/status":
                self._send_json(HTTPStatus.OK, api.status())
                return
            filename = STATIC_FILES.get(self.path)
            if filename is None:
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            data = (WEB_ROOT / filename).read_bytes()
            mime_type = mimetypes.guess_type(filename)[0] or "application/octet-stream"
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", f"{mime_type}; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self) -> None:  # noqa: N802
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= MAX_REQUEST_BYTES:
                    raise APIError("Request body is empty or too large")
                raw = self.rfile.read(length)
                payload = json.loads(raw.decode("utf-8"))
                if not isinstance(payload, dict):
                    raise APIError("JSON request body must be an object")
                result = api.handle(self.path, payload)
                self._send_json(HTTPStatus.OK, {"ok": True, "result": result})
            except (APIError, ValueError, json.JSONDecodeError) as error:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(error)})
            except Exception as error:  # pragma: no cover - last-resort server boundary
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"ok": False, "error": f"Internal error: {type(error).__name__}"},
                )

        def log_message(self, format: str, *args: Any) -> None:
            print(f"[dashboard] {self.address_string()} {format % args}")

    return DashboardHandler


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the local TransformerScope dashboard")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--model",
        type=Path,
        default=default_model_path(),
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    print(f"Loading model from {args.model}...")
    api = DashboardAPI(Predictor(args.model, args.device))
    server = ThreadingHTTPServer((args.host, args.port), make_handler(api))
    print(f"TransformerScope dashboard: http://{args.host}:{args.port}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping dashboard.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
