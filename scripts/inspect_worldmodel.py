#!/usr/bin/env python3
"""Launches the interactive SC2 Replay & `L0` `Physics` World Model Inspector server.

Usage:
    PYTHONPATH=src .venv/bin/python scripts/inspect_worldmodel.py --port 8765
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from cosmicstar.worldmodel.core import paths, runtime
from cosmicstar.worldmodel.inspector import WorldModelInspector, extract_icons

INSPECTOR: WorldModelInspector | None = None
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
UI_DIR = os.path.join(
    REPO_ROOT, "src", "cosmicstar", "worldmodel", "inspector", "ui"
)
ASSET_DIRS = [
    os.path.join(REPO_ROOT, paths.ASSETS_DIR),
    os.path.join(UI_DIR, "assets"),
]

MIME_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".png": "image/png",
    ".svg": "image/svg+xml",
}


class InspectorHTTPHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args):
        pass

    def _send_json(self, data: dict, status: int = 200):
        raw = json.dumps(data).encode("utf-8")
        accept_enc = self.headers.get("Accept-Encoding", "")
        if "gzip" in accept_enc and len(raw) > 1024:
            body = gzip.compress(raw, compresslevel=5)
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Encoding", "gzip")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    def _send_file(self, full_path: str, cache: str = "no-cache"):
        ext = os.path.splitext(full_path)[1].lower()
        content_type = MIME_TYPES.get(ext, "application/octet-stream")
        with open(full_path, "rb") as f:
            data = f.read()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", cache)
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        assert INSPECTOR is not None
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)

        if path in ("/", "/index.html"):
            self._send_file(os.path.join(UI_DIR, "index.html"))
            return

        if path.startswith("/ui/"):
            rel_path = path[len("/ui/") :].lstrip("/")
            if ".." in rel_path:
                self._send_json({"error": "Forbidden"}, status=403)
                return
            full_path = os.path.join(UI_DIR, rel_path)
            if os.path.isfile(full_path):
                self._send_file(full_path)
                return
            self._send_json({"error": f"UI file not found: {path}"}, status=404)
            return

        if path.startswith("/assets/"):
            rel_path = path[len("/assets/") :].lstrip("/")
            if ".." in rel_path:
                self._send_json({"error": "Forbidden"}, status=403)
                return
            for base_dir in ASSET_DIRS:
                full_path = os.path.join(base_dir, rel_path)
                if os.path.isfile(full_path):
                    self._send_file(full_path, cache="public, max-age=86400")
                    return
            self._send_json({"error": f"Asset not found: {path}"}, status=404)
            return

        if path == "/api/init":
            self._send_json(
                {
                    "games": INSPECTOR.catalog,
                    "checkpoints": INSPECTOR.list_checkpoints(),
                    "active_ckpt": INSPECTOR.active_ckpt,
                }
            )
            return

        if path.startswith("/api/game/") and path.endswith("/timeline"):
            parts = path.strip("/").split("/")
            gid = parts[2]
            self._send_json(INSPECTOR.get_timeline(gid))
            return

        if path.startswith("/api/game/") and "/frame/" in path:
            parts = path.strip("/").split("/")
            gid = parts[2]
            loop_t = int(parts[4])
            win_len = int(qs.get("window", ["8"])[0])
            self._send_json(
                INSPECTOR.inspect_frame(gid, loop_t=loop_t, window_len=win_len)
            )
            return

        if path.startswith("/api/token/"):
            parts = path.strip("/").split("/")
            tok_idx = int(parts[2])
            self._send_json(INSPECTOR.query_token_details(tok_idx=tok_idx))
            return

        self._send_json({"error": f"Not found: {path}"}, status=404)

    def do_POST(self):
        assert INSPECTOR is not None
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}

        if path == "/api/checkpoint":
            ckpt_p = body.get("ckpt") or body.get("l0_ckpt")
            if ckpt_p and os.path.exists(ckpt_p):
                try:
                    INSPECTOR.load_checkpoint(ckpt_p)
                except ValueError as e:  # an incompatible checkpoint, refused
                    self._send_json(
                        {"error": str(e), "active_ckpt": INSPECTOR.active_ckpt},
                        status=400,
                    )
                    return
            self._send_json({"active_ckpt": INSPECTOR.active_ckpt})
            return

        if path.startswith("/api/game/") and "/frame/" in path:
            parts = path.strip("/").split("/")
            gid = parts[2]
            loop_t = int(parts[4])
            win_len = int(qs.get("window", ["8"])[0])
            self._send_json(
                INSPECTOR.inspect_frame(
                    gid, loop_t=loop_t, window_len=win_len, counterfactual=body
                )
            )
            return

        self._send_json({"error": f"Not found: {path}"}, status=404)


def main():
    global INSPECTOR
    runtime.configure_torch_env()
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--ckpt", default=paths.DEFAULT_L0_CKPT)
    args = ap.parse_args()

    print("Initializing CosmicStar WorldModelInspector on GPU...", flush=True)
    manifest_path = os.path.join(ASSET_DIRS[0], "icons", "manifest.json")
    if not os.path.exists(manifest_path):
        try:
            print("Extracting StarCraft II game icons from local CASC storage...", flush=True)
            extract_icons(out_dir=os.path.join(ASSET_DIRS[0], "icons"))
        except Exception as e:
            print(f"Warning: could not auto-extract SC2 game icons ({e}); falling back to SVGs.", flush=True)

    INSPECTOR = WorldModelInspector(ckpt="")
    if args.ckpt and os.path.exists(args.ckpt):
        try:
            INSPECTOR.load_checkpoint(args.ckpt)
        except ValueError as e:  # refused: start untrained rather than not at all
            print(f"Warning: {e}; running an untrained model", flush=True)
    if INSPECTOR.catalog:
        gid0 = INSPECTOR.catalog[0]["gid"]
        INSPECTOR.inspect_frame(gid0, loop_t=2000, window_len=8)
    server = ThreadingHTTPServer((args.host, args.port), InspectorHTTPHandler)
    print(
        f"WorldModel Inspector running at http://{args.host}:{args.port} "
        f"({len(INSPECTOR.catalog)} games loaded)",
        flush=True,
    )
    server.serve_forever()


if __name__ == "__main__":
    main()
