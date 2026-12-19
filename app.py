"""Loopback-only demo and isolated oMLX lifecycle. No request history or actions."""

import argparse
import json
import os
import shutil
import signal
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

from task import MODEL, ROUTES, request

ROOT = Path(__file__).resolve().parent
RUNTIME = ROOT / "runtime"
LIBRARY = RUNTIME / "library"
BASE = "Inkling-2-Mini-oQ4e-mtp"
GEMMA = "gemma-4-26B-A4B-it-4bit"
RIDGE = MODEL + "-Ridge"
MODELS = {
    "release": MODEL,
    "ridge_export": RIDGE,
    "ink": BASE,
    "gem": GEMMA,
    "ink_full": BASE,
}
URL = "http://127.0.0.1:18011/v1"
LOCAL = build_opener(ProxyHandler({}))
LOCK = threading.BoundedSemaphore(3)


def api(path, body=None, timeout=180):
    req = Request(
        URL + path,
        data=json.dumps(body).encode() if body else None,
        headers={"Content-Type": "application/json"},
    )
    with LOCAL.open(req, timeout=timeout) as r:
        return json.load(r)


def available():
    try:
        return [m["id"] for m in api("/models", timeout=3)["data"]]
    except (URLError, TimeoutError, ValueError, KeyError):
        return []


def classify(key, text):
    payload = request(text, MODELS[key], key in ["gem", "ink_full"])
    if key == "gem":
        payload.pop("reasoning_effort")
        payload.pop("thinking_budget")
        payload["chat_template_kwargs"] = {"enable_thinking": False}
        payload["max_tokens"] = 32
    with LOCK:
        start = time.monotonic()
        resp = api("/chat/completions", payload)
    raw = (resp["choices"][0]["message"].get("content") or "").strip()
    return dict(
        model=resp["model"],
        label=raw if raw in ROUTES else None,
        raw=raw,
        ms=round((time.monotonic() - start) * 1000),
        tokens=resp.get("usage", {}).get("prompt_tokens"),
    )


class Handler(BaseHTTPRequestHandler):
    def reply(self, data, code=200, mime="application/json"):
        if not isinstance(data, bytes):
            data = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'",
        )
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def local(self):
        port = self.server.server_port
        allowed = {f"127.0.0.1:{port}", f"localhost:{port}"}
        return self.headers.get("Host") in allowed and self.headers.get("Origin") in {
            None,
            *("http://" + a for a in allowed),
        }

    def do_GET(self):
        if not self.local():
            return self.reply({}, 403)
        paths = {
            "/": ("index.html", "text/html"),
            "/style.css": ("style.css", "text/css"),
            "/app.js": ("app.js", "text/javascript"),
            "/icon.svg": ("icon.svg", "image/svg+xml"),
        }
        if self.path in paths:
            name, mime = paths[self.path]
            return self.reply((ROOT / "web" / name).read_bytes(), mime=mime)
        if self.path == "/status":
            return self.reply(dict(routes=ROUTES, models=MODELS, available=available()))
        if self.path == "/report":
            report = ROOT / "runs/report.json"
            if not report.exists():
                return self.reply({}, 404)
            return self.reply(report.read_bytes())
        if self.path == "/training":
            path = ROOT / "runs/training_view.json"
            if path.exists():
                return self.reply(path.read_bytes())
            return self.reply({}, 404)
        if self.path == "/predictions":
            path = ROOT / "runs/predictions.jsonl"
            return self.reply(
                list(map(json.loads, path.read_text().splitlines()))
                if path.exists()
                else []
            )
        return self.reply({}, 404)

    def do_POST(self):
        if not self.local():
            return self.reply({}, 403)
        if self.path != "/classify":
            return self.reply({}, 404)
        try:
            n = int(self.headers.get("Content-Length", "-1"))
            if (
                not 0 < n <= 4096
                or self.headers.get_content_type() != "application/json"
            ):
                raise ValueError()
            data = json.loads(self.rfile.read(n))
            text = data["text"].strip()
            key = data["key"]
            if not 0 < len(text) <= 400 or "<|" in text or key not in MODELS:
                raise ValueError()
        except (ValueError, KeyError, TypeError, AttributeError):
            return self.reply(
                dict(error="Enter a short request without special tokens."), 400
            )
        try:
            return self.reply(classify(key, text))
        except HTTPError as e:
            return self.reply(
                dict(error=f"oMLX returned HTTP {e.code}. Check runtime/omlx.log."), 502
            )
        except (OSError, ValueError, KeyError, IndexError):
            return self.reply(
                dict(error="No response from oMLX. Check runtime/omlx.log."), 503
            )


def start_engine():
    LIBRARY.mkdir(parents=True, exist_ok=True)
    for name, path in [
        (MODEL, ROOT / "release" / MODEL),
        (RIDGE, ROOT / "release" / RIDGE),
        (BASE, ROOT / "models/ink"),
        (GEMMA, ROOT / "models/gem"),
    ]:
        link = LIBRARY / name
        if not path.exists():
            raise SystemExit(f"Missing {path}")
        if not link.is_symlink():
            link.symlink_to(path, target_is_directory=True)
        if link.resolve() != path:
            raise SystemExit(f"Unexpected model link {link}")
    exe = shutil.which("omlx") or "/opt/homebrew/bin/omlx"
    with (RUNTIME / "omlx.log").open("ab") as log:
        return subprocess.Popen(
            [
                exe,
                "serve",
                "--host",
                "127.0.0.1",
                "--port",
                "18011",
                "--headless",
                "--base-path",
                str(RUNTIME / "omlx"),
                "--model-dir",
                str(LIBRARY),
                "--no-cache",
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            env=dict(os.environ, HF_HUB_OFFLINE="1"),
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--open", action="store_true")
    parser.add_argument(
        "--ui-only",
        action="store_true",
        help="Use an already running demo engine on 18011",
    )
    args = parser.parse_args()
    url = "http://127.0.0.1:18765"
    if args.open:
        try:
            with LOCAL.open(url + "/status", timeout=4) as r:
                if json.load(r)["models"] == MODELS:
                    subprocess.run(["open", url], check=True)
                    return
        except (OSError, ValueError, KeyError):
            pass
    server = ThreadingHTTPServer(("127.0.0.1", 18765), Handler)
    engine = None
    signal.signal(signal.SIGTERM, lambda *_: exit(0))
    try:
        if not args.ui_only and not set(MODELS.values()).issubset(available()):
            engine = start_engine()
            for _ in range(120):
                if engine.poll() is not None:
                    raise SystemExit("oMLX exited. Check runtime/omlx.log")
                if set(MODELS.values()).issubset(available()):
                    break
                time.sleep(1)
            else:
                raise SystemExit("Models unavailable. Check runtime/omlx.log")
        print("Switchboard is ready at", url, flush=True)
        if args.open:
            subprocess.Popen(["open", url])
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        if engine is not None and engine.poll() is None:
            engine.terminate()
            engine.wait(timeout=45)


if __name__ == "__main__":
    main()
