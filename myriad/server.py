"""Local HTTP API. Nothing leaves the computer and no message text is logged or stored.

    python -m myriad.server --model weights
    curl -s localhost:8770/v1/classify -H 'Content-Type: application/json' -d '{"messages": "I had a rough day"}'
"""
import argparse
import json
import os
import secrets
from http.server import BaseHTTPRequestHandler, HTTPServer

from .model import Myriad

LIMIT = 64 * 1024
FIELDS = {"messages", "preset", "experimental", "cutoff"}


class Handler(BaseHTTPRequestHandler):
    timeout = 10
    model = token = None

    def log_message(self, *args):
        pass

    def reply(self, code, data):
        raw = json.dumps(data).encode()
        self.send_response(code)
        for k, v in (("Content-Type", "application/json"), ("Cache-Control", "no-store"), ("Content-Length", str(len(raw)))):
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(raw)

    def allowed(self):
        """Web pages are refused. A token is checked when one is set."""
        sent = self.headers.get("Authorization", "").encode()
        return not self.headers.get("Origin") and (not self.token or secrets.compare_digest(sent, b"Bearer " + self.token))

    def do_GET(self):
        if not self.allowed():
            return self.reply(403, {"error": "not allowed"})
        if self.path != "/health":
            return self.reply(404, {"error": "not found"})
        self.reply(200, {"ok": True, "model": self.model.config["version"]})

    def do_POST(self):
        if not self.allowed():
            return self.reply(403, {"error": "not allowed"})
        if self.path != "/v1/classify":
            return self.reply(404, {"error": "not found"})
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if self.headers.get_content_type() != "application/json" or not 0 < size <= LIMIT:
                raise ValueError(f"send JSON of at most {LIMIT // 1024} KiB")
            body = json.loads(self.rfile.read(size).decode("utf8"))
            if not isinstance(body, dict) or "messages" not in body or set(body) - FIELDS:
                raise ValueError(f"allowed fields: {', '.join(sorted(FIELDS))}")
            if not isinstance(body.get("experimental", False), bool) or not isinstance(body.get("preset", ""), str):
                raise ValueError("preset must be text and experimental must be true or false")
            result = self.model.classify(**body)
        except (ValueError, RecursionError) as e:
            message = "invalid JSON" if isinstance(e, (json.JSONDecodeError, UnicodeDecodeError, RecursionError)) else str(e)
            return self.reply(400, {"error": message})
        except Exception:
            return self.reply(500, {"error": "the model could not read this message"})
        self.reply(200, result)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="folder with the weights, or a Hugging Face model name")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8770)
    p.add_argument("--device", default="cpu", choices=("cpu", "mps", "cuda"))
    a = p.parse_args()
    token = os.environ.get("MYRIAD_TOKEN", "")
    if a.host not in ("127.0.0.1", "localhost", "::1") and len(token) < 32:
        p.error("set MYRIAD_TOKEN (32 or more characters) before listening beyond this computer")
    Handler.model, Handler.token = Myriad.from_pretrained(a.model, a.device), token.encode()
    with HTTPServer((a.host, a.port), Handler) as server:
        print(f"Myriad is listening on http://{a.host}:{a.port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
