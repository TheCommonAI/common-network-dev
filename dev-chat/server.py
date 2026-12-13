#!/usr/bin/env python3
"""Public guest chat gateway for a local Common-dev inference client."""
import argparse
import http.client
import json
import threading
import time
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent
MAX_BODY = 48 * 1024
MAX_HISTORY = 20
MAX_CHARS = 12000
MAX_TOKENS = 512

class Gateway(ThreadingHTTPServer):
    daemon_threads = True
    def __init__(self, address, api_port, parallel=1):
        super().__init__(address, Handler)
        self.api_port = api_port
        self.slots = threading.BoundedSemaphore(parallel)
        self.lock = threading.Lock()
        self.rates = OrderedDict()

    def admitted(self, key):
        now = time.monotonic()
        with self.lock:
            while self.rates and (now - next(iter(self.rates.values()))[0] > 60 or len(self.rates) >= 4096):
                self.rates.popitem(last=False)
            start, count = self.rates.pop(key, (now, 0))
            if now - start >= 60:
                start, count = now, 0
            self.rates[key] = (start, count + 1)
            return count < 6

class Handler(BaseHTTPRequestHandler):
    server_version = "Common Guest Chat"
    sys_version = ""
    disable_nagle_algorithm = True

    def setup(self):
        super().setup()
        self.connection.settimeout(20)

    def log_message(self, *_):
        pass  # Never log prompts or IP addresses.

    def headers_for(self, status, mime, length=None):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'")
        self.send_header("Connection", "close")
        self.close_connection = True
        if length is not None:
            self.send_header("Content-Length", str(length))
        self.end_headers()

    def json_response(self, status, obj):
        body = json.dumps(obj).encode()
        self.headers_for(status, "application/json", len(body))
        self.wfile.write(body)

    def upstream(self, method, path, payload=None, timeout=8):
        conn = http.client.HTTPConnection("127.0.0.1", self.server.api_port, timeout=timeout)
        try:
            conn.request(method, path, body=payload, headers={"Content-Type": "application/json"})
            return conn, conn.getresponse()
        except BaseException:
            conn.close()
            raise

    def do_GET(self):
        path = urlsplit(self.path).path
        assets = {"/": ("index.html", "text/html; charset=utf-8"), "/app.js": ("app.js", "text/javascript; charset=utf-8"), "/style.css": ("style.css", "text/css; charset=utf-8")}
        if path in assets:
            file, mime = assets[path]
            body = (ROOT / file).read_bytes()
            self.headers_for(200, mime, len(body))
            self.wfile.write(body)
        elif path == "/api/status":
            conn = None
            try:
                conn, response = self.upstream("GET", "/health")
                data = json.loads(response.read(65536))
                stages = data.get("stages", [])
                available = response.status == 200 and data.get("ready", True) and bool(stages) and all(s.get("peers", 0) > 0 for s in stages)
                self.json_response(200, {"available": available, "model": data.get("model"), "peers": data.get("peers", 0), "covered": sum(s.get("peers", 0) > 0 for s in stages), "stages": len(stages)})
            except (OSError, ValueError, http.client.HTTPException, TypeError):
                self.json_response(200, {"available": False, "model": None, "peers": 0, "covered": 0, "stages": 0})
            finally:
                if conn: conn.close()
        else:
            self.json_response(404, {"error": "Not found"})

    def do_POST(self):
        if urlsplit(self.path).path != "/api/chat":
            return self.json_response(404, {"error": "Not found"})
        origin = self.headers.get("Origin")
        if origin and urlsplit(origin).netloc != self.headers.get("Host"):
            return self.json_response(403, {"error": "Cross-origin requests are not allowed."})
        if self.headers.get("Content-Type", "").split(";")[0].strip() != "application/json":
            return self.json_response(415, {"error": "Use JSON."})
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_BODY:
                return self.json_response(413, {"error": "Conversation is too large."})
            body = json.loads(self.rfile.read(length))
            messages = body["messages"]
            if not isinstance(messages, list) or not 1 <= len(messages) <= MAX_HISTORY:
                raise ValueError()
            clean = []
            for i, msg in enumerate(messages):
                role = "user" if i % 2 == 0 else "assistant"
                if msg["role"] != role or not isinstance(msg["content"], str) or not msg["content"].strip():
                    raise ValueError()
                clean.append({"role": role, "content": msg["content"]})
            if clean[-1]["role"] != "user" or sum(len(m["content"]) for m in clean) > MAX_CHARS:
                raise ValueError()
        except (ValueError, KeyError, TypeError, OSError):
            return self.json_response(400, {"error": "Send a valid conversation of at most 12,000 characters."})
        # CF-Connecting-IP is trusted only because the service listens on loopback
        # and the documented ingress is a local Cloudflare tunnel.
        ip = self.headers.get("CF-Connecting-IP") or self.client_address[0]
        if not self.server.admitted(ip[:128]):
            return self.json_response(429, {"error": "Too many requests. Try again in a minute."})
        if not self.server.slots.acquire(blocking=False):
            return self.json_response(429, {"error": "The network is busy. Try again shortly."})
        conn = None
        started = False
        try:
            payload = json.dumps({"messages": clean, "stream": True, "max_tokens": MAX_TOKENS, "temperature": 0.7, "artifacts": False, "web_search": False})
            conn, response = self.upstream("POST", "/v1/chat/completions", payload, timeout=90)
            if response.status != 200:
                return self.json_response(503, {"error": "The model is not available or the network has incomplete layer coverage."})
            if not response.getheader("Content-Type", "").lower().startswith("text/event-stream"):
                return self.json_response(502, {"error": "Unexpected model response."})
            self.headers_for(200, "text/event-stream")
            started = True
            deadline = time.monotonic() + 240
            while time.monotonic() < deadline:
                line = response.readline(65536)
                if not line or len(line) >= 65536:
                    break
                self.wfile.write(line)
                self.wfile.flush()
                if line.strip() == b"data: [DONE]":
                    self.wfile.write(b"\n")
                    self.wfile.flush()
                    break
        except (OSError, http.client.HTTPException):
            if not started:
                try: self.json_response(503, {"error": "Cannot reach the Common-dev model. Try again later."})
                except OSError: pass
        finally:
            if conn: conn.close()
            self.server.slots.release()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8788)
    parser.add_argument("--api-port", type=int, default=11441)
    parser.add_argument("--parallel", type=int, choices=range(1, 5), default=1)
    args = parser.parse_args()
    server = Gateway(("127.0.0.1", args.port), args.api_port, args.parallel)
    print(f"Common guest chat: http://127.0.0.1:{args.port}", flush=True)
    try: server.serve_forever()
    except KeyboardInterrupt: pass
    finally: server.server_close()

if __name__ == "__main__":
    main()
