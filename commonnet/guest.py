#!/usr/bin/env python3
"""Public guest chat gateway for a local Common-dev inference client."""
import argparse
import hmac
import signal
import subprocess
import sys
import tempfile
import urllib.request
import urllib.error
import secrets
import os
import re
import shutil
import urllib.parse
import http.client
import json
import queue
import socket
import threading
import time
from collections import OrderedDict, deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

ORIGIN = "https://common-dev-chat.vercel.app"
MAX_BODY = 48 * 1024
MAX_HISTORY = 20
MAX_CHARS = 12000
MAX_TOKENS = 512
HEARTBEAT_SECONDS = 10
MODEL_IDLE_SECONDS = 180
MODEL_TOTAL_SECONDS = 1800
MAX_EVENT_BYTES = 65536

class Gateway(ThreadingHTTPServer):
    daemon_threads = True
    def __init__(self, address, api_port, parallel=1):
        super().__init__(address, Handler)
        self.api_port = api_port
        self.token = secrets.token_urlsafe(32)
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
        self.send_header("Access-Control-Allow-Origin", ORIGIN)
        self.send_header("Vary", "Origin")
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
            # HTTPConnection detaches the socket for a Connection: close response.
            # Retain it so a disconnected guest can interrupt an upstream reader.
            conn.guest_socket = conn.sock
            return conn, conn.getresponse()
        except BaseException:
            conn.close()
            raise

    def authorized(self):
        if self.headers.get("Origin") != ORIGIN:
            self.json_response(403, {"error": "Invalid origin."})
            return False
        supplied = self.headers.get("Authorization", "")
        if not hmac.compare_digest(supplied.encode(), ("Bearer " + self.server.token).encode()):
            self.json_response(401, {"error": "Invalid or expired guest key."})
            return False
        return True

    def do_OPTIONS(self):
        if self.headers.get("Origin") != ORIGIN or urlsplit(self.path).path not in ("/api/status", "/api/chat"):
            return self.json_response(403, {"error": "Invalid origin or route."})
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", ORIGIN)
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")
        self.send_header("Access-Control-Max-Age", "600")
        self.send_header("Vary", "Origin")
        self.end_headers()

    def do_GET(self):
        if not self.authorized():
            return
        if urlsplit(self.path).path == "/api/status":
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
        if not self.authorized():
            return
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
        conn = response = None
        started = False
        try:
            payload = json.dumps({"messages": clean, "stream": True, "max_tokens": MAX_TOKENS, "temperature": 0, "artifacts": False, "web_search": False})
            conn, response = self.upstream("POST", "/v1/chat/completions", payload, timeout=MODEL_IDLE_SECONDS)
            if response.status != 200:
                return self.json_response(503, {"error": "The model is not available or the network has incomplete layer coverage."})
            if not response.getheader("Content-Type", "").lower().startswith("text/event-stream"):
                return self.json_response(502, {"error": "Unexpected model response."})
            self.headers_for(200, "text/event-stream")
            started = True
            self.relay_stream(response)
        except (OSError, http.client.HTTPException, ValueError) as error:
            if not started:
                try: self.json_response(503, {"error": "Cannot reach the Common-dev model. Try again later."})
                except OSError: pass
            else:
                try:
                    detail = ("The model stopped sending data for 3 minutes. Check peer connectivity and retry."
                              if isinstance(error, TimeoutError) else
                              "The model stream was interrupted. Please retry.")
                    self.wfile.write(("data: " + json.dumps({"error": {"message": detail}}) + "\n\n").encode())
                    self.wfile.flush()
                except OSError: pass
        finally:
            if conn:
                sock = getattr(conn, "guest_socket", None)
                if sock is not None:
                    try:
                        sock.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
                conn.close()
            if response is not None and not started:
                response.close()
            self.server.slots.release()

    def relay_stream(self, response):
        """Forward complete SSE events, never insert a heartbeat inside an event."""
        events = queue.Queue()
        def read_model_stream():
            try:
                event = bytearray()
                while True:
                    line = response.readline(MAX_EVENT_BYTES)
                    if not line:
                        break
                    if len(event) + len(line) >= MAX_EVENT_BYTES:
                        raise ValueError("model stream event exceeded the size limit")
                    event.extend(line)
                    if line in (b"\n", b"\r\n"):
                        frame = bytes(event)
                        events.put(frame)
                        event.clear()
                        if any(l.strip() == b"data: [DONE]" for l in frame.splitlines()):
                            return
                if event:
                    raise ValueError("incomplete SSE event")
            except Exception as error:
                events.put(error)
            finally:
                try:
                    response.close()
                finally:
                    events.put(None)
        threading.Thread(target=read_model_stream, daemon=True).start()
        deadline = time.monotonic() + MODEL_TOTAL_SECONDS
        last_data = time.monotonic()
        while True:
            now = time.monotonic()
            if now >= deadline:
                raise ValueError("guest response exceeded total limit")
            if now - last_data >= MODEL_IDLE_SECONDS:
                raise TimeoutError("model stream made no progress")
            try:
                event = events.get(timeout=min(HEARTBEAT_SECONDS, deadline - now,
                                               MODEL_IDLE_SECONDS - (now - last_data)))
            except queue.Empty:
                self.wfile.write(b": keep-alive\n\n")
                self.wfile.flush()
                continue
            if event is None:
                raise ValueError("model stream ended without [DONE]")
            if isinstance(event, Exception):
                raise event
            if any(l.startswith(b"data:") for l in event.splitlines()):
                last_data = time.monotonic()
            self.wfile.write(event)
            self.wfile.flush()
            if any(l.strip() == b"data: [DONE]" for l in event.splitlines()):
                return


def serve_guest(api_port, stop, directory, log, opener, *, on_link=None):
    """Opt-in separate restricted ingress. Never expose the raw local chat API."""
    path = Path(directory) / "guest-link.txt"
    server = None
    thread = None
    proc = None
    published = False
    try:
        path.unlink(missing_ok=True)
        server = Gateway(("127.0.0.1", 0), api_port)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        proc, public = opener(f"http://127.0.0.1:{port}", port)
        if stop.is_set():
            return
        u = urllib.parse.urlsplit(public)
        if u.scheme != "https" or not (re.fullmatch(r"[a-z0-9-]+\.trycloudflare\.com", u.netloc) or re.fullmatch(r"[a-z0-9-]+(?:\.[a-z0-9-]+)*\.ts\.net", u.netloc)) or u.path not in ("", "/") or u.query or u.fragment:
            raise ValueError("unexpected guest tunnel address")
        link = ORIGIN + "/#host=" + u.hostname + "&key=" + server.token
        # Keep the bearer key out of ordinary join logs and status JSON.
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(link + "\n")
        published = True
        log(f"Guest access link saved to {path}")
        if on_link is not None:
            on_link(link, public, server.token, stop, proc)
        while not stop.wait(1):
            if proc.poll() is not None:
                log("Warning: guest tunnel closed; restart with --guest to create a new link.")
                break
    except (Exception, SystemExit) as e:
        log(f"Warning: guest access could not start ({type(e).__name__}); normal node operation continues.")
        log(f"Guest tunnel detail: {e}")
        return False
    finally:
        if published:
            path.unlink(missing_ok=True)
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except Exception:
                proc.kill()
        if server is not None:
            if thread is not None:
                server.shutdown()
            server.server_close()
    return published

class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def check_ready(port):
    """Only permit sharing the actual healthy model on loopback."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    with opener.open(f"http://127.0.0.1:{port}/health", timeout=5) as response:
        data = json.load(response)
    stages = data.get("stages") or []
    if data.get("ready") is not True or not stages or any(s.get("peers", 0) < 1 for s in stages):
        raise RuntimeError("Model is not ready or has incomplete layer coverage.")
    return data


def _tailscale_cli():
    candidates = []
    found = shutil.which("tailscale")
    if found:
        candidates.append(Path(found))
    if sys.platform == "darwin":
        candidates.append(Path("/Applications/Tailscale.app/Contents/MacOS/Tailscale"))
    elif sys.platform == "win32":
        candidates.extend([
            Path(os.environ.get("ProgramFiles", "C:\\Program Files")) / "Tailscale" / "tailscale.exe",
            Path(os.environ.get("ProgramFiles(x86)", "C:\\Program Files (x86)")) / "Tailscale" / "tailscale.exe",
        ])
    else:
        candidates.extend([Path("/usr/bin/tailscale"), Path("/usr/local/bin/tailscale")])
    return next((str(path) for path in candidates if path.is_file()), None)


def open_guest_tunnel(local_url, port, stop):
    """Public Tailscale Funnel for the restricted guest proxy, never the raw chat API."""
    cli = _tailscale_cli()
    if not cli:
        raise RuntimeError("Tailscale CLI not found. Install Tailscale to open a public guest link.")
    try:
        proc = subprocess.Popen([cli, "funnel", "--https=443", local_url],
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, bufsize=1)
    except OSError as exc:
        raise RuntimeError(f"Could not start Tailscale Funnel: {exc}") from None
    found = []
    output = deque(maxlen=20)

    def read():
        for line in proc.stdout:
            output.append(line.rstrip())
            match = re.search(r"https://[a-z0-9-]+(?:\.[a-z0-9-]+)*\.ts\.net", line.lower())
            if match and not found:
                found.append(match.group(0))

    threading.Thread(target=read, daemon=True).start()
    deadline = time.monotonic() + 120
    try:
        while not stop.is_set() and time.monotonic() < deadline:
            if found:
                return proc, found[0]
            if proc.poll() is not None:
                break
            stop.wait(0.2)
        detail = "\n".join(output).strip()
        reason = "Tailscale Funnel did not start."
        if detail:
            reason += "\n" + detail
        raise RuntimeError(reason)
    except BaseException:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
        raise

def display_verified_link(link, public, token, stop, proc):
    """Probe the real public endpoint with the browser's origin and key."""
    opener = urllib.request.build_opener(NoRedirect())
    request = urllib.request.Request(public.rstrip("/") + "/api/status",
        headers={"Origin": ORIGIN, "Authorization": "Bearer " + token})
    preflight = urllib.request.Request(public.rstrip("/") + "/api/chat", method="OPTIONS",
        headers={"Origin": ORIGIN, "Access-Control-Request-Method": "POST",
                 "Access-Control-Request-Headers": "authorization,content-type"})
    deadline = time.monotonic() + 60
    while not stop.is_set() and time.monotonic() < deadline and proc.poll() is None:
        try:
            with opener.open(request, timeout=5) as response:
                status = json.load(response)
                if status.get("available") is True and response.headers.get("Access-Control-Allow-Origin") == ORIGIN:
                    with opener.open(preflight, timeout=5) as cors:
                        allowed = cors.headers.get("Access-Control-Allow-Headers", "").lower()
                        if cors.headers.get("Access-Control-Allow-Origin") != ORIGIN or "authorization" not in allowed or "content-type" not in allowed:
                            raise ValueError("Guest browser preflight failed")
                    print("\nGuest chat ready. Share this entire link:\n" + link +
                          "\n\nKeep this terminal open. Ctrl+C revokes guest access.", flush=True)
                    return
        except (OSError, ValueError):
            pass
        stop.wait(2)
    raise RuntimeError("Guest tunnel could not be verified; check the model and internet connection.")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Share a healthy Common-dev node with guests.")
    parser.add_argument("--api-port", type=int, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    if not 1 <= args.api_port <= 65535:
        parser.error("invalid API port")
    try:
        data = check_ready(args.api_port)
    except (OSError, ValueError, RuntimeError) as e:
        print(f"Guest chat not ready: {e}", file=sys.stderr)
        print("Check common-dev status and ensure all model layers are online.", file=sys.stderr)
        return 1
    print(f"Model ready: {data.get('model') or 'Common'} ({data.get('peers', '?')} peers).", flush=True)
    if args.check:
        return 0
    stop = threading.Event()
    def shutdown(*_):
        stop.set()
    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)
    print("Opening authenticated guest tunnel...", flush=True)
    with tempfile.TemporaryDirectory(prefix="common-guest-") as directory:
        return 0 if serve_guest(args.api_port, stop, directory, print,
            lambda local, port: open_guest_tunnel(local, port, stop),
            on_link=display_verified_link) else 1


if __name__ == "__main__":
    sys.exit(main())

