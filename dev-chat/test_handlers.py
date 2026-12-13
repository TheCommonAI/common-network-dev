"""Socket-free gateway tests, also runnable in restricted environments."""
import io
import json
import threading
import unittest
from collections import OrderedDict
from types import SimpleNamespace
from unittest.mock import Mock
from server import Gateway, Handler

class Response:
    status = 200
    def __init__(self, body): self.body = io.BytesIO(body)
    def read(self, n): return self.body.read(n)
    def readline(self, n): return self.body.readline(n)
    def getheader(self, name, default): return "text/event-stream"

class TestHandlers(unittest.TestCase):
    def handler(self, method, path, body=None, headers=None):
        h = Handler.__new__(Handler)
        h.path = path
        h.headers = headers or {}
        payload = json.dumps(body).encode() if body is not None else b""
        h.headers.update({"Content-Type":"application/json","Content-Length":str(len(payload))})
        h.rfile = io.BytesIO(payload)
        h.wfile = io.BytesIO()
        h.client_address = ("127.0.0.1",0)
        h.server = SimpleNamespace(admitted=lambda _: True,slots=threading.BoundedSemaphore(1))
        h.headers_for = Mock()
        h.upstream = Mock()
        return h
    def test_status(self):
        h = self.handler("GET","/api/status")
        h.upstream.return_value = (Mock(),Response(b'{"model":"Bonsai 27B","ready":true,"peers":2,"stages":[{"peers":1},{"peers":1}]}'))
        h.do_GET()
        self.assertTrue(json.loads(h.wfile.getvalue())["available"])
    def test_stream(self):
        h = self.handler("POST","/api/chat",{"messages":[{"role":"user","content":"hello"}],"max_tokens":999999})
        h.upstream.return_value = (Mock(),Response(b'data: {"choices":[{"delta":{"content":"hello"}}]}\n\ndata: [DONE]\n\n'))
        h.do_POST()
        self.assertTrue(h.wfile.getvalue().endswith(b"data: [DONE]\n\n"))
        self.assertEqual(json.loads(h.upstream.call_args.args[2])["max_tokens"],512)
        self.assertFalse(json.loads(h.upstream.call_args.args[2])["web_search"])
        self.assertTrue(h.server.slots.acquire(blocking=False))
    def test_invalid_role(self):
        h = self.handler("POST","/api/chat",{"messages":[{"role":"system","content":"bad"}]})
        h.do_POST()
        self.assertEqual(h.headers_for.call_args.args[0],400)
        h.upstream.assert_not_called()
    def test_busy(self):
        h = self.handler("POST","/api/chat",{"messages":[{"role":"user","content":"hello"}]})
        h.server.slots.acquire()
        h.do_POST()
        self.assertEqual(h.headers_for.call_args.args[0],429)
        h.upstream.assert_not_called()
    def test_rate(self):
        server = SimpleNamespace(lock=threading.Lock(),rates=OrderedDict())
        self.assertEqual([Gateway.admitted(server,"demo") for _ in range(7)],[True]*6+[False])
    def test_page(self):
        h = self.handler("GET","/")
        h.do_GET()
        self.assertIn(b"No installation",h.wfile.getvalue())
    def test_cross_origin(self):
        h = self.handler("POST","/api/chat",{"messages":[{"role":"user","content":"hello"}]}, {"Origin":"https://elsewhere.test","Host":"chat.example"})
        h.do_POST()
        self.assertEqual(h.headers_for.call_args.args[0],403)

if __name__ == "__main__": unittest.main()
