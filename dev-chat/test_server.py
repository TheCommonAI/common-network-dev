import http.client
import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from server import Gateway

class Model(BaseHTTPRequestHandler):
    def log_message(self, *_): pass
    def do_GET(self):
        data = json.dumps({"model":"Bonsai 27B","ready":True,"peers":2,"stages":[{"peers":1},{"peers":1}]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.last = body
        data = b'data: {"choices":[{"delta":{"content":"Common says hello"}}]}\n\ndata: [DONE]\n\n'
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

class TestGuestChat(unittest.TestCase):
    def setUp(self):
        try:
            self.model = ThreadingHTTPServer(("127.0.0.1",0), Model)
        except PermissionError:
            self.skipTest("loopback socket binding is not permitted")
        self.gateway = Gateway(("127.0.0.1",0), self.model.server_port)
        for server in (self.model,self.gateway):
            threading.Thread(target=server.serve_forever,daemon=True).start()
            self.addCleanup(server.server_close)
            self.addCleanup(server.shutdown)
    def call(self, method, path, body=None, **headers):
        client=http.client.HTTPConnection("127.0.0.1",self.gateway.server_port,timeout=5)
        try:
            if body is not None:
                headers["Content-Type"]="application/json"
                body=json.dumps(body)
            client.request(method,path,body,headers)
            res=client.getresponse()
            return res.status,res.read()
        finally: client.close()
    def test_page_and_health(self):
        self.assertIn(b"No installation",self.call("GET","/")[1])
        self.assertTrue(json.loads(self.call("GET","/api/status")[1])["available"])
    def test_stream_and_limits(self):
        status,data=self.call("POST","/api/chat",{"messages":[{"role":"user","content":"hello"}],"max_tokens":99999})
        self.assertEqual(status,200)
        self.assertIn(b"Common says hello",data)
        self.assertTrue(data.endswith(b"data: [DONE]\n\n"))
        self.assertEqual(self.model.last["max_tokens"],512)
        self.assertFalse(self.model.last["web_search"])
    def test_rejects_arbitrary_routes_and_roles(self):
        self.assertEqual(self.call("POST","/v1/chat/completions",{})[0],404)
        self.assertEqual(self.call("POST","/api/chat",{"messages":[{"role":"system","content":"bad"}]})[0],400)
        self.assertEqual(self.call("POST","/api/chat",{"messages":[{"role":"user","content":"hello"}]},Origin="https://other.test")[0],403)
    def test_busy(self):
        self.gateway.slots.acquire()
        try:
            self.assertEqual(self.call("POST","/api/chat",{"messages":[{"role":"user","content":"hello"}]})[0],429)
        finally: self.gateway.slots.release()

if __name__=="__main__": unittest.main()
