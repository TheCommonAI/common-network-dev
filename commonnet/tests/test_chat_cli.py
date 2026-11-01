"""commonnet.chat_cli: reads the streamed chunks of /v1/chat/completions and writes the pieces as they arrive."""
import io
import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from commonnet import chat_cli


class FakeChat(BaseHTTPRequestHandler):
    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for piece in ["Hello", ", ", "world"]:
            chunk = {"object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"content": piece}}]}
            self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
        self.wfile.write(b"data: [DONE]\n\n")

    def log_message(self, *args):
        pass


class ChatCliTests(unittest.TestCase):
    def setUp(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), FakeChat)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()

    def test_the_reply_is_written_as_it_arrives_and_returned_whole(self):
        out = io.StringIO()
        reply = chat_cli.stream_reply(self.url, [{"role": "user", "content": "hi"}], 16, 0.0, out=out)
        self.assertEqual(reply, "Hello, world")
        self.assertEqual(out.getvalue(), "Hello, world\n")

    def test_a_server_that_is_not_running_raises_a_clear_error(self):
        dead = "http://127.0.0.1:1"
        with self.assertRaises(OSError):
            chat_cli.stream_reply(dead, [{"role": "user", "content": "hi"}], 16, 0.0, out=io.StringIO())


if __name__ == "__main__":
    unittest.main()
