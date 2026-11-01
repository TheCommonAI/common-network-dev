"""A retraction from the pipeline reaches the reply as a corrected text, and the terminal client redraws it."""
import http.client
import io
import json
import threading
import unittest

from commonnet import chat_cli
from commonnet.serve import make_server
from commonnet.tests.test_serve import FakeBackend


class RetractBackend(FakeBackend):
    def stream(self, prompt_ids, max_tokens, temperature, top_p, seed):
        self.script = [1, 2, ("retract", 1, [3]), 4]
        return super().stream(prompt_ids, max_tokens, temperature, top_p, seed)


class RetractTests(unittest.TestCase):
    def setUp(self):
        self.backend = RetractBackend()
        self.server = make_server(self.backend, 0, max_context=100)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(lambda: (self.server.shutdown(), self.server.server_close()))

    def test_the_reply_carries_the_corrected_text_after_a_retraction(self):
        url = f"http://127.0.0.1:{self.port}"
        out = io.StringIO()
        reply = chat_cli.stream_reply(url, [{"role": "user", "content": "hi"}], 16, 0.0, out=out, prefix="network> ")
        self.assertEqual(reply, "acd")                     # b was retracted, c replaces it, then d
        self.assertIn("\r\x1b[2Knetwork> ac", out.getvalue())

    def test_the_raw_stream_has_a_replace_delta(self):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        conn.request("POST", "/v1/chat/completions", body=json.dumps({"messages": [{"role": "user", "content": "x"}],
                                                                       "max_tokens": 8, "stream": True}),
                     headers={"Content-Type": "application/json"})
        raw = conn.getresponse().read().decode()
        events = [json.loads(line[5:]) for line in raw.splitlines() if line.startswith("data:") and "[DONE]" not in line]
        deltas = [e["choices"][0]["delta"] for e in events]
        self.assertTrue(any(d.get("replace") == "ac" for d in deltas), deltas)


if __name__ == "__main__":
    unittest.main()
