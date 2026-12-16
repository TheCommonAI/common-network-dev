import io
import json
import threading
import time
import unittest
from contextlib import redirect_stdout
from unittest.mock import Mock, patch
from commonnet import guest

class Response(io.BytesIO):
    def __init__(self, data, headers=None):
        super().__init__(json.dumps(data).encode())
        self.headers = headers or {}

class GuestLaunchTests(unittest.TestCase):
    def test_requires_all_stages_and_ready(self):
        for ready, peers in [(False, 1), (True, 0), (True, 1)]:
            data = {"ready": ready, "stages":[{"peers":peers}]}
            opener = Mock()
            opener.open.return_value = Response(data)
            with patch.object(guest.urllib.request,"build_opener",return_value=opener):
                if ready and peers:
                    self.assertEqual(guest.check_ready(11442), data)
                else:
                    with self.assertRaises(RuntimeError):
                        guest.check_ready(11442)

    def test_verified_link_checks_status_and_cors(self):
        opener = Mock()
        opener.open.side_effect = [Response({"available":True},{"Access-Control-Allow-Origin":guest.ORIGIN}),
            Response({},{"Access-Control-Allow-Origin":guest.ORIGIN,"Access-Control-Allow-Headers":"Authorization, Content-Type"})]
        proc=Mock();proc.poll.return_value=None
        out=io.StringIO()
        with patch.object(guest.urllib.request,"build_opener",return_value=opener), redirect_stdout(out):
            guest.display_verified_link("sample-link","https://example.trycloudflare.com","test-key",threading.Event(),proc)
        self.assertIn("Guest chat ready",out.getvalue())
        status, preflight = [c.args[0] for c in opener.open.call_args_list]
        self.assertEqual(status.get_header("Authorization"),"Bearer test-key")
        self.assertEqual(preflight.get_method(),"OPTIONS")
        self.assertIsNone(preflight.get_header("Authorization"))

    def test_bad_key_does_not_reach_chat_api(self):
        handler=object.__new__(guest.Handler)
        handler.server=Mock(token="valid");handler.headers={"Origin":guest.ORIGIN,"Authorization":"Bearer wrong"}
        handler.path="/api/chat";handler.json_response=Mock();handler.upstream=Mock()
        handler.do_POST()
        handler.upstream.assert_not_called()
        self.assertEqual(handler.json_response.call_args.args[0],401)


class GuestStreamTests(unittest.TestCase):
    def handler(self):
        handler = object.__new__(guest.Handler)
        handler.wfile = io.BytesIO()
        return handler

    def test_complete_stream_and_heartbeat_between_frames(self):
        class DelayedResponse(io.BytesIO):
            def readline(self, n):
                line = super().readline(n)
                if line == b"\n":
                    time.sleep(0.04)
                return line
        data = b'data: {"choices":[{"delta":{"content":"One of"}}]}\n\ndata: [DONE]\n\n'
        handler = self.handler()
        with patch.object(guest, "HEARTBEAT_SECONDS", 0.01):
            handler.relay_stream(DelayedResponse(data))
        actual = handler.wfile.getvalue()
        self.assertIn(b": keep-alive\n\n", actual)
        self.assertEqual(actual.replace(b": keep-alive\n\n", b""), data)

    def test_early_eof_is_not_success(self):
        handler = self.handler()
        with self.assertRaisesRegex(ValueError, "without"):
            handler.relay_stream(io.BytesIO(b'data: {"choices":[]}\n\n'))

    def test_partial_event_not_forwarded(self):
        handler = self.handler()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            handler.relay_stream(io.BytesIO(b'data: {"choices":[]}\n'))
        self.assertEqual(handler.wfile.getvalue(), b"")

    def test_heartbeats_do_not_mask_idle_model(self):
        class StalledResponse(io.BytesIO):
            def readline(self, n):
                line = super().readline(n)
                if not line:
                    time.sleep(0.1)
                return line
        handler = self.handler()
        with patch.object(guest, "MODEL_IDLE_SECONDS", 0.03), patch.object(guest, "HEARTBEAT_SECONDS", 0.01):
            with self.assertRaises(TimeoutError):
                handler.relay_stream(StalledResponse(b'data: {"choices":[]}\n\n'))
        self.assertIn(b": keep-alive", handler.wfile.getvalue())
