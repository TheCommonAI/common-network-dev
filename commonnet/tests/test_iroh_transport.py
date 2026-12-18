"""Offline tests for Common's Iroh adapter, plus opt-in live smoke test."""
import os
import subprocess
import sys
import unittest
from unittest.mock import patch

from commonnet.net import iroh_transport as iroh
from commonnet.net.client import BlockClient, RemoteError, Unreachable
from commonnet.net.server import BlockServer, StubBlock
from commonnet.net.protocol import Tensor
from commonnet.mesh import gossip, records
from commonnet.net.chain import check_hop, request_key
from commonnet.net.activation_codec import encode_activation, decode_activation

URL = "iroh://" + "a" * 64
TOKEN = "test-token-long-enough"
original_runtime = iroh.runtime


class LocalRuntime:
    def __init__(self, server):
        self.server = server
    def request(self, url, method, path, body, token, timeout):
        assert url == URL
        return iroh.dispatch(self.server, dict(method=method, path=path, body=body, token=token))

    def request_binary(self, url, frame, timeout):
        assert url == URL
        result = iroh.dispatch(self.server, iroh.decode_binary(frame), binary_size=len(frame))
        raw = iroh.encode_binary(result)
        return iroh.decode_binary(raw), len(raw)


class IrohAdapterTests(unittest.TestCase):
    def setUp(self):
        # The sandbox disallows even loopback socket binds; test the real
        # dispatcher without constructing its unused HTTP listening socket.
        with patch("commonnet.net.server._Httpd"):
            self.server = BlockServer(StubBlock(0, 4), token=TOKEN,
                                      extra_handlers={("GET", "/peers"): lambda _: (200, {"records": []})})
        self.mock = patch.object(iroh, "runtime", return_value=LocalRuntime(self.server))
        self.mock.start()
        self.addCleanup(self.mock.stop)
        self.addCleanup(self.server.stop)

    def test_block_roundtrip_and_retry(self):
        client = BlockClient(token=TOKEN, retries=0)
        self.assertEqual(client.health(URL)[0], (0, 4))
        client.open(URL, "session")
        hidden = Tensor((1, 1, 2), "float32", bytes(8))
        self.assertEqual(client.forward(URL, "session", hidden, 0), hidden)
        self.assertEqual(client.forward(URL, "session", hidden, 0), hidden)
        self.assertEqual(client.timings[-1]["wire_format"], "binary")
        client.truncate(URL, "session", 1)
        client.close(URL, "session")
        self.assertEqual(client.timings[-1]["transport"], "iroh")

    def test_legacy_peer_keeps_json(self):
        client = BlockClient(token=TOKEN, retries=0)
        client._iroh_binary[URL] = False
        client.open(URL, "legacy")
        hidden = Tensor((1, 1, 2), "float32", bytes(8))
        self.assertEqual(client.forward(URL, "legacy", hidden, 0), hidden)
        self.assertNotIn("wire_format", client.timings[-1])

    def test_truncated_binary_frame(self):
        frame = iroh.encode_binary({"body": {"hidden": {"data": b"data", "scales": b"scales"}}})
        self.assertEqual(iroh.decode_binary(frame)["body"]["hidden"]["data"], b"data")
        with self.assertRaises(ValueError):
            iroh.decode_binary(frame[:-1])

    def test_binary_chain_preserves_compressed_activation(self):
        hidden = Tensor((1, 1, 4), "float32", bytes(16))
        for codec in ("float", "int8_group_v1", "int4_group_v1"):
            with self.subTest(codec=codec):
                body = {"hidden": encode_activation(codec, hidden, binary=True)}
                encoded = iroh.encode_binary({"body": body})
                decoded = iroh.decode_binary(encoded)["body"]
                self.assertEqual(request_key(decoded), request_key(body))
                self.assertEqual(decode_activation(codec, decoded["hidden"]), hidden)

    def test_loopback_mapping_only_accepts_ports(self):
        with patch.dict(os.environ, {"COMMONNET_LOCAL_IROH_PEERS": '{"' + URL + '":18482}'}):
            self.assertEqual(iroh.local_endpoints(), {URL: "http://127.0.0.1:18482"})
        with patch.dict(os.environ, {"COMMONNET_LOCAL_IROH_PEERS": '{"' + URL + '":"http://elsewhere"}'}):
            with self.assertRaises(ValueError):
                iroh.local_endpoints()

    def test_auth_and_public_gossip(self):
        with self.assertRaises(RemoteError) as exc:
            BlockClient(token=None, retries=0).health(URL)
        self.assertEqual(exc.exception.status, 401)
        self.assertEqual(gossip._request("GET", URL, "/peers", None, 1), {"records": []})

    def test_signed_record_and_route(self):
        identity = records.Identity.generate()
        record = identity.sign_record(dict(network="test", url=URL, token=TOKEN,
                                           window=[0, 4], backend="stub", gib=2))
        self.assertTrue(records.verify_record(record))
        self.assertEqual(records.route_kind(URL), "iroh")
        self.assertEqual(check_hop({"url": URL, "layers": [0, 4], "token": TOKEN})["url"], URL)
        for bad in ("iroh://localhost", URL + "/private", URL + "@evil", URL + ":443"):
            self.assertFalse(iroh.is_url(bad))
            with self.assertRaises(ValueError):
                check_hop({"url": bad, "layers": [0, 4]}, allow_private=True)

    @unittest.skipUnless(os.getenv("COMMON_TEST_IROH_LIVE") == "1", "requires Iroh and internet")
    def test_native_two_process_rpc(self):
        child_code = """
import sys
from commonnet.net.iroh_transport import runtime
from commonnet.net.server import BlockServer, StubBlock
ep = runtime()
ep.server = BlockServer(StubBlock(0, 4), token='test-token-long-enough').start()
print(ep.url, flush=True)
sys.stdin.readline()
ep.server.stop()
"""
        child = subprocess.Popen([sys.executable, "-c", child_code], text=True,
                                 stdout=subprocess.PIPE, stdin=subprocess.PIPE)
        try:
            # Parent opens a different real QUIC endpoint.
            url = child.stdout.readline().strip()
            self.assertTrue(iroh.is_url(url))
            with patch.object(iroh, "runtime", wraps=original_runtime):
                client = BlockClient(token=TOKEN, retries=0)
                self.assertEqual(client.health(url, timeout=30)[0], (0, 4))
                client.open(url, "native-smoke")
                hidden = Tensor((1, 1, 4096), "float32", bytes(16384))
                self.assertEqual(client.forward(url, "native-smoke", hidden, 0), hidden)
                self.assertEqual(client.timings[-1]["wire_format"], "binary")
                client.close(url, "native-smoke")
        finally:
            child.communicate("\n", timeout=10)
            iroh.shutdown()


if __name__ == "__main__":
    unittest.main()
