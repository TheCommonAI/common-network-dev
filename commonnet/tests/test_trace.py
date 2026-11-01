"""commonnet.trace: one request's hops, server time, network time and connection reuse, from fake route and timings."""
import json
import unittest
from types import SimpleNamespace
from unittest import mock

from commonnet import trace as trace_mod
from commonnet.bench import live


def fake_net():
    hops = [SimpleNamespace(window=(0, 4), primary={"peer": "aaaaaaaa", "url": "https://one.example", "backend": "mlx"},
                            alternates=[]),
            SimpleNamespace(window=(4, 8), primary={"peer": "bbbbbbbb", "url": "https://two.example", "backend": "cuda"},
                            alternates=[])]
    manifest = SimpleNamespace(id="net-1", model={"name": "Qwen3-8B"})
    transport = mock.Mock()
    net = SimpleNamespace(manifest=manifest, _hops=hops, plan=lambda: ([], transport))
    return net


def fake_step(kind, wall, hops):
    total = sum(h["total_ms"] for h in hops)
    server = sum(h["server_ms"] or 0.0 for h in hops)
    return {"kind": kind, "wall_ms": wall, "compute_ms": server, "network_ms": total - server,
            "client_ms": wall - total, "timing_mode": "per_stage", "missing_server_ms": 0, "hops": hops}


def call(hop, index, total, server, reused=False, path="/forward"):
    return {"path": path, "status": 200, "reused": reused, "total_ms": total, "server_ms": server,
            "hop": (hop, index)}


class TraceTests(unittest.TestCase):
    def setUp(self):
        self.generations = []
        steps = [fake_step("prefill", 300.0, [call(0, 0, 120.0, 40.0), call(1, 0, 150.0, 60.0, reused=True)]),
                 fake_step("decode", 130.0, [call(0, 0, 60.0, 20.0, reused=True), call(1, 0, 50.0, 25.0, reused=True)])]

        def generate(net, client, ids, new_tokens, **kw):
            self.generations.append(new_tokens)
            return {"tokens": [7] * new_tokens, "wall_s": 0.43, "mode": "plain", "steps": steps[:new_tokens]}

        self.make_client = lambda net: (object(), lambda n: list(range(n)), lambda fn: fn(), None, None)
        self.patches = [mock.patch.object(trace_mod.Network, "open", return_value=fake_net()),
                        mock.patch.object(live, "generate_once", side_effect=generate)]
        for p in self.patches:
            p.start()
            self.addCleanup(p.stop)

    def run_trace(self, **kw):
        return trace_mod.trace("https://seed.example", make_client=self.make_client, prompt_tokens=16,
                               tokens=2, **kw)

    def test_every_hop_of_every_step_is_listed_with_its_peer_and_path(self):
        result = self.run_trace()
        text = trace_mod.format_trace(result, result["route"], result["network"], result["model"])
        self.assertIn("hop 0 layers 0-4 aaaaaaaa https://one.example", text)
        self.assertIn("hop 1 layers 4-8 bbbbbbbb https://two.example", text)
        self.assertEqual(text.count("/forward"), 4)
        self.assertIn("step 1 (prefill)", text)
        self.assertIn("step 2 (decode)", text)

    def test_network_time_is_total_minus_server_time_for_each_call(self):
        result = self.run_trace()
        text = trace_mod.format_trace(result, result["route"], result["network"], result["model"])
        # call(0,0): total 120, server 40, so network 80; call(1,0) reused: total 150, server 60, network 90
        self.assertIn("total    120.0  server     40.0  network     80.0 ms", text)
        self.assertIn("reused", text)
        self.assertIn("new", text)

    def test_warm_sends_one_request_before_the_traced_one(self):
        self.run_trace(warm=True)
        self.assertEqual(self.generations, [1, 2])

    def test_cold_trace_sends_only_the_traced_request(self):
        self.run_trace()
        self.assertEqual(self.generations, [2])

    def test_json_output_round_trips(self):
        result = self.run_trace()
        decoded = json.loads(json.dumps(result, default=str))
        self.assertEqual(decoded["network"], "net-1")
        self.assertEqual(len(decoded["steps"]), 2)
        self.assertEqual(decoded["steps"][0]["hops"][0]["hop"], [0, 0])


if __name__ == "__main__":
    unittest.main()
