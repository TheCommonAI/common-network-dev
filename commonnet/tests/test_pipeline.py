"""Pipelined speculation on a real HTTP route of synthetic blocks: the shown text must equal plain greedy decoding,
and the replayed events must agree with the output."""
import unittest

import torch

from commonnet import speculative as spec
from commonnet.bench.synth import SynthBlock, SynthClient
from commonnet.client import BlockEndpoint
from commonnet.localfront import LocalFront
from commonnet.net.server import BlockServer
from commonnet.net.transport import HttpTransport
from commonnet.pipeline import pipelined_generate

LAYERS, HIDDEN, VOCAB = 6, 64, 256
PROMPT = [3, 10, 17, 24, 31, 38, 45]


def synth(a, b):
    return SynthBlock(a, b, io_layers=LAYERS, hidden=HIDDEN, vocab=VOCAB, wire_dtype="float32")


def replay(events):
    out = []
    for ev in events:
        if ev[0] == "emit":
            out.append(ev[1])
        else:
            _, removed, added = ev
            del out[len(out) - removed:]
            out.extend(added)
    return out


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.servers = [BlockServer(synth(a, b), allow_chain_private=True).start()
                        for a, b in ((0, 2), (2, 4), (4, 6))]
        self.addCleanup(lambda: [s.stop() for s in self.servers])
        self.eps = [BlockEndpoint("hop0", 0, 2), BlockEndpoint("hop1", 2, 4), BlockEndpoint("hop2", 4, 6)]
        urls = {f"hop{i}": s.url for i, s in enumerate(self.servers)}
        self.transport = HttpTransport(urls, retries=0, sleep=lambda _: None, activation_codec="float")
        self.client = SynthClient(self.transport, layers=LAYERS, hidden=HIDDEN, vocab=VOCAB, dtype=torch.float32)
        self.front = spec.FrontDrafter(LocalFront(synth(0, 1), 1), self.client._logits)

    def test_pipelined_output_equals_plain_greedy_decoding(self):
        plain = list(self.client.generate_stream(self.eps, PROMPT, 40, temperature=0.0))
        tokens, events, stats, _ = pipelined_generate(self.client, self.eps, self.front, PROMPT, 40, k=4, depth=2)
        self.assertEqual(tokens, plain)
        self.assertEqual(replay(events)[:40], plain)
        self.assertGreater(stats["blocks"], 0)

    def test_depth_one_and_three_are_exact_too(self):
        plain = list(self.client.generate_stream(self.eps, PROMPT, 30, temperature=0.0))
        for depth in (1, 3):
            with self.subTest(depth=depth):
                self.front.reset()
                tokens, _, _, _ = pipelined_generate(self.client, self.eps, self.front, PROMPT, 30, k=3, depth=depth)
                self.assertEqual(tokens, plain)

    def test_the_backend_pipeline_path_matches_plain_greedy_decoding(self):
        from commonnet.optimistic import replay as replay_events
        from commonnet.serve import NetworkBackend
        backend = NetworkBackend.__new__(NetworkBackend)   # the serving path only needs these attributes
        from commonnet.optimistic import Gate
        backend.client, backend.draft_k, backend.stop_ids = self.client, 4, []
        backend._pipe, backend._pipe_gate = self.front, Gate(2)   # the front stands in for the Flash proposer
        plain = list(self.client.generate_stream(self.eps, PROMPT, 30, temperature=0.0))
        items = list(backend._pipelined(self.eps, PROMPT, 30))
        events = [("emit", x) if isinstance(x, int) else x for x in items]
        self.assertEqual(replay_events(events)[:30], plain)


if __name__ == "__main__":
    unittest.main()
