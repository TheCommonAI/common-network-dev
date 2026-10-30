"""Local-front self-speculation: FrontDrafter drafts from this machine's own first layers and the network verifies.
The drafts only change speed, never the output: the speculative output must equal plain greedy decoding through the front."""
import unittest
from unittest import mock

import torch

from commonnet import speculative as spec
from commonnet.bench.synth import OracleDrafter, SynthClient
from commonnet.client import BlockEndpoint
from commonnet.net.transport import HttpTransport
from commonnet.tests.test_local_front import HIDDEN, LAYERS, N, PROMPT, Rig, VOCAB


class FakeFront:
    """Stands in for LocalFront. A token's hidden state is a one-hot over the vocab, and the head rolls it by one, so
    the greedy draft after token t is t + 1: the drafts are exact and easy to check."""
    end = 2

    def __init__(self, vocab=16):
        self.vocab = vocab
        self.calls = []

    def forward(self, session, ids, start_pos):
        self.calls.append((session, list(ids), start_pos))
        hidden = torch.zeros(1, len(ids), self.vocab)
        for i, t in enumerate(ids):
            hidden[0, i, t] = 1.0
        return hidden

    def truncate(self, session, length):
        self.calls.append(("truncate", session, length))

    def close(self, session):
        self.calls.append(("close", session))


def roll_head(hidden):
    return torch.roll(hidden, shifts=1, dims=-1)


class FrontDrafterTests(unittest.TestCase):
    def test_drafts_come_from_the_front_and_reuse_the_accepted_prefix(self):
        front = FakeFront()
        drafter = spec.FrontDrafter(front, roll_head)
        self.assertEqual(drafter.propose([5], 3), [6, 7, 8])
        self.assertEqual(front.calls[-1], (drafter.session, [7], 2))
        front.calls.clear()
        # the context kept 6 and rejected the drafts after it: the cache rolls back to 5, then only 6 is fed
        self.assertEqual(drafter.propose([5, 6], 1), [7])
        self.assertIn(("truncate", drafter.session, 1), front.calls)
        self.assertEqual(front.calls[-1], (drafter.session, [6], 1))

    def test_reset_starts_a_new_session(self):
        front = FakeFront()
        drafter = spec.FrontDrafter(front, roll_head)
        drafter.propose([1, 2], 2)
        first = drafter.session
        drafter.reset()
        self.assertNotEqual(first, drafter.session)
        self.assertIn(("close", first), front.calls)
        self.assertEqual(drafter.propose([1, 2], 1), [3])

    def test_check_takes_the_fronts_token_at_the_first_disagreement_and_drops_the_rest(self):
        front = FakeFront()
        drafter = spec.FrontDrafter(front, roll_head)
        # after 5 the front says 6 (agrees); after 5, 6 it says 7, not 9: keep 6, replace 9 with 7, drop 8
        self.assertEqual(drafter.check([5], [6, 9, 8]), [6, 7])
        # the cache now holds the context and the accepted draft only, so the next proposal feeds just 6 onwards
        front.calls.clear()
        self.assertEqual(drafter.propose([5, 6], 1), [7])
        self.assertEqual(front.calls[-1], (drafter.session, [6], 1))

    def test_check_keeps_every_draft_the_front_agrees_with(self):
        front = FakeFront()
        drafter = spec.FrontDrafter(front, roll_head)
        self.assertEqual(drafter.check([5], [6, 7, 8]), [6, 7, 8])
        self.assertEqual(drafter.propose([5, 6, 7, 8], 1), [9])


class StubFlash:
    """A proposer with fixed drafts, standing in for Common Flash."""

    def __init__(self, drafts):
        self.drafts = drafts

    def reset(self) -> None:
        pass

    def propose(self, context, k):
        return list(self.drafts[:k])


class CombinedDrafterTests(unittest.TestCase):
    def test_flash_drafts_are_checked_by_the_front(self):
        combined = spec.CombinedDrafter(StubFlash([6, 9, 8]), spec.FrontDrafter(FakeFront(), roll_head))
        self.assertEqual(combined.propose([5], 3), [6, 7])


class FrontSpeculationTests(unittest.TestCase):
    def setUp(self):
        self.rig = Rig()

    def tearDown(self):
        self.rig.stop()

    def test_combined_output_matches_plain_greedy_and_the_front_checks_the_drafts(self):
        plain, _ = self.rig.run(front=True)
        eps = [self.rig.front.endpoint(), BlockEndpoint("hop1", 2, 4), BlockEndpoint("hop2", 4, 6)]
        tr = HttpTransport({"hop1": self.rig.a.url, "hop2": self.rig.b.url}, activation_codec="int8_group",
                           retries=0, sleep=lambda _: None)
        tr.local_front = self.rig.front
        client = SynthClient(tr, layers=LAYERS, hidden=HIDDEN, vocab=VOCAB, dtype=torch.float32)
        flash = OracleDrafter(len(PROMPT), plain, accept=0.7, vocab=VOCAB)   # stands in for Common Flash
        drafter = spec.CombinedDrafter(flash, spec.FrontDrafter(self.rig.front, client._logits))
        stats = spec.SpecStats()
        with mock.patch.object(self.rig.front, "forward", wraps=self.rig.front.forward) as forward:
            out = list(spec.generate_stream(client, eps, PROMPT, N, drafter=drafter, k=4, adaptive=False, stats=stats))
        self.assertEqual(out, plain)
        self.assertGreater(stats.rounds, 0)
        self.assertTrue(any(c.args[0] == drafter.front.session for c in forward.call_args_list),
                        "the drafts were not checked by the local front")


if __name__ == "__main__":
    unittest.main()
