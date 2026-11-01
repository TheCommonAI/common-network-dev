"""Optimistic speculation: the shown text always ends up equal to plain greedy decoding, retractions fix wrong drafts,
and the gate learns which drafts to trust."""
import unittest

from commonnet.optimistic import Gate, OptimisticSpeculator

VOCAB = 50


def truth(ctx):
    return (ctx[-1] * 7 + len(ctx) * 3 + 11) % VOCAB


def frac(n):
    return ((n * 2654435761) % 2**32) / 2**32


def make_front(noise_seed=0):
    """The front's guess is right with a chance pmax that depends on the context, and pmax is what it reports."""
    def front(ctx):
        h = sum(ctx) * 1000 + len(ctx) + noise_seed
        pmax = 0.3 + 0.7 * frac(h * 31 + 7)
        correct = frac(h * 17 + 3) < pmax
        guess = truth(ctx) if correct else (truth(ctx) + 1) % VOCAB
        return guess, [pmax, 1.0]
    return front


def verify(ctx, drafts):
    return [truth(list(ctx) + drafts[:i]) if i else truth(list(ctx)) for i in range(len(drafts) + 1)]


def greedy(prompt, n):
    out, ctx = [], list(prompt)
    for _ in range(n):
        t = truth(ctx)
        out.append(t)
        ctx.append(t)
    return out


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


class OptimisticTests(unittest.TestCase):
    PROMPT = [3, 9, 27]

    def run_spec(self, n, **kw):
        spec = OptimisticSpeculator(make_front(), verify, Gate(2), **kw)
        try:
            out = spec.run(self.PROMPT, n)
        finally:
            spec.close()
        return spec, out

    def test_shown_text_equals_plain_greedy_decoding(self):
        for depth in (1, 2, 3):
            for tau in (0.0, 0.5):
                with self.subTest(depth=depth, tau=tau):
                    spec, out = self.run_spec(80, depth=depth, tau=tau)
                    self.assertEqual(out, greedy(self.PROMPT, 80))
                    self.assertEqual(replay(spec.events)[:80], out)

    def test_wrong_drafts_are_retracted(self):
        spec, _ = self.run_spec(80, depth=2, tau=0.0)
        self.assertGreater(spec.stats["retractions"], 0)
        self.assertTrue(any(ev[0] == "retract" for ev in spec.events))

    def test_the_gate_learns_to_tell_good_drafts_from_bad(self):
        gate = Gate(2)
        spec = OptimisticSpeculator(make_front(), verify, gate, depth=2, tau=0.0)
        try:
            spec.run(self.PROMPT, 400)
        finally:
            spec.close()
        high = gate.p([0.95, 1.0])
        low = gate.p([0.35, 1.0])
        self.assertGreater(high, low)

    def test_a_high_tau_drafts_less_and_stays_exact(self):
        loose, out_loose = self.run_spec(80, depth=2, tau=0.0)
        strict, out_strict = self.run_spec(80, depth=2, tau=0.9)
        self.assertEqual(out_strict, out_loose)
        self.assertLessEqual(strict.stats["drafted"], loose.stats["drafted"] + 1)


if __name__ == "__main__":
    unittest.main()
