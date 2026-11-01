"""Pipelined speculation: the local front drafts, a learned gate rates each draft, and the network verifies blocks in
order in the background while the front drafts the next block. Drafts are shown at once; a block the network disagrees
with is retracted from the first wrong token (see optimistic.py). The network sees token ids, so the prompt is embedded
by the first peer and nothing here needs the client's own weights beyond the front and the head.
"""
from __future__ import annotations

import uuid

from commonnet import speculative as spec
from commonnet.optimistic import Gate, OptimisticSpeculator


class NetworkVerifier:
    """verify(context, drafts): the greedy tokens after `context` and after each draft, from the network (len(drafts)+1).

    The network session is kept in step with `context`: anything it holds beyond the common prefix is cut back first, so
    a block verified after a retraction starts from the right text."""

    def __init__(self, client, endpoints):
        if not client._use_ids(list(endpoints)):
            raise ValueError("this route cannot verify token ids (its first peer embeds and its last peer returns ids)")
        self.client, self.endpoints = client, list(endpoints)
        self.session = uuid.uuid4().hex
        self.held: list = []

    def __call__(self, context, drafts) -> list:
        context = list(context)
        common = 0
        for a, b in zip(self.held, context):
            if a != b:
                break
            common += 1
        common = min(common, len(context) - 1)      # always feed at least the last context token
        if common < len(self.held):
            spec._truncate_all(self.client, self.endpoints, self.session, common)
            del self.held[common:]
        feed = context[common:] + list(drafts)
        greedy = self.client._step_ids(self.endpoints, self.session, feed, common, "all")
        self.held = context + list(drafts)
        return list(greedy[len(context) - common - 1:])


def pipelined_generate(client, endpoints, front, prompt, max_new: int, *, k: int = 4, depth: int = 2,
                       tau: float = 0.0, gate: Gate | None = None):
    """Generate `max_new` tokens. Returns (tokens, events, stats, gate). `front` is a speculative.FrontDrafter whose
    cache is its own; `events` are ("emit", token) and ("retract", count, tokens) for the caller to show."""
    verifier = NetworkVerifier(client, endpoints)
    gate = gate or Gate(2)
    run = OptimisticSpeculator(front.step, verifier, gate, k=k, depth=depth, tau=tau, workers=1)
    try:
        tokens = run.run(list(prompt), max_new)
    finally:
        run.close()
    return tokens, run.events, run.stats, gate
