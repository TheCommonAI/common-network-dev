"""Optimistic speculation, standalone (not yet wired into the network or the chat API).

The front drafts a block of tokens and a learned gate rates each draft. Drafts are shown at once. The verifier checks
each block in the background, and a block the verifier disagrees with is retracted: the shown text is cut back to the
first wrong token and the verifier's token is shown in its place. Every verification also trains the gate.

verify(context, drafts) must return the greedy tokens after `context` and after each draft: len(drafts) + 1 values.
The network would provide that; the tests use a stand-in.
"""
from __future__ import annotations

import math
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass


def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    z = math.exp(x)
    return z / (1.0 + z)


class Gate:
    """Logistic regression: the chance a draft is accepted, from the features the front reports for it. Learns online."""

    def __init__(self, n_features: int, lr: float = 0.05):
        self.w = [0.0] * n_features
        self.b = 0.0
        self.lr = lr

    def p(self, x) -> float:
        return _sigmoid(sum(w * xi for w, xi in zip(self.w, x)) + self.b)

    def update(self, x, accepted: bool) -> None:
        err = (1.0 if accepted else 0.0) - self.p(x)
        self.w = [w + self.lr * err * xi for w, xi in zip(self.w, x)]
        self.b += self.lr * err


@dataclass
class _Block:
    start: int          # where this block's first draft sits in `shown`
    drafts: list
    feats: list
    future: Future


class OptimisticSpeculator:
    def __init__(self, front, verify, gate: Gate, k: int = 4, depth: int = 2, tau: float = 0.0, workers: int = 1):
        """front(tokens) -> (guess, features): the front's next-token guess after `tokens`, and the features for it.
        depth: how many blocks may be in flight at once. tau: a draft the gate rates below tau is not proposed
        (the first draft of a block is always proposed, so every block makes progress)."""
        self.front, self.verify, self.gate = front, verify, gate
        self.k, self.depth, self.tau = k, depth, tau
        self.pool = ThreadPoolExecutor(max_workers=workers)
        self.events: list = []   # ("emit", token) or ("retract", count_removed, tokens_added)
        self.stats = {"blocks": 0, "drafted": 0, "accepted": 0, "retractions": 0}

    def close(self) -> None:
        self.pool.shutdown(wait=True)

    def _draft(self, shown):
        drafts, feats, ctx = [], [], list(shown)
        for _ in range(self.k):
            guess, x = self.front(ctx)
            if drafts and self.gate.p(x) < self.tau:
                break
            drafts.append(guess)
            feats.append(x)
            ctx.append(guess)
        return drafts, feats

    def stream(self, prompt, max_new: int):
        """Yield the events as they happen: ("emit", token) when a draft is shown, ("retract", count, tokens) when a
        wrong block is cut back. Replaying them in order gives the shown text."""
        shown: list = []
        pending: deque = deque()
        ahead = 1   # blocks allowed in flight: one, until a block is accepted in full (a rejected block would waste the next)
        while True:
            while len(pending) < ahead and len(shown) < max_new:
                drafts, feats = self._draft(list(prompt) + shown)
                block = _Block(start=len(shown), drafts=drafts, feats=feats,
                               future=self.pool.submit(self.verify, list(prompt) + shown, list(drafts)))
                for token in drafts:
                    shown.append(token)
                    event = ("emit", token)
                    self.events.append(event)
                    yield event
                pending.append(block)
                self.stats["blocks"] += 1
                self.stats["drafted"] += len(drafts)
            if not pending:
                break
            block = pending.popleft()
            truth = block.future.result()
            m = 0
            while m < len(block.drafts) and block.drafts[m] == truth[m]:
                m += 1
            for i in range(min(m + 1, len(block.drafts))):
                self.gate.update(block.feats[i], accepted=(i < m))
            self.stats["accepted"] += m
            ahead = self.depth if m == len(block.drafts) else 1
            if m < len(block.drafts):
                keep = block.start + m
                removed = len(shown) - keep
                fix = [truth[m]]
                del shown[keep:]
                shown.extend(fix)
                event = ("retract", removed, fix)
                self.events.append(event)
                self.stats["retractions"] += 1
                for later in pending:
                    later.future.cancel()
                pending.clear()
                yield event

    def run(self, prompt, max_new: int) -> list:
        """The shown text once generation is done: the replay of stream()."""
        return replay(self.stream(prompt, max_new))[:max_new]


def replay(events) -> list:
    """The shown text that a sequence of stream() events leaves behind."""
    out: list = []
    for event in events:
        if event[0] == "emit":
            out.append(event[1])
        else:
            _, removed, added = event
            del out[len(out) - removed:]
            out.extend(added)
    return out
