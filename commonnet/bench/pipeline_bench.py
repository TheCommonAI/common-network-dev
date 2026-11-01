"""Speed of pipelined speculation on the synthetic cluster, behind emulated link delay: plain decoding, the existing
sequential speculative decoding, and the pipeline. Output is checked against plain decoding for every run.

    python -m commonnet.bench.pipeline_bench [--rtt-ms 0 30] [--new 96] [--layer-ms 1.5] [--front-layers 1] [--k 4]

The synthetic model's compute is a sleep per layer (--layer-ms), and its drafter is the first --front-layers layers.
The numbers say how the three schemes compare under these settings; they are not a measurement of a real model.
"""
from __future__ import annotations

import argparse
import json
import time

import torch

from commonnet import speculative as spec
from commonnet.bench.proxy import DelayProxy
from commonnet.bench.synth import SynthBlock, SynthClient
from commonnet.client import BlockEndpoint
from commonnet.localfront import LocalFront
from commonnet.net.server import BlockServer
from commonnet.net.transport import HttpTransport
from commonnet.pipeline import pipelined_generate

LAYERS, HIDDEN, VOCAB = 6, 64, 256
PROMPT = [3, 10, 17, 24, 31, 38, 45]
HOPS = ((0, 2), (2, 4), (4, 6))


def run_once(rtt_ms: float, new: int, layer_ms: float, front_layers: int, k: int, depth: int) -> dict:
    servers, proxies = [], []
    try:
        for i, (a, b) in enumerate(HOPS):
            block = SynthBlock(a, b, io_layers=LAYERS, hidden=HIDDEN, vocab=VOCAB, wire_dtype="float32", layer_ms=layer_ms)
            srv = BlockServer(block, allow_chain_private=True).start()
            servers.append(srv)
            proxies.append(DelayProxy(srv.port, rtt_ms=rtt_ms, seed=i))
        eps = [BlockEndpoint(f"hop{i}", a, b) for i, (a, b) in enumerate(HOPS)]
        urls = {f"hop{i}": p.url for i, p in enumerate(proxies)}
        transport = HttpTransport(urls, retries=0, sleep=lambda _: None, activation_codec="float")
        client = SynthClient(transport, layers=LAYERS, hidden=HIDDEN, vocab=VOCAB, dtype=torch.float32)
        front_block = SynthBlock(0, front_layers, io_layers=LAYERS, hidden=HIDDEN, vocab=VOCAB,
                                 wire_dtype="float32", layer_ms=layer_ms)
        front = spec.FrontDrafter(LocalFront(front_block, front_layers), client._logits)
        client.generate_stream(eps, PROMPT, 4, temperature=0.0)            # warm the connections
        results = {}

        t0 = time.perf_counter()
        plain = list(client.generate_stream(eps, PROMPT, new, temperature=0.0))
        results["plain"] = {"tok_s": new / (time.perf_counter() - t0), "exact": True}

        front.reset()
        stats = spec.SpecStats()
        t0 = time.perf_counter()
        seq = list(spec.generate_stream(client, eps, PROMPT, new, drafter=front, k=k, stats=stats))
        results["sequential"] = {"tok_s": new / (time.perf_counter() - t0), "exact": seq == plain,
                                 "tokens_per_round": round(stats.tokens_per_round, 2)}

        front.reset()
        t0 = time.perf_counter()
        pipe, _, pstats, gate = pipelined_generate(client, eps, front, PROMPT, new, k=k, depth=depth)
        results["pipelined"] = {"tok_s": new / (time.perf_counter() - t0), "exact": pipe == plain,
                                "retractions": pstats["retractions"], "accepted": pstats["accepted"],
                                "drafted": pstats["drafted"]}
        return results
    finally:
        for p in proxies:
            p.close()
        for s in servers:
            s.stop()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m commonnet.bench.pipeline_bench")
    ap.add_argument("--rtt-ms", type=float, nargs="+", default=[0.0, 30.0])
    ap.add_argument("--new", type=int, default=96)
    ap.add_argument("--layer-ms", type=float, default=1.5)
    ap.add_argument("--front-layers", type=int, default=1)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)
    report = {}
    for rtt in args.rtt_ms:
        report[str(rtt)] = run_once(rtt, args.new, args.layer_ms, args.front_layers, args.k, args.depth)
        row = report[str(rtt)]
        print(f"rtt {rtt:>5.1f} ms per hop:", "  ".join(
            f"{name} {v['tok_s']:.2f} tok/s ({'exact' if v['exact'] else 'DIFFERENT'})" for name, v in row.items()), flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"settings": vars(args), "results": report}, f, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
