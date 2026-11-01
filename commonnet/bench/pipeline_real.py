"""The real Qwen3-8B (MLX 4-bit) split into three stages on this machine, behind delay proxies, with the first F layers
as the local front. Compares plain decoding, sequential speculation and the pipeline, and checks every output against
plain decoding. Everything runs in this process; the wire path (HTTP, JSON, delay proxy) is the real one.

    python -m commonnet.bench.pipeline_real --checkpoint DIR [--rtt-ms 0 30] [--front-layers 9] [--new 48] [--k 4]
"""
from __future__ import annotations

import argparse
import json
import os
import time

import torch
from transformers import AutoTokenizer

from commonnet import speculative as spec
from commonnet.bench.proxy import DelayProxy
from commonnet.client import BlockEndpoint
from commonnet.client4 import Client4
from commonnet.localfront import LocalFront
from commonnet.net import factory
from commonnet.net.server import BlockServer
from commonnet.net.transport import HttpTransport
from commonnet.pipeline import pipelined_generate

STAGES = ((0, 12), (12, 24), (24, 36))
PROMPT_TEXT = "Explain in two sentences why the sky is blue."


def run(checkpoint: str, rtt_ms: float, front_layers: int, new: int, k: int, depth: int, proposer: str = "flash") -> dict:
    os.environ.setdefault("COMMONNET_DTYPE", "bfloat16")   # as a real node does
    servers, proxies = [], []
    try:
        for i, (a, b) in enumerate(STAGES):
            block = factory.build_block(a, b, backend="mlx", checkpoint=checkpoint)
            srv = BlockServer(block, allow_chain_private=True).start()
            servers.append(srv)
            proxies.append(DelayProxy(srv.port, rtt_ms=rtt_ms, seed=i))
        eps = [BlockEndpoint(f"hop{i}", a, b) for i, (a, b) in enumerate(STAGES)]
        urls = {f"hop{i}": p.url for i, p in enumerate(proxies)}
        transport = HttpTransport(urls, retries=0, sleep=lambda _: None, activation_codec="float")
        client = Client4(checkpoint, transport, fmt="mlx4", hidden_dtype=torch.float32)
        tokenizer = AutoTokenizer.from_pretrained(checkpoint)
        if proposer == "flash":
            from commonnet.speculative import FlashStep
            front = FlashStep("mlx-community/Qwen3-0.6B-4bit", target_tokenizer=tokenizer)
        else:
            front_block = factory.build_block(0, front_layers, backend="mlx", checkpoint=checkpoint)
            front = spec.FrontDrafter(LocalFront(front_block, front_layers), client._logits)
        prompt = tokenizer(PROMPT_TEXT, add_special_tokens=False)["input_ids"]

        list(client.generate_stream(eps, prompt, 4, temperature=0.0))   # warm-up: connections and kernels
        out = {"proposer": proposer, "rtt_ms": rtt_ms, "front_layers": front_layers, "k": k, "new": new}

        t0 = time.perf_counter()
        plain = list(client.generate_stream(eps, prompt, new, temperature=0.0))
        out["plain"] = {"tok_s": round(new / (time.perf_counter() - t0), 2)}

        front.reset()
        stats = spec.SpecStats()
        t0 = time.perf_counter()
        seq = list(spec.generate_stream(client, eps, prompt, new, drafter=front, k=k, stats=stats))
        out["sequential"] = {"tok_s": round(new / (time.perf_counter() - t0), 2), "exact": seq == plain,
                             "tokens_per_round": round(stats.tokens_per_round, 2)}

        front.reset()
        t0 = time.perf_counter()
        pipe, _, pstats, gate = pipelined_generate(client, eps, front, prompt, new, k=k, depth=depth)
        out["pipelined"] = {"tok_s": round(new / (time.perf_counter() - t0), 2), "exact": pipe == plain,
                            "accepted": pstats["accepted"], "drafted": pstats["drafted"],
                            "retractions": pstats["retractions"]}
        out["sample"] = tokenizer.decode(plain[:40])
        return out
    finally:
        for p in proxies:
            p.close()
        for s in servers:
            s.stop()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m commonnet.bench.pipeline_real")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--rtt-ms", type=float, nargs="+", default=[0.0, 30.0])
    ap.add_argument("--front-layers", type=int, nargs="+", default=[9])
    ap.add_argument("--new", type=int, default=48)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--proposer", choices=["flash", "front"], default="flash")
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)
    results = []
    for front in args.front_layers:
        for rtt in args.rtt_ms:
            r = run(args.checkpoint, rtt, front, args.new, args.k, args.depth, args.proposer)
            results.append(r)
            print(json.dumps({k: v for k, v in r.items() if k != "sample"}), flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
