"""Trace one request through the layer network (a dev tool).

    python -m commonnet.trace NETWORK [--prompt-tokens 16] [--tokens 4] [--warm] [--json]

NETWORK is a seed URL, a manifest file, or "dht", as for commonnet.serve. The request goes through the same client and
route the chat API uses. Each step is one trip of the packet through the route: the prompt first, then one token at a
time. For every call it prints the hop, the peer, the path, whether the connection was reused, the block's own compute
(server_ms), the network time (total_ms - server_ms: link, serialisation, queueing, tunnel) and the client time (wall time
minus the calls: embedding, head, sampling). A local front runs in this process, so its time is in the client time.

The trace is cold unless --warm is given (one request first, so the connections are already open). Speculative decoding
is not traced: this follows plain decoding, one packet per token.
"""
from __future__ import annotations

import argparse
import json
import sys

from commonnet.bench import live
from commonnet.netclient import Network


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m commonnet.trace", description=__doc__.split("\n\n")[0])
    p.add_argument("network", help="a seed URL, a manifest file, or 'dht'")
    p.add_argument("--prompt-tokens", type=int, default=16, help="prompt length in tokens (default 16)")
    p.add_argument("--tokens", type=int, default=4, help="tokens to generate after the prompt (default 4)")
    p.add_argument("--checkpoint", help="local client checkpoint (default: download the manifest's client_repo)")
    p.add_argument("--client-format", choices=["mlx4", "fp16", "fp32"], default="mlx4")
    p.add_argument("--bootstrap", action="append", default=[], metavar="HOST:PORT")
    p.add_argument("--warm", action="store_true", help="send one request first so the connections are open")
    p.add_argument("--json", action="store_true", help="print the raw trace as JSON")
    return p


def _hop_label(hop_index, route) -> str:
    if not (0 <= hop_index < len(route)):
        return "hop ?"
    peer = route[hop_index]["peers"][0]
    lo, hi = route[hop_index]["window"]
    return f"hop {hop_index} layers {lo}-{hi} {peer['peer']} {peer['host']}"


def _call_line(call, route) -> str:
    hop, index = call.get("hop", (-1, 0))
    total = call["total_ms"]
    server = call.get("server_ms")
    network = total - server if server is not None else None
    reused = "reused" if call.get("reused") else "new   "
    server_txt = f"{server:8.1f}" if server is not None else "     n/a"
    network_txt = f"{network:8.1f}" if network is not None else "     n/a"
    return (f"    {_hop_label(hop, route)}  {call['path']:<9} {call['status']}  {reused}  "
            f"total {total:8.1f}  server {server_txt}  network {network_txt} ms")


def format_trace(out: dict, route: list, network_id: str, model: str) -> str:
    lines = [f"network {network_id}  model {model}  route {len(route)} stage(s)"]
    for h in route:
        lines.append(f"  {_hop_label(h['hop'], route)}")
    for i, step in enumerate(out["steps"], start=1):
        kind = "prefill" if step["kind"] == "prefill" else "decode"
        lines.append("")
        lines.append(f"step {i} ({kind}): wall {step['wall_ms']:.1f} ms  compute {step['compute_ms']:.1f}  "
                     f"network {step['network_ms']:.1f}  client {step['client_ms']:.1f} ms")
        for call in step["hops"]:
            lines.append(_call_line(call, route))
    steps = out["steps"]
    if steps:
        total = {k: sum(s[k] for s in steps) for k in ("wall_ms", "compute_ms", "network_ms", "client_ms")}
        lines.append("")
        lines.append(f"all {len(steps)} steps: wall {total['wall_ms']:.1f} ms  compute {total['compute_ms']:.1f}  "
                     f"network {total['network_ms']:.1f}  client {total['client_ms']:.1f} ms")
    lines.append(f"tokens generated: {len(out.get('tokens', []))}")
    return "\n".join(lines)


def trace(spec, *, make_client, prompt_tokens: int, tokens: int, warm: bool = False, bootstrap=()) -> dict:
    net = Network.open(spec, bootstrap)
    client, make_ids, run, stop_ids, _drafter = make_client(net)
    manifest = net.manifest
    _endpoints, transport = net.plan()   # resolves the route once, so describe_route can read it
    transport.shutdown()
    route = live.describe_route(net)
    ids = make_ids(prompt_tokens)
    if warm:
        run(lambda: live.generate_once(net, client, ids, 1, stop_ids=stop_ids))
    out = run(lambda: live.generate_once(net, client, ids, tokens, stop_ids=stop_ids))
    out["asked"] = tokens
    return {"network": manifest.id, "model": manifest.model.get("name", manifest.id), "route": route,
            "prompt_tokens": prompt_tokens, "steps": out["steps"], "tokens": out["tokens"], "asked": tokens}


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    make_client = live.real_client_factory(args.checkpoint, client_format=args.client_format)
    spec = None if args.network == "dht" else args.network
    result = trace(spec, make_client=make_client, prompt_tokens=args.prompt_tokens, tokens=args.tokens,
                   warm=args.warm, bootstrap=args.bootstrap)
    if args.json:
        print(json.dumps(result, indent=2, default=str))
    else:
        print(format_trace(result, result["route"], result["network"], result["model"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
