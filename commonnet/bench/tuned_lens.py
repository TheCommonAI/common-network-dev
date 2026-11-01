"""Tuned lens for the local front: a learned linear map from the hidden state after the first F layers to the final
hidden state, fitted on the model's own outputs, so the front's guess matches the full model's next token more often
than the plain logit lens does.

    python -m commonnet.bench.tuned_lens --checkpoint DIR --front-layers 18 --out lens-18.npz

Writes the map (W, b) and prints top-1 agreement with the full model on held-out text, for the plain logit lens and for
the fitted map. The map is then used by commonnet/speculative.py's TunedFront.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from commonnet.client4 import Client4
from commonnet.net import factory
from commonnet.net.transport import from_wire

DATA = os.path.join(os.path.dirname(__file__), "..", "..", "bench", "data")
NUM_LAYERS = 36


def texts(limit: int) -> list[str]:
    out = []
    for name in ("math_gsm8k.jsonl", "general_mmlu.jsonl"):
        with open(os.path.join(DATA, name)) as f:
            for line in f:
                out.append(json.loads(line)["question"])
                if len(out) >= limit:
                    return out
    return out


def collect(checkpoint: str, front_layers: int, tokenizer, prompts, max_len: int = 96):
    front = factory.build_block(0, front_layers, backend="mlx", checkpoint=checkpoint)
    back = factory.build_block(front_layers, NUM_LAYERS, backend="mlx", checkpoint=checkpoint)
    X, Y = [], []
    for i, text in enumerate(prompts):
        ids = tokenizer(text, add_special_tokens=False)["input_ids"][:max_len]
        if len(ids) < 4:
            continue
        sid, sid2 = f"f{i}", f"b{i}"
        front.open(sid)
        h_front = front.forward(sid, front.embed(ids), 0)
        back.open(sid2)
        h_full = back.forward(sid2, h_front, 0)
        X.append(from_wire(h_front).float().numpy()[0])
        Y.append(from_wire(h_full).float().numpy()[0])
        front.close(sid)
        back.close(sid2)
    return np.concatenate(X), np.concatenate(Y)


def fit_ridge(X, Y, lam: float):
    mu = X.mean(axis=0)
    Xc = X - mu
    A = Xc.T @ Xc + lam * np.eye(X.shape[1])
    W = np.linalg.solve(A, Xc.T @ (Y - Y.mean(axis=0)))
    b = Y.mean(axis=0) - mu @ W
    return W, b


def agreement(pred: np.ndarray, target: np.ndarray, client) -> float:
    with torch.no_grad():
        p = client._logits(torch.tensor(pred, dtype=torch.float32)[None]).argmax(-1)[0]
        t = client._logits(torch.tensor(target, dtype=torch.float32)[None]).argmax(-1)[0]
    return float((p == t).float().mean())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m commonnet.bench.tuned_lens")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--front-layers", type=int, default=18)
    ap.add_argument("--texts", type=int, default=120)
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)
    os.environ.setdefault("COMMONNET_DTYPE", "bfloat16")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.checkpoint)
    prompts = texts(args.texts)
    split = int(len(prompts) * 0.8)
    t0 = time.time()
    Xtr, Ytr = collect(args.checkpoint, args.front_layers, tok, prompts[:split])
    Xte, Yte = collect(args.checkpoint, args.front_layers, tok, prompts[split:])
    print(f"collected {len(Xtr)} train and {len(Xte)} held-out positions in {time.time() - t0:.0f}s", flush=True)
    client = Client4(args.checkpoint, None, fmt="mlx4", hidden_dtype=torch.float32)
    print(f"plain logit lens, held-out top-1 agreement: {agreement(Xte, Yte, client):.3f}", flush=True)
    best = None
    for lam in (1e1, 1e2, 1e3, 1e4):
        W, b = fit_ridge(Xtr, Ytr, lam)
        acc = agreement(Xte @ W + b, Yte, client)
        print(f"ridge lambda {lam:g}: held-out top-1 agreement {acc:.3f}", flush=True)
        if best is None or acc > best[0]:
            best = (acc, lam, W, b)
    acc, lam, W, b = best
    print(f"chosen lambda {lam:g}: {acc:.3f}", flush=True)
    if args.out:
        np.savez(args.out, W=W.astype(np.float32), b=b.astype(np.float32), front_layers=args.front_layers)
        print("wrote", args.out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
