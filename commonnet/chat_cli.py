"""Chat with the network from a terminal, streaming the reply as it is generated.

    python -m commonnet.chat_cli [--url http://127.0.0.1:11441] [--temperature 0] [--max-tokens 512]

Type a message and press Enter. /reset starts a new conversation, /quit (or Ctrl+C) leaves.
The API must be running: python -m commonnet.serve --network <network> --checkpoint <dir>.
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request

DEFAULT_URL = "http://127.0.0.1:11441"


def stream_reply(url: str, messages: list, max_tokens: int, temperature: float, out=sys.stdout, prefix: str = "") -> str:
    """Post the conversation and write each piece of the reply to `out` as it arrives. Returns the whole reply.

    A {"replace": text} delta is a correction: the network changed text already shown, so the line is redrawn with
    `prefix` and the corrected text."""
    body = json.dumps({"messages": messages, "max_tokens": max_tokens, "temperature": temperature,
                       "stream": True}).encode("utf-8")
    request = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=body,
                                     headers={"Content-Type": "application/json"})
    current = ""
    with urllib.request.urlopen(request, timeout=600) as response:
        for raw in response:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[len("data:"):].strip()
            if payload == "[DONE]":
                break
            event = json.loads(payload)
            if "error" in event:
                raise RuntimeError(str(event["error"]))
            for choice in event.get("choices", []):
                delta = choice.get("delta") or {}
                if "replace" in delta:
                    current = delta["replace"] or ""
                    out.write("\r\x1b[2K" + prefix + current)
                    out.flush()
                    continue
                piece = delta.get("content")
                if piece:
                    current += piece
                    out.write(piece)
                    out.flush()
    out.write("\n")
    return current


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m commonnet.chat_cli")
    parser.add_argument("--url", default=DEFAULT_URL, help=f"chat API address (default {DEFAULT_URL})")
    parser.add_argument("--temperature", type=float, default=0.0, help="0 is greedy (faster); above 0 samples")
    parser.add_argument("--max-tokens", type=int, default=512)
    args = parser.parse_args(argv)
    messages: list = []
    print(f"chatting with {args.url}  (/reset to start over, /quit to leave)")
    while True:
        try:
            line = input("you> ")
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        text = line.strip()
        if not text:
            continue
        if text == "/quit":
            return 0
        if text == "/reset":
            messages = []
            print("(new conversation)")
            continue
        messages.append({"role": "user", "content": text})
        print("network> ", end="", flush=True)
        try:
            reply = stream_reply(args.url, messages, args.max_tokens, args.temperature, prefix="network> ")
        except (urllib.error.URLError, OSError, RuntimeError) as error:
            print(f"\n[error] {error}")
            messages.pop()
            continue
        messages.append({"role": "assistant", "content": reply})


if __name__ == "__main__":
    sys.exit(main())
