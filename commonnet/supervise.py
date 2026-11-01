"""Keep a node or the chat API running: restart it when it exits, with a short backoff, and stop cleanly on Ctrl+C
or SIGTERM. A node that drops out comes back by itself, so a run waiting for a replacement stage (see
FAILOVER_WAIT_SECONDS in commonnet/netclient.py) can carry on once it is up again.

    python -m commonnet.supervise [--backoff 5] -- python -m commonnet.node --network qwen3-8b --lan
"""
from __future__ import annotations

import argparse
import signal
import subprocess
import sys
import time

MAX_BACKOFF = 60.0
HEALTHY_AFTER = 60.0   # a child that ran this long before exiting was healthy: the next restart starts from the base backoff


def run(cmd, backoff: float = 5.0, log=print, sleep=time.sleep, max_restarts: int | None = None) -> int:
    """Run `cmd` again each time it exits with an error. Returns the exit code once a stop is requested, the child
    exits 0, or max_restarts is spent."""
    state = {"stop": False, "child": None}

    def request_stop(signum, frame):
        state["stop"] = True
        child = state["child"]
        if child is not None and child.poll() is None:
            child.send_signal(signal.SIGTERM)

    previous = {sig: signal.signal(sig, request_stop) for sig in (signal.SIGINT, signal.SIGTERM)}
    restarts, delay = 0, backoff
    try:
        while True:
            started = time.monotonic()
            state["child"] = subprocess.Popen(cmd)
            code = state["child"].wait()
            state["child"] = None
            if state["stop"] or code == 0:   # asked to stop, or finished on purpose (exit 0): not a drop-out
                return code
            lived = time.monotonic() - started
            restarts += 1
            if max_restarts is not None and restarts > max_restarts:
                return code
            log(f"supervise: exited with code {code} after {lived:.0f}s; restart {restarts} in {delay:.0f}s")
            sleep(delay)
            if state["stop"]:
                return code
            delay = backoff if lived >= HEALTHY_AFTER else min(MAX_BACKOFF, delay * 2)
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--" not in argv:
        print("usage: python -m commonnet.supervise [--backoff S] -- COMMAND [ARGS...]", file=sys.stderr)
        return 2
    cut = argv.index("--")
    parser = argparse.ArgumentParser(prog="python -m commonnet.supervise")
    parser.add_argument("--backoff", type=float, default=5.0, help="seconds before the first restart (default 5)")
    args = parser.parse_args(argv[:cut])
    cmd = argv[cut + 1:]
    if not cmd:
        print("supervise: no command after --", file=sys.stderr)
        return 2
    return run(cmd, backoff=args.backoff, log=lambda m: print(m, file=sys.stderr, flush=True))


if __name__ == "__main__":
    sys.exit(main())
