#!/usr/bin/env bash
# One command to join the network and keep the node running: restarts it if it drops out.
#   ./scripts/start-node.sh --network qwen3-8b            (add --lan on a home network)
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-python3}"
if [ -x .venv/bin/python ]; then PY=.venv/bin/python; fi
exec "$PY" -m commonnet.supervise -- "$PY" -m commonnet.node "$@"
