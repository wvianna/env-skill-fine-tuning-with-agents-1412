#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

if [[ -f "$PROJECT_ROOT/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "$PROJECT_ROOT/.env"
  set +a
fi

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
# 0.0.0.0 cobre só IPv4; com IPv6 disponível, :: em modo dual-stack cobre IPv4 e IPv6 em todas as interfaces.
BIND_HOST="$HOST"
if [[ "$HOST" == "0.0.0.0" ]] \
  && [[ "$(cat /proc/sys/net/ipv6/conf/all/disable_ipv6 2>/dev/null || echo 1)" == "0" ]] \
  && [[ "$(cat /proc/sys/net/ipv6/bindv6only 2>/dev/null || echo 1)" == "0" ]]; then
  BIND_HOST="::"
fi
DEFAULT_VENV="$PROJECT_ROOT/../hpc-finetuning-bert/.venv"
if [[ -n "${PYTHON:-}" ]]; then
  PYTHON_BIN="$PYTHON"
elif [[ -x "$DEFAULT_VENV/bin/python" ]]; then
  PYTHON_BIN="$DEFAULT_VENV/bin/python"
else
  PYTHON_BIN="python3"
fi

cd "$SCRIPT_DIR"
exec "$PYTHON_BIN" -m uvicorn app.main:app --host "$BIND_HOST" --port "$PORT"
