#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BACKEND_DIR="$ROOT/bertimbau-classificador-web/backend"
PID_FILE="$ROOT/.web/web.pid"

pid_is_server() {
  local pid="$1"
  kill -0 "$pid" 2>/dev/null || return 1
  local cmd
  cmd="$(ps -p "$pid" -o args= 2>/dev/null || true)"
  [[ "$cmd" == *"uvicorn app.main:app"* ]]
}

stop_pid() {
  local pid="$1"
  if ! kill -0 "$pid" 2>/dev/null; then
    return 1
  fi
  kill -TERM "$pid" 2>/dev/null || true
  for _ in $(seq 1 20); do
    if ! kill -0 "$pid" 2>/dev/null; then
      return 0
    fi
    sleep 0.5
  done
  kill -KILL "$pid" 2>/dev/null || true
  return 0
}

stopped=0

if [[ -f "$PID_FILE" ]]; then
  pid="$(cat "$PID_FILE" 2>/dev/null || true)"
  if [[ "$pid" =~ ^[0-9]+$ ]] && pid_is_server "$pid"; then
    if stop_pid "$pid"; then
      echo "Serviço encerrado (PID $pid)."
      stopped=1
    fi
  fi
  rm -f "$PID_FILE"
fi

if [[ "$stopped" -eq 0 ]]; then
  # PID file ausente/obsoleto: procura apenas o backend deste projeto (mesmo usuário e cwd).
  for candidate in $(pgrep -u "$(id -u)" -f 'uvicorn app.main:app' 2>/dev/null || true); do
    [[ "$candidate" == "$$" ]] && continue
    cwd="$(readlink -f "/proc/$candidate/cwd" 2>/dev/null || true)"
    if [[ "$cwd" == "$BACKEND_DIR" ]] && pid_is_server "$candidate"; then
      if stop_pid "$candidate"; then
        echo "Serviço encerrado (PID $candidate)."
        stopped=1
      fi
    fi
  done
fi

if [[ "$stopped" -eq 0 ]]; then
  echo "Nenhum serviço do projeto em execução."
fi
