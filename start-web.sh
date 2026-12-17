#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WEB_DIR="$ROOT/bertimbau-classificador-web"
BACKEND_DIR="$WEB_DIR/backend"
FRONTEND_DIR="$WEB_DIR/frontend"
STATE_DIR="$ROOT/.web"
PID_FILE="$STATE_DIR/web.pid"
LOG_FILE="$STATE_DIR/web.log"

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
# 0.0.0.0 cobre só IPv4; com IPv6 disponível, :: em modo dual-stack cobre IPv4 e IPv6 em todas as interfaces.
BIND_HOST="$HOST"
if [[ "$HOST" == "0.0.0.0" ]] \
  && [[ "$(cat /proc/sys/net/ipv6/conf/all/disable_ipv6 2>/dev/null || echo 1)" == "0" ]] \
  && [[ "$(cat /proc/sys/net/ipv6/bindv6only 2>/dev/null || echo 1)" == "0" ]]; then
  BIND_HOST="::"
fi
MODEL_DIR="${MODEL_DIR:-$ROOT/hpc-finetuning-bert/models/bertimbau-lora}"
if [[ "$MODEL_DIR" != /* ]]; then
  MODEL_DIR="$WEB_DIR/$MODEL_DIR"
fi

if [[ ! -f "$MODEL_DIR/adapter_config.json" || ! -f "$MODEL_DIR/adapter_model.safetensors" ]]; then
  echo "ERRO: adaptador LoRA não encontrado em $MODEL_DIR (esperado adapter_config.json e adapter_model.safetensors)." >&2
  exit 1
fi

pid_is_server() {
  local pid="$1"
  kill -0 "$pid" 2>/dev/null || return 1
  local cmd
  cmd="$(ps -p "$pid" -o args= 2>/dev/null || true)"
  [[ "$cmd" == *"uvicorn app.main:app"* ]]
}

if [[ -f "$PID_FILE" ]]; then
  existing_pid="$(cat "$PID_FILE" 2>/dev/null || true)"
  if [[ "$existing_pid" =~ ^[0-9]+$ ]] && pid_is_server "$existing_pid"; then
    echo "Serviço já em execução (PID $existing_pid)."
    echo "Dashboard: http://$HOST:$PORT/"
    echo "URL local: http://127.0.0.1:$PORT/"
    exit 0
  fi
  rm -f "$PID_FILE"
fi

if curl -fsS -o /dev/null --max-time 2 "http://127.0.0.1:$PORT/api/health" 2>/dev/null; then
  echo "ERRO: a porta $PORT já está em uso por outro processo (execute ./stop-web.sh se for o backend deste projeto)." >&2
  exit 1
fi

if [[ -n "${PYTHON:-}" ]]; then
  PYTHON_BIN="$PYTHON"
elif [[ -x "$ROOT/hpc-finetuning-bert/.venv/bin/python" ]]; then
  PYTHON_BIN="$ROOT/hpc-finetuning-bert/.venv/bin/python"
else
  if [[ ! -x "$WEB_DIR/backend/.venv/bin/python" ]]; then
    echo "Criando venv do backend em $WEB_DIR/backend/.venv ..."
    python3 -m venv "$WEB_DIR/backend/.venv"
  fi
  PYTHON_BIN="$WEB_DIR/backend/.venv/bin/python"
fi

if ! "$PYTHON_BIN" -c "import fastapi, uvicorn, torch, transformers, peft" >/dev/null 2>&1; then
  echo "Instalando dependências do backend ..."
  "$PYTHON_BIN" -m pip install -r "$BACKEND_DIR/requirements.txt"
  if ! "$PYTHON_BIN" -c "import fastapi, uvicorn, torch, transformers, peft" >/dev/null 2>&1; then
    echo "ERRO: dependências do backend continuam indisponíveis em $PYTHON_BIN." >&2
    exit 1
  fi
fi

if ! command -v node >/dev/null 2>&1 || ! command -v npm >/dev/null 2>&1; then
  echo "ERRO: node e npm são necessários para preparar o frontend." >&2
  exit 1
fi

if [[ ! -d "$FRONTEND_DIR/node_modules" ]]; then
  echo "Instalando dependências do frontend ..."
  (cd "$FRONTEND_DIR" && npm install)
fi

need_build=0
if [[ ! -f "$FRONTEND_DIR/dist/index.html" ]]; then
  need_build=1
else
  dist_ref="$FRONTEND_DIR/dist/index.html"
  newer_src="$(find "$FRONTEND_DIR/src" -type f -newer "$dist_ref" -print -quit 2>/dev/null || true)"
  newer_cfg="$(find "$FRONTEND_DIR" -maxdepth 1 -type f \
    \( -name 'index.html' -o -name 'package.json' -o -name 'vite.config.ts' \
    -o -name 'tsconfig*.json' -o -name 'tailwind.config.js' -o -name 'postcss.config.js' \) \
    -newer "$dist_ref" -print -quit 2>/dev/null || true)"
  if [[ -n "$newer_src" || -n "$newer_cfg" ]]; then
    need_build=1
  fi
fi

if [[ "$need_build" -eq 1 ]]; then
  echo "Compilando frontend ..."
  (cd "$FRONTEND_DIR" && npm run build)
fi

mkdir -p "$STATE_DIR"
cd "$BACKEND_DIR"
MODEL_DIR="$MODEL_DIR" HOST="$HOST" PORT="$PORT" nohup "$PYTHON_BIN" -m uvicorn app.main:app \
  --host "$BIND_HOST" --port "$PORT" > "$LOG_FILE" 2>&1 &
PID=$!
echo "$PID" > "$PID_FILE"
cd "$ROOT"

cleanup_failed_start() {
  local message="$1"
  echo "ERRO: $message" >&2
  tail -n 40 "$LOG_FILE" >&2 || true
  if kill -0 "$PID" 2>/dev/null; then
    kill -TERM "$PID" 2>/dev/null || true
    sleep 1
    kill -KILL "$PID" 2>/dev/null || true
  fi
  rm -f "$PID_FILE"
  exit 1
}

echo "Iniciando backend (PID $PID); aguardando carregamento dos modelos ..."
ready=0
body=""
deadline=$((SECONDS + 180))
while (( SECONDS < deadline )); do
  if ! kill -0 "$PID" 2>/dev/null; then
    cleanup_failed_start "o backend encerrou durante a inicialização."
  fi
  body="$(curl -fsS --max-time 2 "http://127.0.0.1:$PORT/api/health" 2>/dev/null || true)"
  if [[ -n "$body" ]] && "$PYTHON_BIN" -c 'import json, sys; sys.exit(0 if json.loads(sys.argv[1]).get("model_loaded") else 1)' "$body" 2>/dev/null; then
    ready=1
    break
  fi
  sleep 2
done

if [[ "$ready" -ne 1 ]]; then
  cleanup_failed_start "tempo esgotado (180 s) aguardando /api/health."
fi

missing_models="$("$PYTHON_BIN" -c 'import json, sys; m = json.loads(sys.argv[1]).get("models_loaded", {}); print(", ".join(sorted(k for k, v in m.items() if not v)))' "$body" 2>/dev/null || true)"
if [[ -n "$missing_models" ]]; then
  echo "AVISO: modelo(s) indisponível(is) no backend: $missing_models (veja $LOG_FILE)."
fi

if [[ "$HOST" == "0.0.0.0" || "$HOST" == "::" ]]; then
  echo "Dashboard: http://$HOST:$PORT/ (escuta em todas as interfaces; use o IP do host para acesso externo)"
else
  echo "Dashboard: http://$HOST:$PORT/"
fi
echo "URL local: http://127.0.0.1:$PORT/"
echo "PID: $PID"
echo "Log: $LOG_FILE"
