#!/usr/bin/env bash
# Verifica GPU, driver e disponibilidade do PyTorch/CUDA.
# Em nó de login sem GPU o resultado esperado é o aviso de driver ausente.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "Host: $(hostname)"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<não definido>}"

if command -v nvidia-smi >/dev/null 2>&1; then
  if nvidia-smi -L; then
    nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv
  else
    echo "AVISO: nvidia-smi não conseguiu comunicar com o driver NVIDIA."
    echo "Execute este script em um nó GPU (via Slurm) para ver as GPUs."
  fi
else
  echo "AVISO: nvidia-smi não encontrado no PATH."
fi

if [[ -x "$ROOT/.venv/bin/python" ]]; then
  "$ROOT/.venv/bin/python" - <<'PY'
import torch
print("torch:", torch.__version__)
print("cuda disponível:", torch.cuda.is_available())
print("quantidade de GPUs:", torch.cuda.device_count())
if torch.cuda.is_available():
    print("GPU 0:", torch.cuda.get_device_name(0))
PY
else
  echo "AVISO: ambiente virtual .venv não encontrado; execute scripts/prepare_environment.sh."
fi
