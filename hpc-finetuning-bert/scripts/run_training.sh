#!/usr/bin/env bash
# Submete o treinamento ao Slurm. Uso: scripts/run_training.sh [1gpu|2gpu]
# Executar a partir da raiz do projeto; a submissão real depende de aprovação (gate A6).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

mode="${1:-1gpu}"
case "$mode" in
  1gpu) sbatch slurm/finetuning_a2.slurm ;;
  2gpu) sbatch slurm/finetuning_2gpu.slurm ;;
  *)
    echo "Uso: $0 [1gpu|2gpu]" >&2
    exit 2
    ;;
esac
