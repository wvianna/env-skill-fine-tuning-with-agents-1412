#!/bin/bash
#SBATCH --job-name=bertimbau-lora-ddp
#SBATCH --output=results/slurm-%j.out
#SBATCH --error=results/slurm-%j.err
#SBATCH --partition=gpu
#SBATCH --nodelist=pedro-alvares-cabral
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:2
#SBATCH --time=00:30:00

set -euo pipefail

# Submeter a partir da raiz do projeto (hpc-finetuning-bert/).
cd "${SLURM_SUBMIT_DIR:-$PWD}"

# Nó de cálculo sem internet: usa apenas o cache local do Hugging Face.
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export PYTHONUNBUFFERED=1

echo "=================================="
echo "Fine-tuning BERTimbau com LoRA (2 GPUs, DDP)"
echo "Job: ${SLURM_JOB_ID:-?} | Nó: $(hostname)"
echo "=================================="
date
nvidia-smi
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-(não definido)}"

# shellcheck disable=SC1091
source .venv/bin/activate
torchrun --standalone --nproc_per_node=2 src/train_ddp.py \
  --output-dir models/bertimbau-lora-ddp \
  --metrics-file results/training_metrics_ddp.json \
  --checkpoint-dir results/checkpoints-ddp

echo "Treinamento distribuído finalizado."
date
