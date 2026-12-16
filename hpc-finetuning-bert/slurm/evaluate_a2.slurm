#!/bin/bash
#SBATCH --job-name=bertimbau-eval
#SBATCH --output=results/slurm-%j.out
#SBATCH --error=results/slurm-%j.err
#SBATCH --partition=gpu
#SBATCH --nodelist=pedro-alvares-cabral
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=00:10:00

set -euo pipefail

# Submeter a partir da raiz do projeto (hpc-finetuning-bert/).
cd "${SLURM_SUBMIT_DIR:-$PWD}"

# Nó de cálculo sem internet: usa apenas o cache local do Hugging Face.
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export PYTHONUNBUFFERED=1

echo "=================================="
echo "Avaliação BERTimbau (original x LoRA 1 GPU x LoRA 2 GPUs)"
echo "Job: ${SLURM_JOB_ID:-?} | Nó: $(hostname)"
echo "=================================="
date
nvidia-smi

# shellcheck disable=SC1091
source .venv/bin/activate
python src/evaluate.py --output results/metrics.json
python src/evaluate.py --model-dir models/bertimbau-lora-ddp --output results/metrics_ddp.json

echo "Avaliação finalizada."
date
