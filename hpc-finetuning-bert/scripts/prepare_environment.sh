#!/usr/bin/env bash
# Cria o ambiente Spack (Python 3.11 + CUDA externo), concretiza, instala e
# prepara o ambiente virtual Python com requirements.txt.
# Executar no nó de login, na raiz do projeto, com aprovação prévia (gate A3).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

source "$(spack location -r)/share/spack/setup-env.sh"

# Ambiente Spack por diretório: usa o spack.yaml do projeto; o lock fica em
# $ROOT/spack.lock e o estado da view em .spack-env/.
eval "$(spack env activate --sh -d "$ROOT")"
spack concretize
spack install
spack find

if [[ ! -d "$ROOT/.venv" ]]; then
  python -m venv "$ROOT/.venv"
fi
# shellcheck disable=SC1091
source "$ROOT/.venv/bin/activate"
python -m pip install --upgrade pip
pip install -r "$ROOT/requirements.txt"

python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count())"

echo "Ambiente pronto. Pré-cache do modelo (requer internet):"
echo "  source .venv/bin/activate"
echo "  python -c \"from transformers import AutoTokenizer, AutoModelForSequenceClassification;"
echo "  AutoTokenizer.from_pretrained('neuralmind/bert-base-portuguese-cased');"
echo "  AutoModelForSequenceClassification.from_pretrained('neuralmind/bert-base-portuguese-cased', num_labels=4)\""
