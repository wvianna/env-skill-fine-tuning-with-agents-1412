# Fine-tuning do BERTimbau com LoRA em HPC (GPU NVIDIA A2)

Estudo de caso de ajuste fino (fine-tuning) de um modelo de linguagem em português
para classificar solicitações técnicas em quatro categorias: `HARDWARE`, `SOFTWARE`,
`REDE` e `INFRAESTRUTURA`. Usa PyTorch, Hugging Face Transformers, PEFT (LoRA), Spack
e Slurm no cluster Escola de Sagres (nó GPU `pedro-alvares-cabral`, 2 × NVIDIA A2).

Especificação completa do estudo: [`../docs/memorial.md`](../docs/memorial.md).

## Estrutura

```text
hpc-finetuning-bert/
├── README.md
├── RELATORIO_COMPARATIVO.md # relatório consolidado comparativo
├── spack.yaml
├── requirements.txt
├── data/
│   ├── train.jsonl          # 560 registros (140 por classe)
│   ├── validation.jsonl     # 120 registros (30 por classe)
│   └── test.jsonl           # 120 registros (30 por classe)
├── src/
│   ├── train.py             # fine-tuning LoRA (1 GPU)
│   ├── train_ddp.py         # entrada DDP via torchrun (2 GPUs)
│   ├── evaluate.py          # métricas: modelo original × adaptado
│   └── predict.py           # inferência com o adaptador treinado
├── scripts/
│   ├── generate_data.py     # gera e valida a divisão estratificada
│   ├── check_gpu.sh
│   ├── prepare_environment.sh
│   └── run_training.sh
├── slurm/
│   ├── finetuning_a2.slurm      # 1 GPU
│   ├── finetuning_2gpu.slurm    # 2 GPUs (torchrun/DDP)
│   └── evaluate_a2.slurm        # avaliação no nó GPU
├── tests/
│   └── test_data.py
├── article/                 # artigo científico em LaTeX (build/article.pdf)
├── results/                 # métricas e logs
└── models/                  # adaptador LoRA salvo
```

## Fluxo

```mermaid
flowchart TD
    A[Dados JSONL] --> B[Tokenização]
    B --> C[BERTimbau pré-treinado]
    C --> D[LoRA r=8 alpha=16]
    D --> E[Treino no Slurm com GPU A2]
    E --> F[Adaptador LoRA]
    F --> G[Avaliação no conjunto de teste]
    G --> H[Inferência]
```

## Ambiente

Fatos do cluster (verificados em `.agents/skills/spack-hpc-environment/profiles/escola-de-sagres.md`):
Spack 0.23.1, `gcc@8.5.0`, CUDA externo 12.4.1, driver 550.54.14, partição `gpu`
com `gres=gpu:2`.

1. Conferir GPU e Spack no nó de login:
   `source "$(spack location -r)/share/spack/setup-env.sh"` e `scripts/check_gpu.sh`.
2. Preparar o ambiente **com aprovação** (cria ambiente Spack, concretiza, instala
   `python@3.11.9`, gera `.venv` e instala `requirements.txt`):
   ```bash
   source "$(spack location -r)/share/spack/setup-env.sh"
   scripts/prepare_environment.sh
   ```
   O lock de reprodutibilidade fica em `spack.lock` na raiz do projeto.
3. Pré-cache do modelo (requer internet no nó de login; o nó de cálculo pode não ter):
   ```bash
   source .venv/bin/activate
   python -c "from transformers import AutoTokenizer, AutoModelForSequenceClassification; \
   AutoTokenizer.from_pretrained('neuralmind/bert-base-portuguese-cased'); \
   AutoModelForSequenceClassification.from_pretrained('neuralmind/bert-base-portuguese-cased', num_labels=4)"
   ```
   Observação: `torch==2.3.1` traz runtime CUDA 12.1 compatível com o driver 550;
   não é necessário compilar CUDA.

## Dados

```bash
python3 scripts/generate_data.py            # seed padrão 42
python3 -m unittest discover -s tests -v
```

O conjunto é sintético e didático (800 registros, 200 por classe, divisão
estratificada 70/15/15: 560/120/120). Não evidencia desempenho em produção.

## Execução

Submeter sempre a partir da raiz de `hpc-finetuning-bert/`:

```bash
source "$(spack location -r)/share/spack/setup-env.sh"
scripts/run_training.sh 1gpu        # sbatch slurm/finetuning_a2.slurm
scripts/run_training.sh 2gpu        # sbatch slurm/finetuning_2gpu.slurm
sbatch slurm/evaluate_a2.slurm      # avaliação após o treino
squeue -u "$USER"
```

Os jobs exportam `HF_HUB_OFFLINE=1` / `TRANSFORMERS_OFFLINE=1`: o nó de cálculo
não tem internet e o modelo precisa estar pré-cacheado no login (passo 3 acima).

Cada submissão exige aprovação explícita (gate A6). Acompanhar em tempo real com
`squeue`, `scontrol show job <JOBID>` e `tail -f results/slurm-<JOBID>.out`;
monitorar GPU com `nvidia-smi` ou `watch -n 1 nvidia-smi`.

O treino usa 15 épocas por padrão (`src/train.py`, `--epochs`).

Saídas:

- `models/bertimbau-lora/` — adaptador LoRA (1 GPU);
- `models/bertimbau-lora-ddp/` — adaptador LoRA (2 GPUs);
- `results/training_metrics.json` e `results/training_metrics_ddp.json`;
- `results/checkpoints*/` e `results/slurm-<JOBID>.{out,err}`.

## Avaliação e inferência

```bash
source .venv/bin/activate
python src/evaluate.py     # gera results/metrics.json (original × LoRA)
python src/predict.py "A conexão com a rede institucional está muito lenta."
```

`results/metrics.json` contém acurácia, precisão/recall/F1 por classe, F1 macro e
matriz de confusão para o modelo BERTimbau original (cabeça de classificação
aleatória, sem fine-tuning) e para o modelo adaptado com LoRA.

## Resultados da execução (2026-12-16, nó `pedro-alvares-cabral`)

Experimento final (800 registros, 15 épocas, `seed=42`):

| Experimento | Job | GPUs | `train_runtime` | Throughput | Memória pico/GPU | `eval_f1` (val.) |
|---|---:|---:|---:|---:|---:|---:|
| A — 1 GPU | 27761 | 1 | 47,42 s | 177,13 amostras/s | 526,23 MiB | 0,9917 |
| B — 2 GPUs (DDP) | 27762 | 2 | 25,16 s | 333,92 amostras/s | 835,88 MiB | 1,0000 |

Ganho do DDP: 1,885× no tempo de treino; memória de pico +58,8% por GPU.

Avaliação no conjunto de teste (120 exemplos, job 27763):

| Modelo | Acurácia | F1 macro |
|---|---:|---:|
| BERTimbau original (cabeça aleatória) | 0,2000 | 0,1155 |
| BERTimbau + LoRA (1 GPU) | 0,9917 | 0,9917 |
| BERTimbau + LoRA (2 GPUs) | 0,9833 | 0,9833 |

Piloto anterior (240 registros, 5 épocas): jobs 27754 (1 GPU, 5,36 s, val. F1
0,8155) e 27755 (2 GPUs, 3,32 s, val. F1 0,7389); F1 de teste de 0,6832 (1 GPU)
contra 0,2260 do original. O piloto foi mantido em `results/slurm-27754.out` e
`results/slurm-27755.out`.

Observações: `eval_f1` de validação maior que o F1 de teste no piloto porque os
templates e sintomas foram separados por índice; o conjunto sintético pequeno não
permite concluir generalização. No DDP o batch efetivo dobra (16) e o número de
passos cai, o que explica as diferenças de F1 com os mesmos hiperparâmetros.

Relatório consolidado: [`RELATORIO_COMPARATIVO.md`](RELATORIO_COMPARATIVO.md).
Artigo científico: [`article/build/article.pdf`](article/build/article.pdf)
(fonte em `article/main.tex`).

## Limitações

- Dataset sintético pequeno: serve para demonstrar o fluxo, não para produção.
- Medições em nó compartilhado são indicativas; repetir em janela controlada.
- O ganho com 2 GPUs pode não aparecer em conjunto tão pequeno; o objetivo é
  demonstrar o treinamento distribuído e seu custo de comunicação.

## Licença

MIT — ver [`../LICENSE`](../LICENSE).
