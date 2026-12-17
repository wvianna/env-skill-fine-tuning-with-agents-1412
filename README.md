# Fine-tuning do BERTimbau com LoRA em HPC (GPUs NVIDIA A2)

Estudo de caso de **fine-tuning** de um modelo de linguagem em português para
classificar solicitações técnicas em quatro categorias — `HARDWARE`, `SOFTWARE`,
`REDE` e `INFRAESTRUTURA` — executado em um cluster HPC com **duas GPUs NVIDIA A2**,
com ambiente reprodutível em **Spack** e execução gerenciada pelo **Slurm**.

O material reúne a especificação do estudo (`docs/memorial.md`), o projeto
computacional (`hpc-finetuning-bert/`), o relatório consolidado e um artigo
científico em LaTeX.

## Fluxo do estudo de caso

```mermaid
flowchart TD
    A["Dados sintéticos JSONL<br/>800 registros, 4 classes"] --> B["Tokenização BERTimbau<br/>max. 128 tokens"]
    B --> C["Modelo pré-treinado<br/>neuralmind/bert-base-portuguese-cased"]
    C --> D["LoRA: r=8, alpha=16<br/>0,2728% parâmetros treináveis"]
    D --> E["Treino no Slurm<br/>1 GPU ou 2 GPUs (DDP)"]
    E --> F["Adaptador LoRA salvo"]
    F --> G["Avaliação no conjunto de teste<br/>acurácia, precisão, recall, F1, matriz de confusão"]
    G --> H["Inferência com novos textos"]
```

Resultados medidos no cluster (120 exemplos de teste, 15 épocas):

| Modelo | Acurácia | F1 macro |
|---|---:|---:|
| BERTimbau original (sem fine-tuning) | 0,2000 | 0,1155 |
| BERTimbau + LoRA (1 GPU) | 0,9917 | 0,9917 |
| BERTimbau + LoRA (2 GPUs, DDP) | 0,9833 | 0,9833 |

| Treinamento | Tempo | Vazão | Memória pico/GPU |
|---|---:|---:|---:|
| 1 GPU (job 27761) | 47,42 s | 177,13 amostras/s | 526,23 MiB |
| 2 GPUs DDP (job 27762) | 25,16 s (1,885×) | 333,92 amostras/s | 835,88 MiB |

## Ambiente HPC

Fatos verificados no cluster Escola de Sagres (detalhes em
`.agents/skills/spack-hpc-environment/profiles/escola-de-sagres.md`):

- Nó GPU `pedro-alvares-cabral`, partição `gpu`, `gres=gpu:2`, 64 CPUs,
  ~257 GB de memória, 2 × NVIDIA A2 (15.356 MiB cada), driver 550.54.14.
- Nó de login `mgt1` (onde se concretiza o Spack e se pré-cacheia o modelo).
- Spack 0.23.1, `gcc@8.5.0`, CUDA 12.4.1 institucional reutilizado como externo.
- Slurm 23.11.8.
- **O nó GPU não tem acesso à internet**: o modelo é pré-cacheado no login e os
  jobs exportam `HF_HUB_OFFLINE=1` e `TRANSFORMERS_OFFLINE=1`.

```mermaid
flowchart LR
    subgraph LOGIN["Nó de login mgt1 (com internet)"]
        S["Spack 0.23.1<br/>python@3.11.9 + CUDA 12.4.1 externo"]
        V[".venv<br/>torch 2.3.1+cu121 · transformers 4.42.4<br/>peft 0.11.1 · scikit-learn 1.5.1"]
        C["Cache Hugging Face<br/>BERTimbau (~419 MB)"]
        S --> V
    end
    subgraph SLURM["Slurm — partição gpu"]
        J["sbatch slurm/finetuning_a2.slurm<br/>ou finetuning_2gpu.slurm"]
    end
    subgraph GPU["Nó pedro-alvares-cabral (sem internet)"]
        G0["NVIDIA A2 #0"]
        G1["NVIDIA A2 #1"]
        R["Trainer / DDP<br/>HF_HUB_OFFLINE=1"]
        G0 --- R
        G1 --- R
    end
    V --> J
    C --> J
    J --> R
```

### Artefatos do ambiente

| Item | Caminho |
|---|---|
| Manifesto Spack | `hpc-finetuning-bert/spack.yaml` |
| Lock concreto (reprodutibilidade) | `hpc-finetuning-bert/spack.lock` |
| Dependências Python fixadas | `hpc-finetuning-bert/requirements.txt` |
| Ambiente virtual | `hpc-finetuning-bert/.venv/` |
| Visão/estado Spack | `hpc-finetuning-bert/.spack-env/` |

## Como reproduzir

Executar a partir de `hpc-finetuning-bert/`, com aprovação para os gates de
instalação e submissão:

```bash
cd hpc-finetuning-bert
source "$(spack location -r)/share/spack/setup-env.sh"

# 1. Ambiente Spack (python@3.11.9 + CUDA externo) e .venv
scripts/prepare_environment.sh

# 2. Pré-cache do modelo no login (requer internet)
source .venv/bin/activate
python -c "from transformers import AutoTokenizer, AutoModelForSequenceClassification; \
AutoTokenizer.from_pretrained('neuralmind/bert-base-portuguese-cased'); \
AutoModelForSequenceClassification.from_pretrained('neuralmind/bert-base-portuguese-cased', num_labels=4)"

# 3. Dados (seed 42) e testes
python3 scripts/generate_data.py
python3 -m unittest discover -s tests -v

# 4. Treinamento e avaliação no Slurm
scripts/run_training.sh 1gpu
scripts/run_training.sh 2gpu
sbatch slurm/evaluate_a2.slurm

# 5. Inferência
python src/predict.py "A conexão com a rede institucional está muito lenta."
```

Cada job usa `cpus-per-task=8`, `mem=32G`, `nodes=1`, `ntasks=1` e
`time=00:30:00`. O treinamento usa 15 épocas por padrão (`src/train.py`,
`--epochs`).

## Interface web (BERTimbau)

Aplicação web (FastAPI + Vue 3) para classificar descrições de problemas técnicos nas
quatro categorias com inferência real do BERTimbau, permitindo escolher entre o
**modelo refinado (BERTimbau + adaptador LoRA)** e o **modelo original (BERTimbau sem
fine-tuning)**. O modelo original é inferência real, mas seu classificador foi
inicializado aleatoriamente; o desempenho baixo é esperado (ver tabela de resultados).

- **Iniciar (prepara o ambiente se necessário: venv, dependências, `node_modules` e build
  do frontend) e subir em `0.0.0.0:8000`:**
  ```bash
  ./start-web.sh
  ```
  Ajustes opcionais por ambiente: `HOST`, `PORT`, `MODEL_DIR`, `PYTHON`. O log e o PID
  ficam em `.web/web.log` e `.web/web.pid`.
- **Acessar:** `http://<host>:8000/` (ou `http://127.0.0.1:8000/` localmente).
- **Parar:** `./stop-web.sh` (idempotente).
- **Endpoints:** `GET /api/health`, `GET /api/model-info`,
  `POST /api/classify` (campo `model`: `"fine-tuned"` default ou `"base"`).

Detalhes da arquitetura e uso: [`docs/memorial-web-interface.md`](docs/memorial-web-interface.md)
e [`bertimbau-classificador-web/README.md`](bertimbau-classificador-web/README.md).

## Estrutura do repositório

```text
env-skill-fine-tuning-with-agents-1412/
├── README.md                     # este arquivo
├── start-web.sh, stop-web.sh     # sobe/derruba a interface web (0.0.0.0:8000)
├── docs/memorial.md              # especificação do estudo de caso
├── docs/memorial-web-interface.md # memorial da aplicação web
├── HANDOFF.md                    # estado e continuidade
├── STATUS.md                     # resumo do estado atual
├── AGENTS.md                     # regras e catálogo de agentes
├── .github/, .agents/            # skills e perfis dos agentes HPC
├── bertimbau-classificador-web/  # aplicação web (backend FastAPI, frontend Vue 3, testes)
└── hpc-finetuning-bert/          # projeto executável
    ├── README.md
    ├── RELATORIO_COMPARATIVO.md  # relatório consolidado comparativo
    ├── spack.yaml, spack.lock
    ├── requirements.txt
    ├── data/                     # train/validation/test.jsonl (800 registros)
    ├── src/                      # train.py, train_ddp.py, evaluate.py, predict.py
    ├── scripts/                  # generate_data.py, check_gpu.sh, prepare_environment.sh, run_training.sh
    ├── slurm/                    # finetuning_a2.slurm, finetuning_2gpu.slurm, evaluate_a2.slurm
    ├── tests/test_data.py
    ├── results/                  # métricas JSON, checkpoints e logs Slurm
    ├── models/                   # adaptadores LoRA treinados
    └── article/                  # artigo científico em LaTeX
        ├── main.tex, references.bib, sections/, figures/mermaid/
        └── main.pdf              # PDF compilado e versionado (11 páginas)
```

## Resultados, relatório e artigo

- Relatório consolidado com execuções, tabelas, matrizes de confusão e análise:
  [`hpc-finetuning-bert/RELATORIO_COMPARATIVO.md`](hpc-finetuning-bert/RELATORIO_COMPARATIVO.md)
- Artigo científico: [`hpc-finetuning-bert/article/main.pdf`](hpc-finetuning-bert/article/main.pdf)
  (fonte em `hpc-finetuning-bert/article/main.tex`)
- Métricas: `hpc-finetuning-bert/results/metrics.json` (1 GPU) e
  `metrics_ddp.json` (2 GPUs); logs `results/slurm-*.out`.

## Limitações

- O conjunto é sintético (listas de sujeitos, sintomas e modelos de frase); os
  números não estimam generalização em solicitações reais.
- Execução única por configuração e nó compartilhado: medições indicativas.
- No DDP o lote efetivo dobra (16) sem reescalar a taxa de aprendizado; a
  diferença de F1 de teste (1 exemplo em 120) não é estatisticamente conclusiva.
- `[AFILIAÇÃO A CONFIRMAR]` no artigo; figuras Mermaid não renderizadas por
  ausência de `mmdc` — o PDF usa figuras TikZ equivalentes.

## Licença

MIT — ver [`LICENSE`](LICENSE).
