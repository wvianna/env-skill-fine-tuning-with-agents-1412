# HANDOFF — estudo de caso fine-tuning BERTimbau/LoRA (Escola de Sagres)

## Objetivo

Implementar e executar o estudo de caso em `docs/memorial.md`: classificador de
solicitações técnicas (`HARDWARE`, `SOFTWARE`, `REDE`, `INFRAESTRUTURA`) com
fine-tuning do BERTimbau via LoRA, ambiente Spack e Slurm (1 e 2 GPUs NVIDIA A2).

## Estado atual

`CONCLUÍDO` para o fluxo do memorial: ambiente instalado, treinamento 1 GPU e
2 GPUs executados, avaliação e inferência realizadas no cluster.

## Execuções realizadas (2026-12-16)

| Job | Script | Estado | Elapsed | Resultado |
|---|---|---|---:|---|
| 27753 | `finetuning_a2.slurm` | CANCELLED | 1:10 | cancelado: retries de rede (nó sem internet) |
| 27754 | `finetuning_a2.slurm` | COMPLETED | 12 s | piloto 240 reg./5 ép.: `train_runtime=5,356 s`, `eval_f1=0,8155` |
| 27755 | `finetuning_2gpu.slurm` | COMPLETED | 13 s | piloto DDP: `train_runtime=3,320 s`, `eval_f1=0,7389` |
| 27756 | `evaluate_a2.slurm` | COMPLETED | 11 s | piloto: original F1 0,2260; LoRA F1 0,6832 |
| 27757 | `finetuning_a2.slurm` | COMPLETED | 54 s | 800 reg./15 ép., 1 GPU: `train_runtime=47,10 s`, `eval_f1=0,9917` |
| 27758 | `finetuning_2gpu.slurm` | COMPLETED | 38 s | 800 reg./15 ép., 2 GPUs: `train_runtime=24,88 s`, `eval_f1=1,0000` |
| 27759 | `evaluate_a2.slurm` | COMPLETED | 12 s | primeira avaliação do experimento final |
| 27760 | `evaluate_a2.slurm` | COMPLETED | 12 s | avaliação com `set_seed(42)` (base determinística) |
| 27761 | `finetuning_a2.slurm` | COMPLETED | 53 s | 1 GPU: `train_runtime=47,42 s`, 177,13 amostras/s, 526,23 MiB, `eval_f1=0,9917` |
| 27762 | `finetuning_2gpu.slurm` | COMPLETED | 38 s | 2 GPUs: `train_runtime=25,16 s` (1,885×), 333,92 amostras/s, 835,88 MiB/GPU, `eval_f1=1,0000` |
| 27763 | `evaluate_a2.slurm` | COMPLETED | 11 s | teste (120): original F1 0,1155; LoRA 1 GPU 0,9917; LoRA 2 GPUs 0,9833 |

Os jobs 27761/27762 foram reexecuções para registrar a memória de pico por GPU
adicionada em `src/train.py`; os adaptadores finais são os desses jobs.
Inferência (`src/predict.py`) com os 4 exemplos do memorial: classes corretas
(verificado na versão anterior ao experimento ampliado).

## Decisões e hipóteses

- Dataset sintético ampliado para 800 registros (200/classe, seed 42), gerado
  por `scripts/generate_data.py`; divisão 560/120/120.
- `src/train.py` com `--epochs 15` por padrão.
- `evaluate.py` usa `set_seed(42)` para reprodutibilidade do modelo original.
- `HIPÓTESE:` `src/train_ddp.py` incluído (citado na seção 13, ausente da árvore).
- `HIPÓTESE:` `--mem=32G`, `--cpus-per-task=8`, `--time=00:30:00`, nó
  `pedro-alvares-cabral`.
- `spack.yaml` com `python@3.11.9` + CUDA externo `12.4.1`; `spack.lock` gerado.
- `.venv` criado com Python do Spack (`python@3.11.9`) e `requirements.txt`.
- `HF_HUB_OFFLINE=1` e `TRANSFORMERS_OFFLINE=1` nos jobs (nó GPU sem internet;
  modelo pré-cacheado no login em `~/.cache/huggingface`).
- `slurm/evaluate_a2.slurm` adicionado; avalia também o adaptador DDP.
- Critério de seleção de melhor modelo por `f1` na validação; `fp16=False`.
- Relatório consolidado em `hpc-finetuning-bert/RELATORIO_COMPARATIVO.md`.
- Artigo em `hpc-finetuning-bert/article/` (LaTeX; figuras TikZ; BibTeX
  clássico; `article/main.pdf` versionado no git, 11 páginas, com matrizes de
  confusão, curva de F1 e custo/ganho de memória).

## Validações executadas

- `tests/test_data.py` (unittest, LOCAL): 2 testes OK (800 registros).
- `validate-sbatch.sh`: APROVADO COM RESSALVAS (GRES não verificável estaticamente).
- `bash -n` e `py_compile`: OK.
- Jobs 27757–27763 `COMPLETED` com exit 0:0 (`sacct`).
- Métricas em `results/metrics.json`, `results/metrics_ddp.json`,
  `results/training_metrics.json`, `results/training_metrics_ddp.json`;
  adaptadores em `models/bertimbau-lora` e `models/bertimbau-lora-ddp`.
- Compilação do artigo: `pdflatex` + `bibtex` sem erros, sem warnings e sem
  overfull; 9 referências citadas e resolvidas.

## Pendências / riscos residuais

- Dataset sintético: F1 de teste não estima generalização.
- Execução única por configuração (uma semente); sem repetições/intervalos.
- No DDP o batch efetivo dobrou (16) e o learning rate não foi reescalado;
  F1 de teste 0,9833 vs 0,9917 (diferença de 1 exemplo).
- Medições em nó compartilhado são indicativas; sem amostragem contínua de
  `nvidia-smi` durante o treino.
- `[AFILIAÇÃO A CONFIRMAR]` no artigo; Mermaid `.mmd` não renderizado (`mmdc`
  ausente — PDF usa figuras TikZ equivalentes).

## Próxima ação

Nenhuma etapa obrigatória pendente. Opcional: repetições com múltiplas
sementes, ajuste de hiperparâmetros do DDP e revisão técnica final
(`70-revisor-seguranca`).
