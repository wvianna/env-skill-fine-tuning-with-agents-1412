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
| 27754 | `finetuning_a2.slurm` | COMPLETED | 12 s | `train_runtime=5,356 s`, `eval_f1=0,8155`, 297.988 params treináveis |
| 27755 | `finetuning_2gpu.slurm` | COMPLETED | 13 s | `train_runtime=3,320 s`, `eval_f1=0,7389`, DDP 2 processos |
| 27756 | `evaluate_a2.slurm` | COMPLETED | 11 s | `results/metrics.json`: original acc 0,2778 / F1 macro 0,2260; LoRA acc 0,6944 / F1 macro 0,6832 |

Inferência (`src/predict.py`) com os 4 exemplos do memorial: todas as classes
corretas.

## Decisões e hipóteses

- `HIPÓTESE:` dataset sintético de 240 registros (60/classe, seed 42).
- `HIPÓTESE:` `src/train_ddp.py` incluído (citado na seção 13, ausente da árvore).
- `HIPÓTESE:` `--mem=32G`, `--cpus-per-task=8`, `--time=00:30:00`, nó
  `pedro-alvares-cabral`.
- `spack.yaml` com `python@3.11.9` + CUDA externo `12.4.1`; `spack.lock` gerado.
- `.venv` criado com Python do Spack (`python@3.11.9`) e `requirements.txt`.
- `HF_HUB_OFFLINE=1` e `TRANSFORMERS_OFFLINE=1` nos jobs (nó sem internet; modelo
  pré-cacheado no login).
- `slurm/evaluate_a2.slurm` adicionado para rodar a avaliação no nó GPU.
- Critério de seleção de melhor modelo por `f1` na validação; `fp16=False`.

## Validações executadas

- `tests/test_data.py` (unittest, LOCAL): 2 testes OK.
- `validate-sbatch.sh`: APROVADO COM RESSALVAS (GRES não verificável estaticamente).
- `bash -n` e `py_compile`: OK.
- Jobs 27754/27755/27756 `COMPLETED` com exit 0:0 (`sacct`).
- Métricas em `results/metrics.json`, `results/training_metrics.json`,
  `results/training_metrics_ddp.json`; adaptadores em `models/bertimbau-lora` e
  `models/bertimbau-lora-ddp`.

## Pendências / riscos residuais

- Dataset sintético pequeno: F1 de validação ≠ F1 de teste (0,82 vs 0,68).
- No DDP o batch efetivo dobrou (16) com o mesmo learning rate e menos passos;
  F1 menor que 1 GPU — ajuste de hiperparâmetro não foi feito.
- Medições em nó compartilhado são indicativas; sem amostragem contínua de
  `nvidia-smi` durante o treino (apenas snapshot antes).

## Próxima ação

Nenhuma etapa obrigatória pendente. Opcional: revisão técnica do diff
(`70-revisor-seguranca`) e ajuste de hiperparâmetros do experimento DDP.
