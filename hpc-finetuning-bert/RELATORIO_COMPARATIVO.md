# Relatório consolidado comparativo — fine-tuning do BERTimbau com LoRA

Data da execução: 2026-12-16. Cluster Escola de Sagres (nó GPU
`pedro-alvares-cabral`, 2 × NVIDIA A2 de 15.356 MiB, driver 550.54.14).
Ambiente: Spack 0.23.1 (`python@3.11.9`, CUDA externo `12.4.1`), `.venv` com
PyTorch 2.3.1+cu121, Transformers 4.42.4, PEFT 0.11.1, scikit-learn 1.5.1.

## 1. Objetivo e configuração

Classificador de solicitações técnicas em português em 4 classes (`HARDWARE`,
`SOFTWARE`, `REDE`, `INFRAESTRUTURA`), obtido por fine-tuning do
`neuralmind/bert-base-portuguese-cased` com LoRA.

- Dataset sintético gerado por `scripts/generate_data.py` (`seed=42`):
  800 registros, 200 por classe, divisão estratificada 70/15/15
  (560 treino, 120 validação, 120 teste; 140/30/30 por classe).
- LoRA: `r=8`, `alpha=16`, `dropout=0.1`, módulos-alvo `query` e `value`,
  `modules_to_save=["classifier"]`. Parâmetros treináveis: 297.988 de
  109.224.200 (0,2728%).
- Treinamento: 15 épocas, `batch_size=8` por dispositivo, `lr=2e-4`,
  `weight_decay=0.01`, `max_length=128`, `fp16=False`, `seed=42`, seleção do
  melhor checkpoint por F1 macro na validação.

## 2. Execuções no Slurm

| Experimento | Job | GPUs | Nó | Partição | Estado | Elapsed |
|---|---:|---:|---|---|---|---:|
| Piloto 1 GPU (240 amostras, 5 épocas) | 27754 | 1 | `pedro-alvares-cabral` | `gpu` | COMPLETED | 12 s |
| Piloto 2 GPUs (240 amostras, 5 épocas) | 27755 | 2 | `pedro-alvares-cabral` | `gpu` | COMPLETED | 13 s |
| Treino final 1 GPU (800 amostras, 15 épocas) | 27761 | 1 | `pedro-alvares-cabral` | `gpu` | COMPLETED | 53 s |
| Treino final 2 GPUs (800 amostras, 15 épocas) | 27762 | 2 | `pedro-alvares-cabral` | `gpu` | COMPLETED | 38 s |
| Avaliação final (base, 1 GPU, 2 GPUs) | 27763 | 1 | `pedro-alvares-cabral` | `gpu` | COMPLETED | 11 s |

Todos os jobs usaram `cpus-per-task=8`, `mem=32G`, `nodes=1`, `ntasks=1`.

O nó GPU não tem acesso à internet. Por isso, o modelo
`neuralmind/bert-base-portuguese-cased` foi pré-cacheado no nó de login (onde há
rede) e todos os jobs exportam `HF_HUB_OFFLINE=1` e `TRANSFORMERS_OFFLINE=1`
antes de chamar o Python. Com isso, o Transformers usa apenas
`~/.cache/huggingface` e não tenta baixar tokenizer, config ou pesos. O job
27753 (piloto inicial) foi cancelado justamente porque, sem essas variáveis,
o nó de cálculo ficava em novas tentativas de conexão com `huggingface.co`.
Nenhum outro recurso dos jobs depende de rede: `.venv`, dados e adaptadores
ficam no diretório do projeto no `$HOME` compartilhado.

## 3. Desempenho computacional

| Métrica | 1 GPU (job 27761) | 2 GPUs DDP (job 27762) | Razão 2/1 |
|---|---:|---:|---:|
| Tempo de treino (`train_runtime`) | 47,42 s | 25,16 s | 0,531× (ganho 1,885×) |
| Throughput (amostras/s) | 177,13 | 333,92 | 1,885× |
| Passos/s | 22,14 | 20,87 | 0,943× |
| Memória de pico por GPU (alocada) | 526,23 MiB | 835,88 MiB | 1,588× |
| `train_loss` final | 0,1625 | 0,2603 | — |
| Validação: acurácia | 0,9917 | 1,0000 | — |
| Validação: F1 macro | 0,9917 | 1,0000 | — |

Leitura: o DDP com 2 GPUs reduz o tempo de treino em ~47% (ganho de 1,89×), próximo
do limite linear de 2×. O batch efetivo dobra (16), o que explica a leve queda de
passos/s e o maior consumo de memória por processo. O ganho observado vale para
este conjunto pequeno e nó compartilhado; não é uma medição de escalabilidade geral.

### 3.1 Comparação piloto (240 amostras, 5 épocas) × final (800 amostras, 15 épocas)

| Configuração | Amostras | Épocas | `train_runtime` | Throughput | Val. F1 macro |
|---|---:|---:|---:|---:|---:|
| 1 GPU piloto (27754) | 240 | 5 | 5,36 s | 156,83 | 0,8155 |
| 2 GPUs piloto (27755) | 240 | 5 | 3,32 s | 253,02 | 0,7389 |
| 1 GPU final (27761) | 800 | 15 | 47,42 s | 177,13 | 0,9917 |
| 2 GPUs final (27762) | 800 | 15 | 25,16 s | 333,92 | 1,0000 |

O piloto 1 GPU apresentou F1 de teste 0,6832 no conjunto de 36 exemplos
(240 amostras); o experimento final com 120 exemplos de teste subiu para 0,9917
(1 GPU) e 0,9833 (2 GPUs).

## 4. Avaliação no conjunto de teste (120 amostras, 30/classe)

Arquivo: `results/metrics.json` (adaptador 1 GPU) e `results/metrics_ddp.json`
(adaptador 2 GPUs). O modelo original foi avaliado com cabeça de classificação
inicializada e `seed=42` (mesmos valores nos dois arquivos).

| Modelo | Acurácia | Precisão macro | Recall macro | F1 macro |
|---|---:|---:|---:|---:|
| BERTimbau original (sem fine-tuning) | 0,2000 | 0,1028 | 0,2000 | 0,1155 |
| BERTimbau + LoRA (1 GPU) | 0,9917 | 0,9919 | 0,9917 | 0,9917 |
| BERTimbau + LoRA (2 GPUs, DDP) | 0,9833 | 0,9844 | 0,9833 | 0,9833 |

### 4.1 F1 por classe

| Classe | Original | LoRA 1 GPU | LoRA 2 GPUs |
|---|---:|---:|---:|
| HARDWARE | 0,0000 | 1,0000 | 1,0000 |
| SOFTWARE | 0,3667 | 0,9836 | 0,9677 |
| REDE | 0,0952 | 0,9831 | 0,9655 |
| INFRAESTRUTURA | 0,0000 | 1,0000 | 1,0000 |

### 4.2 Matrizes de confusão (linhas = real, colunas = previsto)

Ordem: HARDWARE, SOFTWARE, REDE, INFRAESTRUTURA.

Original (sem fine-tuning):

```text
[[ 0, 20,  8,  2],
 [ 0, 22,  0,  8],
 [ 2, 20,  2,  6],
 [ 0, 28,  2,  0]]
```

LoRA 1 GPU (2 erros em 120):

```text
[[30,  0,  0,  0],
 [ 0, 30,  0,  0],
 [ 0,  1, 29,  0],
 [ 0,  0,  0, 30]]
```

LoRA 2 GPUs (2 erros em 120):

```text
[[30,  0,  0,  0],
 [ 0, 30,  0,  0],
 [ 0,  2, 28,  0],
 [ 0,  0,  0, 30]]
```

## 5. Análise consolidada

1. **Eficácia do fine-tuning:** o adaptador LoRA elevou o F1 macro de 0,1155
   (cabeça aleatória, próximo do acaso) para 0,9917 (1 GPU) e 0,9833 (2 GPUs),
   com apenas 0,2728% dos parâmetros treináveis.
2. **Comparação 1 × 2 GPUs:** o DDP trouxe ganho de tempo de 1,885×, mas F1 de
   validação/teste ligeiramente distinto (validação 1,0 vs 0,9917; teste 0,9833
   vs 0,9917). As diferenças vêm do batch efetivo dobrado (16), número menor de
   passos de otimização e variabilidade estatística de 120 exemplos.
3. **Erros residuais:** todas as confusões ocorreram entre `REDE` e `SOFTWARE`
   (1 erro em 1 GPU e 2 em 2 GPUs); `HARDWARE` e `INFRAESTRUTURA` tiveram F1 1,0.
4. **Custo de memória:** o treinamento usa < 1 GiB por GPU em ambos os modos
   (526 MiB em 1 GPU; 836 MiB por processo em 2 GPUs), muito abaixo dos 15 GiB
   da A2; o custo do DDP está mais no overhead de comunicação/estado.
5. **Limitações:** o conjunto é sintético, gerado por templates e listas de
   vocabulário; o desempenho não estima generalização para solicitações reais.
   As medições foram feitas em nó compartilhado, com uma execução por
   configuração e sem amostragem contínua de `nvidia-smi`.

## 6. Reprodutibilidade e artefatos

| Artefato | Caminho |
|---|---|
| Dados | `data/{train,validation,test}.jsonl` (seed 42) |
| Ambiente Spack | `spack.yaml`, `spack.lock` |
| Dependências Python | `requirements.txt` (fixadas) |
| Treino | `src/train.py` (`--epochs 15`), `src/train_ddp.py` |
| Jobs | `slurm/finetuning_a2.slurm`, `slurm/finetuning_2gpu.slurm`, `slurm/evaluate_a2.slurm` |
| Métricas de treino | `results/training_metrics.json`, `results/training_metrics_ddp.json` |
| Métricas de avaliação | `results/metrics.json`, `results/metrics_ddp.json` |
| Adaptadores | `models/bertimbau-lora/`, `models/bertimbau-lora-ddp/` |
| Logs | `results/slurm-*.out`, `results/slurm-*.err` |

## 7. Conclusão do relatório

O fluxo completo (Spack → Slurm → PyTorch/Transformers/PEFT → avaliação) foi
executado com sucesso em 1 e 2 GPUs NVIDIA A2. O LoRA adaptou o BERTimbau com
ganho expressivo de F1; o DDP com 2 GPUs foi 1,885× mais rápido no treino com
custo de memória ainda abaixo de 1 GiB por GPU. Os números valem como
demonstração didática e não como evidência de desempenho em produção.
