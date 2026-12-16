# STATUS — estudo de caso fine-tuning BERTimbau/LoRA (Escola de Sagres)

## Concluído

- Projeto `hpc-finetuning-bert/` criado conforme `docs/memorial.md`.
- Dados sintéticos ampliados: 800 registros (200/classe), 70/15/15
  estratificado (560/120/120), `seed=42`; testes locais OK.
- Ambiente Spack concretizado e instalado (`python@3.11.9`, CUDA externo
  `12.4.1`, `spack.lock` na raiz do projeto).
- `.venv` com `requirements.txt` instalado (torch 2.3.1+cu121, transformers
  4.42.4, peft 0.11.1, accelerate 0.31.0, scikit-learn 1.5.1, numpy 1.26.4).
- Modelo `neuralmind/bert-base-portuguese-cased` pré-cacheado no login
  (`~/.cache/huggingface`, 1,4 GB).
- Treinamento 1 GPU (800 registros, 15 épocas): job 27761, `COMPLETED`, 53 s de
  elapsed, `train_runtime=47,42 s`, throughput 177,13 amostras/s, memória pico
  526,23 MiB, `eval_f1=0,9917`.
- Treinamento 2 GPUs DDP: job 27762, `COMPLETED`, 38 s de elapsed,
  `train_runtime=25,16 s` (ganho 1,885×), throughput 333,92 amostras/s, memória
  pico 835,88 MiB/GPU, `eval_f1=1,0000`.
- Avaliação no teste (120 exemplos): job 27763, `COMPLETED`.
  `results/metrics.json`: original acurácia 0,2000 / F1 macro 0,1155; LoRA
  1 GPU acurácia 0,9917 / F1 macro 0,9917. `results/metrics_ddp.json`: LoRA
  2 GPUs acurácia 0,9833 / F1 macro 0,9833.
- `RELATORIO_COMPARATIVO.md` consolidado (inclui piloto 240 registros/5 épocas).
- Artigo científico em LaTeX: `article/main.pdf` (11 páginas, compilado sem
  erros nem warnings, versionado no git) com matrizes de confusão, curva de F1
  por época e gráficos de tempo/vazão/memória.

## Pendente

- `[AFILIAÇÃO A CONFIRMAR]` no artigo.
- Figuras Mermaid `.mmd` não renderizadas (`mmdc` ausente; versões TikZ no PDF).
- Opcional: repetições com múltiplas sementes, ajuste de hiperparâmetros do
  DDP (lote efetivo dobrado) e amostragem contínua de `nvidia-smi`.

## Problemas conhecidos

- O nó GPU não tem acesso à internet: jobs exportam `HF_HUB_OFFLINE=1` e
  `TRANSFORMERS_OFFLINE=1` e usam o cache do login. Job 27753 foi cancelado
  antes dessa correção.
- `nvidia-smi` não funciona no nó de login `mgt1` (esperado, sem GPU).
- Conjunto sintético não permite concluir generalização.
