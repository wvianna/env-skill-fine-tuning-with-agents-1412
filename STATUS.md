# STATUS — estudo de caso fine-tuning BERTimbau/LoRA (Escola de Sagres)

## Concluído

- Projeto `hpc-finetuning-bert/` criado conforme `docs/memorial.md`.
- Dados sintéticos: 240 registros, 70/15/15 estratificado, testes locais OK.
- Ambiente Spack concretizado e instalado (`python@3.11.9`, CUDA externo
  `12.4.1`, `spack.lock` na raiz do projeto).
- `.venv` com `requirements.txt` instalado (torch 2.3.1+cu121, transformers
  4.42.4, peft 0.11.1, accelerate 0.31.0, scikit-learn 1.5.1, numpy 1.26.4).
- Modelo `neuralmind/bert-base-portuguese-cased` pré-cacheado no login.
- Treinamento 1 GPU: job 27754, `COMPLETED`, 12 s de elapsed, 5,36 s de
  `train_runtime`, `eval_f1=0,8155`; adaptador em `models/bertimbau-lora`.
- Treinamento 2 GPUs (DDP): job 27755, `COMPLETED`, 13 s de elapsed, 3,32 s de
  `train_runtime`, `eval_f1=0,7389`; adaptador em `models/bertimbau-lora-ddp`.
- Avaliação no teste: job 27756, `COMPLETED`; `results/metrics.json`:
  original acurácia 0,2778 / F1 macro 0,2260; LoRA acurácia 0,6944 / F1 macro
  0,6832.
- `src/predict.py` verificado com os 4 exemplos do memorial (classes corretas).

## Pendente

- Nenhuma etapa obrigatória do memorial pendente.
- Opcional: medições por época, `nvidia-smi` amostrado durante treino, e
  ajuste de hiperparâmetros para o experimento 2 GPUs (batch efetivo dobrado).

## Problemas conhecidos

- Job 27753 foi cancelado: o nó de cálculo não tem internet e o Transformers
  ficava em retries contra huggingface.co. Corrigido com `HF_HUB_OFFLINE=1` e
  `TRANSFORMERS_OFFLINE=1` nos jobs.
- `nvidia-smi` não funciona no nó de login `mgt1` (esperado, sem GPU).
- Conjunto sintético pequeno não permite concluir generalização.
