# Integração com o modelo

## Artefatos existentes

Adaptador LoRA PEFT em `../hpc-finetuning-bert/models/bertimbau-lora`:

- `adapter_config.json` — `peft_type: LORA`, `task_type: SEQ_CLS`, `r: 8`, `target_modules:
  [query, value]`, `modules_to_save: [classifier, classifier, score]`, base
  `neuralmind/bert-base-portuguese-cased`.
- `adapter_model.safetensors` — pesos do adaptador e do classificador.
- `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`, `vocab.txt`.

O modelo base fica no cache local do Hugging Face (`~/.cache/huggingface/hub`). O projeto não copia
pesos para dentro de `bertimbau-classificador-web/`.

## Mapeamento de classes

`adapter_config.json` não contém `id2label`/`label2id`. O mapeamento original do treinamento
(`hpc-finetuning-bert/src/train.py`) é preservado exatamente:

| Índice | Classe |
|---:|---|
| 0 | HARDWARE |
| 1 | SOFTWARE |
| 2 | REDE |
| 3 | INFRAESTRUTURA |

A ordem é fixa em `backend/app/classifier.py` (`CLASSES`). O modelo base é criado com
`num_labels=4`; isso evita confiar no default `LABEL_0..LABEL_3` do modelo base.

## Carregamento

```python
tokenizer = AutoTokenizer.from_pretrained(adapter_dir)
base = AutoModelForSequenceClassification.from_pretrained(
    base_model_name, num_labels=4, local_files_only=True
)
model = PeftModel.from_pretrained(base, adapter_dir)
model.to(device).eval()
```

- `device = cuda` se disponível, senão `cpu`.
- `load()` verifica `model.config.num_labels == 4`.
- Dois modelos são carregados no `lifespan`: `fine-tuned` (base + adaptador LoRA) e `base`
  (`AutoModelForSequenceClassification.from_pretrained(base, num_labels=4, local_files_only=True)`
  sem adaptador). Ambos compartilham o tokenizer do diretório do adaptador e o mesmo
  `max_length`, e usam o mapeamento posicional `CLASSES`. Falha em um modelo é registrada no log e
  deixa apenas aquele modelo indisponível (`503` nas requisições para ele).
- Carregado uma única vez no `lifespan` do FastAPI; nunca por requisição.
- Defaults offline (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`) definidos em `config.py` e
  sobrescrevíveis pelo ambiente.

## Inferência

Pré-processamento igual ao treinamento: `truncation=True`, `max_length=128`, uma solicitação por
vez. Em `torch.inference_mode()`:

1. Tokenização e movimentação para o device.
2. Forward pass → logits da classe de sequência.
3. `softmax` → probabilidades das 4 classes.
4. `argmax` → `predicted_class`; `confidence` é a probabilidade dessa classe.
5. `inference_time_ms` mede o tempo real (ms) de tokenização + forward + softmax com
   `time.perf_counter()`.

As probabilidades somam 1 (tolerância de ponto flutuante) e `predicted_class` é sempre o argmax.
Probabilidade prevista não é acurácia do modelo.

## Validação de compatibilidade e erros

- Saída com número de classes diferente de 4 → erro de inferência (`500`).
- Diretório do adaptador inexistente ou corrompido → falha registrada no log no startup e
  `503` nas chamadas de classificação.
- Pesos do modelo treinado nunca são modificados.
