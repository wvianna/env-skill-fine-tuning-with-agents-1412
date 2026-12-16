"""Fine-tuning do BERTimbau com LoRA para classificação de solicitações técnicas."""

import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
from peft import LoraConfig, TaskType, get_peft_model
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path(__file__).resolve().parent.parent
MODEL_NAME = "neuralmind/bert-base-portuguese-cased"
NUM_LABELS = 4
LABELS = {0: "HARDWARE", 1: "SOFTWARE", 2: "REDE", 3: "INFRAESTRUTURA"}


class TicketDataset(Dataset):
    def __init__(self, filename, tokenizer, max_length=128):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.data = load_jsonl(filename)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        item = self.data[index]
        encoding = self.tokenizer(
            item["text"], truncation=True, max_length=self.max_length
        )
        encoding["labels"] = item["label"]
        return encoding


def load_jsonl(filename):
    path = Path(filename)
    if not path.is_file():
        raise FileNotFoundError(f"Arquivo de dados não encontrado: {path}")
    records = []
    with open(path, "r", encoding="utf-8") as file:
        for number, line in enumerate(file, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{number}: JSON inválido ({exc})") from exc
            text = item.get("text")
            label = item.get("label")
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"{path}:{number}: campo 'text' ausente ou vazio")
            if not isinstance(label, int) or isinstance(label, bool) or label not in LABELS:
                raise ValueError(f"{path}:{number}: 'label' deve ser inteiro em 0..3")
            records.append({"text": text, "label": label})
    if not records:
        raise ValueError(f"Arquivo de dados vazio: {path}")
    return records


def compute_metrics(pred):
    logits = pred.predictions
    predictions = np.argmax(logits, axis=-1)
    labels = pred.label_ids
    return {
        "accuracy": accuracy_score(labels, predictions),
        "f1": f1_score(labels, predictions, average="macro", zero_division=0),
    }


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-file", default=str(ROOT / "data/train.jsonl"))
    parser.add_argument("--validation-file", default=str(ROOT / "data/validation.jsonl"))
    parser.add_argument("--output-dir", default=str(ROOT / "models/bertimbau-lora"))
    parser.add_argument(
        "--metrics-file", default=str(ROOT / "results/training_metrics.json")
    )
    parser.add_argument(
        "--checkpoint-dir", default=str(ROOT / "results/checkpoints")
    )
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("GPU CUDA não disponível.")

    set_seed(args.seed)
    print("GPU:", torch.cuda.get_device_name(0))
    print("torch:", torch.__version__, "| CUDA:", torch.version.cuda)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=NUM_LABELS
    )

    lora_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=8,
        lora_alpha=16,
        lora_dropout=0.1,
        target_modules=["query", "value"],
        modules_to_save=["classifier"],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    train_dataset = TicketDataset(args.train_file, tokenizer, args.max_length)
    validation_dataset = TicketDataset(args.validation_file, tokenizer, args.max_length)

    training_args = TrainingArguments(
        output_dir=args.checkpoint_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=0.01,
        logging_steps=5,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        report_to="none",
        fp16=False,
        seed=args.seed,
        ddp_find_unused_parameters=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
    )

    torch.cuda.reset_peak_memory_stats()
    train_result = trainer.train()
    validation_metrics = trainer.evaluate()
    max_gpu_memory_mib = torch.cuda.max_memory_allocated() / (1024 ** 2)

    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    metrics = {
        "model_name": MODEL_NAME,
        "seed": args.seed,
        "output_dir": str(args.output_dir),
        "trainable_parameters": sum(
            p.numel() for p in model.parameters() if p.requires_grad
        ),
        "total_parameters": sum(p.numel() for p in model.parameters()),
        "max_gpu_memory_mib": round(max_gpu_memory_mib, 2),
        "train": train_result.metrics,
        "validation": validation_metrics,
    }
    metrics_path = Path(args.metrics_file)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_path, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2, ensure_ascii=False, default=float)

    print("Fine-tuning concluído.")
    print(f"Adaptador salvo em: {args.output_dir}")
    print(f"Métricas salvas em: {metrics_path}")


if __name__ == "__main__":
    main()
