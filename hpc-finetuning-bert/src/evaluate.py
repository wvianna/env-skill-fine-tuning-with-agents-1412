"""Avalia o modelo BERTimbau original e o adaptado com LoRA no conjunto de teste."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from peft import PeftModel
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from train import LABELS, MODEL_NAME, NUM_LABELS, load_jsonl, set_seed

ROOT = Path(__file__).resolve().parent.parent


def predict(model, tokenizer, texts, batch_size=16, max_length=128):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    predictions = []
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            encoded = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(device)
            logits = model(**encoded).logits
            predictions.extend(torch.argmax(logits, dim=-1).cpu().tolist())
    return predictions


def compute_metrics(labels, predictions):
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, predictions, labels=list(LABELS), zero_division=0
    )
    report = classification_report(
        labels,
        predictions,
        labels=list(LABELS),
        target_names=[LABELS[i] for i in LABELS],
        output_dict=True,
        zero_division=0,
    )
    per_class = {
        LABELS[label]: {
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "support": int(support[index]),
        }
        for index, label in enumerate(LABELS)
    }
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        labels, predictions, average="macro", zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f1),
        "per_class": per_class,
        "classification_report": report,
        "confusion_matrix": {
            "labels": [LABELS[i] for i in LABELS],
            "matrix": confusion_matrix(
                labels, predictions, labels=list(LABELS)
            ).tolist(),
        },
    }


def load_base_model():
    return AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=NUM_LABELS
    )


def load_finetuned_model(model_dir):
    model_path = Path(model_dir)
    if not model_path.is_dir():
        raise FileNotFoundError(
            f"Adaptador não encontrado em {model_path}. Execute o treinamento antes."
        )
    base_model = load_base_model()
    model = PeftModel.from_pretrained(base_model, model_path)
    return model


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", default=str(ROOT / "models/bertimbau-lora"))
    parser.add_argument("--test-file", default=str(ROOT / "data/test.jsonl"))
    parser.add_argument("--output", default=str(ROOT / "results/metrics.json"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=128)
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(42)

    test_records = load_jsonl(args.test_file)
    texts = [record["text"] for record in test_records]
    labels = [record["label"] for record in test_records]

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    print("Avaliando modelo original (sem fine-tuning)...")
    base_model = load_base_model()
    base_predictions = predict(
        base_model, tokenizer, texts, args.batch_size, args.max_length
    )

    print("Avaliando modelo adaptado com LoRA...")
    finetuned_model = load_finetuned_model(args.model_dir)
    finetuned_predictions = predict(
        finetuned_model, tokenizer, texts, args.batch_size, args.max_length
    )

    result = {
        "model_name": MODEL_NAME,
        "adapter": str(args.model_dir),
        "test_file": str(args.test_file),
        "n_test": len(texts),
        "base_model_no_finetuning": compute_metrics(labels, base_predictions),
        "finetuned_lora": compute_metrics(labels, finetuned_predictions),
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(result, file, indent=2, ensure_ascii=False)

    for name in ("base_model_no_finetuning", "finetuned_lora"):
        metrics = result[name]
        print(
            f"{name}: accuracy={metrics['accuracy']:.4f} "
            f"macro_f1={metrics['macro_f1']:.4f}"
        )
    print(f"Métricas salvas em: {output_path}")


if __name__ == "__main__":
    main()
