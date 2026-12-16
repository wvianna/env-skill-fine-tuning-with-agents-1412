"""Classifica solicitações técnicas usando o adaptador LoRA treinado."""

import argparse
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer

from evaluate import load_finetuned_model
from train import LABELS

ROOT = Path(__file__).resolve().parent.parent


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", default=str(ROOT / "models/bertimbau-lora"))
    parser.add_argument(
        "text",
        nargs="*",
        help="Textos a classificar; se omitido, lê uma linha por solicitação da entrada padrão.",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=128)
    return parser.parse_args()


def main():
    args = parse_args()
    texts = args.text
    if not texts:
        if sys.stdin.isatty():
            raise SystemExit("Informe o texto por argumento ou pela entrada padrão.")
        texts = [line.strip() for line in sys.stdin if line.strip()]
    if not texts:
        raise SystemExit("Nenhum texto informado.")

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model = load_finetuned_model(args.model_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    with torch.no_grad():
        for start in range(0, len(texts), args.batch_size):
            batch = texts[start:start + args.batch_size]
            encoded = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=args.max_length,
                return_tensors="pt",
            ).to(device)
            probabilities = torch.softmax(model(**encoded).logits, dim=-1)
            confidences, indices = torch.max(probabilities, dim=-1)
            for text, index, confidence in zip(
                batch, indices.cpu().tolist(), confidences.cpu().tolist()
            ):
                print(f"{LABELS[index]}\t{confidence:.4f}\t{text}")


if __name__ == "__main__":
    main()
