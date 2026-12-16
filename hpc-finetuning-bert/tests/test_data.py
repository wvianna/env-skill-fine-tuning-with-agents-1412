"""Verificações do conjunto de dados e do gerador (somente biblioteca padrão)."""

import json
import sys
import unittest
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import generate_data  # noqa: E402

LABELS = {0, 1, 2, 3}


def read_jsonl(path):
    with open(path, encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


class DataSplitTest(unittest.TestCase):
    def test_split_files_shape_and_stratification(self):
        expected = {"train": (560, 140), "validation": (120, 30), "test": (120, 30)}
        texts_by_split = {}
        for name, (total, per_class) in expected.items():
            records = read_jsonl(PROJECT_ROOT / "data" / f"{name}.jsonl")
            self.assertEqual(len(records), total, name)
            counts = Counter(record["label"] for record in records)
            self.assertEqual(set(counts), LABELS, name)
            self.assertTrue(all(value == per_class for value in counts.values()), counts)
            for record in records:
                self.assertIsInstance(record["text"], str)
                self.assertTrue(record["text"].strip(), name)
            texts_by_split[name] = {record["text"] for record in records}

        all_texts = set().union(*texts_by_split.values())
        self.assertEqual(len(all_texts), 800, "textos duplicados entre splits")

    def test_generator_reproduces_data_files(self):
        train, validation, test = generate_data.stratified_split(
            generate_data.build_dataset(), seed=42
        )
        for name, expected in (
            ("train", train),
            ("validation", validation),
            ("test", test),
        ):
            self.assertEqual(
                read_jsonl(PROJECT_ROOT / "data" / f"{name}.jsonl"), expected, name
            )


if __name__ == "__main__":
    unittest.main()
