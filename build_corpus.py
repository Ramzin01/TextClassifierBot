"""Assemble the normalized training corpus used for RuBERT-tiny2."""

from collections import Counter
from pathlib import Path
import json

from complaint_context import read_pairs
from dataset import build_dataset
from reference_intents import normalize_example


ROOT = Path(__file__).resolve().parent
LABELS = ("Жалоба", "Благодарность", "Предложение", "Вопрос", "Другое")
EXPECTED_COUNTS = dict(zip(LABELS, (3639, 829, 2177, 840, 1248), strict=True))


def build_corpus():
    rows = {}

    def add(text, label, weight=1):
        rows[normalize_example(text)] = (text, LABELS.index(label), weight)

    for text, label, _ in build_dataset():
        add(text, label)
    for row in json.loads((ROOT / "intent_examples.json").read_text(encoding="utf-8")):
        add(row["text"], row["label"])
    for _, complaint, text in read_pairs(ROOT / "complaint_pairs.txt"):
        add(text, "Жалоба" if complaint else "Другое", 3)
    for line in (ROOT / "evidence" / "training_supplement.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        add(row["text"], row["label"], row["weight"])
    counts = Counter(LABELS[label] for _, label, _ in rows.values())
    if counts != EXPECTED_COUNTS:
        raise ValueError(f"Training corpus changed: {dict(counts)}")
    return list(rows.values())


if __name__ == "__main__":
    corpus = build_corpus()
    print(len(corpus), dict(Counter(LABELS[label] for _, label, _ in corpus)))
