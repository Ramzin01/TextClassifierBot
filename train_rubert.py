"""Fine-tune RuBERT-tiny2 on the project corpus and export a local ONNX model."""

import argparse
from pathlib import Path
import random
import shutil

import torch
from tokenizers import Tokenizer
from transformers import BertForSequenceClassification

from build_corpus import LABELS, build_corpus


SEED = 41
EPOCHS = 4
BATCH_SIZE = 32
LEARNING_RATE = 5e-5
EXAMPLES_PER_CLASS = 1200
MAX_TOKENS = 64


class OnnxClassifier(torch.nn.Module):
    def __init__(self, classifier):
        super().__init__()
        self.net = classifier

    def forward(self, ids, mask):
        return self.net(input_ids=ids, attention_mask=mask).logits


def train(base, output):
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    rng = random.Random(SEED)
    model = BertForSequenceClassification.from_pretrained(
        str(base), num_labels=len(LABELS), attn_implementation="eager", local_files_only=True
    )
    model.bert.embeddings.word_embeddings.requires_grad_(False)
    tokenizer_file = base / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_file))
    tokenizer.enable_truncation(max_length=MAX_TOKENS)
    classes = [[] for _ in LABELS]
    for text, label, weight in build_corpus():
        ids = tokenizer.encode(text.lower()).ids
        classes[label].append((ids, label, weight * (2 if len(ids) < 16 else 1)))
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=LEARNING_RATE)

    for epoch in range(EPOCHS):
        model.train()
        sample = [
            row for group in classes
            for row in rng.choices(group, weights=[weight for _, _, weight in group], k=EXAMPLES_PER_CLASS)
        ]
        rng.shuffle(sample)
        for start in range(0, len(sample), BATCH_SIZE):
            batch = sample[start:start + BATCH_SIZE]
            width = max(len(ids) for ids, _, _ in batch)
            inputs = torch.tensor([ids + [0] * (width - len(ids)) for ids, _, _ in batch])
            labels = torch.tensor([label for _, label, _ in batch])
            optimizer.zero_grad()
            loss = model(input_ids=inputs, attention_mask=(inputs != 0).long(), labels=labels).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        print(f"Эпоха {epoch + 1}/{EPOCHS}, loss последнего пакета {loss.item():.6f}", flush=True)
        optimizer.param_groups[0]["lr"] *= 0.8

    output.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        OnnxClassifier(model).eval(), (inputs, (inputs != 0).long()), str(output / "intent5.onnx"),
        input_names=["ids", "mask"], output_names=["logits"],
        dynamic_axes={"ids": {0: "batch", 1: "seq"}, "mask": {0: "batch", 1: "seq"}, "logits": {0: "batch"}},
        opset_version=17, dynamo=False,
    )
    shutil.copyfile(tokenizer_file, output / "intent_tokenizer.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    train(arguments.base, arguments.output)
