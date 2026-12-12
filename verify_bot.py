"""Run the Telegram handler locally and write the coursework evaluation."""

import argparse
import asyncio
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import context5
from build_corpus import LABELS, build_corpus
from classifier import reference_intents
from evaluate_classifier import CASES
from main import MAX_TELEGRAM_TEXT_LENGTH, handle_message
from reference_intents import normalize_example


ROOT = Path(__file__).resolve().parent
EVIDENCE = ROOT / "evidence"


async def reply(text):
    results = []

    async def reply_text(message, **options):
        results.append((message, options))

    message = SimpleNamespace(text=text, reply_text=reply_text)
    await handle_message(SimpleNamespace(message=message), None)
    if not results:
        raise AssertionError("The handler did not reply")
    for message, _ in results:
        assert 0 < len(message.encode("utf-16-le")) // 2 <= MAX_TELEGRAM_TEXT_LENGTH
    return results


async def predict(text):
    [(message, _)] = await reply(text)
    label = message.rsplit("Категория: ", 1)[1]
    assert label in LABELS
    return label


def write_csv(path, header, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file, delimiter=";")
        writer.writerow(header)
        writer.writerows(rows)


async def check(output):
    assert context5.load() is not None, "RuBERT did not load"
    output.mkdir(parents=True, exist_ok=True)
    statuses = await reply("Клинеры пришли позже согласованного времени.")
    assert statuses[-1][0].endswith("Категория: Жалоба")

    short = "Спасибо за помощь!"
    assert (await reply(short))[0][0] == f"Текст: {short}\nКатегория: Благодарность"
    limit_cases = [("Кириллица", "я" * 4096), ("Эмодзи", "🙂" * 2048)]
    lengths = []
    for name, text in limit_cases:
        [(message, options)] = await reply(text)
        assert message.startswith("Категория: ") and options.get("do_quote") is True
        lengths.append([name, len(text), len(text.encode("utf-16-le")) // 2, len(message)])

    corpus_keys = {normalize_example(text) for text, _, _ in build_corpus()}
    raw_rows = [(label, text) for label, phrases in CASES.items() for text in phrases]
    unique = {}
    for expected, text in raw_rows:
        old_label, _ = unique.setdefault(normalize_example(text), (expected, text))
        assert old_label == expected, text
    template_results = []
    for expected, text in unique.values():
        from_reference = reference_intents.known_label(text) is not None
        template_results.append([text, expected, await predict(text), int(from_reference)])
    write_csv(output / "template_unique.csv", ("Текст", "Ожидалось", "Получено", "Совпало со справочником"), template_results)

    fresh_rows = []
    for line in (EVIDENCE / "fresh_cases.txt").read_text(encoding="utf-8").splitlines():
        for expected, text in zip(LABELS, line.split("|"), strict=True):
            fresh_rows.append((text, expected))
    fresh_keys = [normalize_example(text) for text, _ in fresh_rows]
    assert len(fresh_keys) == len(set(fresh_keys)) == 100
    assert not (set(fresh_keys) & corpus_keys)
    assert not any(reference_intents.known_label(text) for text, _ in fresh_rows)
    fresh = [[text, expected, await predict(text)] for text, expected in fresh_rows]
    matrix = Counter((expected, predicted) for _, expected, predicted in fresh)
    write_csv(output / "fresh_results.csv", ("Текст", "Ожидалось", "Получено"), fresh)
    write_csv(output / "fresh_confusion.csv", ("Ожидалось / Получено", *LABELS),
              ([expected, *(matrix[expected, label] for label in LABELS)] for expected in LABELS))

    with (EVIDENCE / "ablation_cases.csv").open(encoding="utf-8-sig", newline="") as file:
        archived = list(csv.DictReader(file, delimiter=";"))
    assert len(archived) == 50 and sum(row["Ожидалось"] != row["Исторический ответ"] for row in archived) == 12
    ablation = []
    for row in archived:
        text = row["Текст"]
        expected = row["Ожидалось"]
        previous = row["Исторический ответ"]
        with patch.object(context5, "predict", return_value=(None, 0.0)):
            rules = await predict(text)
        full = await predict(text)
        if previous == expected:
            source = "Исторически верно"
        elif rules == expected:
            source = "Справочник" if reference_intents.known_label(text) == expected else "Правила"
        elif full == expected:
            source = "RuBERT"
        else:
            source = "Ошибка сохранилась"
        ablation.append([text, expected, previous, rules, full, source])
    write_csv(output / "ablation_results.csv", ("Текст", "Ожидалось", "Исторический ответ",
              "Те же правила без RuBERT", "С RuBERT", "Источник исправления"), ablation)

    files = ("main.py", "classifier.py", "context5.py", "message_intent.py", "intent_examples.json",
             "complaint_context.py", "complaint_examples.py", "context_examples.py", "dataset.py",
             "complaint_pairs.txt", "question_intent.py", "reference_intents.py", "intent5.onnx", "intent_tokenizer.json")
    hashes = {name: sha256((ROOT / name).read_bytes()).hexdigest() for name in files}
    results = {
        "version": sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest(),
        "sha256": hashes,
        "raw_templates": len(raw_rows),
        "unique_templates": len(unique),
        "template_groups": {
            name: [sum(a == b and hit == flag for _, a, b, hit in template_results),
                   sum(hit == flag for *_, hit in template_results)]
            for name, flag in (("reference", 1), ("outside_reference", 0))
        },
        "fresh": [sum(a == b for _, a, b in fresh), len(fresh)],
        "fresh_confusion": [[matrix[a, b] for b in LABELS] for a in LABELS],
        "ablation": {
            "historical": sum(expected == old for _, expected, old, _, _, _ in ablation),
            "without_rubert": sum(expected == rules for _, expected, _, rules, _, _ in ablation),
            "with_rubert": sum(expected == full for _, expected, _, _, full, _ in ablation),
            "historical_corrections": dict(Counter(source for *_, source in ablation if source != "Исторически верно")),
        },
        "message_lengths": lengths,
        "cleaner_delay_regression": "Жалоба",
    }
    (output / "summary.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in results.items() if key != "sha256"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    asyncio.run(check(parser.parse_args().output))
