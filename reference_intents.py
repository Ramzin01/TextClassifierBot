"""Подбор категории по размеченным примерам и близким формулировкам."""

import json
from pathlib import Path
import re
import unicodedata

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC


LABELS = {"Жалоба", "Благодарность", "Предложение", "Вопрос", "Другое"}


def normalize_example(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold().replace("ё", "е")
    text = re.sub(r"\s+([,.:;?!])", r"\1", text)
    return " ".join(text.split())


class ReferenceIntents:
    def __init__(self) -> None:
        path = Path(__file__).with_name("intent_examples.json")
        rows = json.loads(path.read_text(encoding="utf-8"))
        self.labels_by_text = {}
        for row in rows:
            text = normalize_example(row["text"])
            label = row["label"]
            if not text or label not in LABELS:
                raise ValueError(f"Некорректный пример в {path.name}")
            if self.labels_by_text.setdefault(text, label) != label:
                raise ValueError(f"Один текст имеет две категории в {path.name}: {text}")

        self.labels = tuple(self.labels_by_text.values())
        self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5))
        self.examples = self.vectorizer.fit_transform(self.labels_by_text)
        self.complaint_model = LinearSVC(class_weight="balanced", random_state=42)
        self.complaint_model.fit(self.examples, [label == "Жалоба" for label in self.labels])

    def known_label(self, text: str) -> str | None:
        return self.labels_by_text.get(normalize_example(text))

    def complaint_score(self, text: str) -> float:
        vector = self.vectorizer.transform([normalize_example(text)])
        return float(self.complaint_model.decision_function(vector)[0])

    def similar_label(self, text: str, *, allow_complaint: bool = True) -> str | None:
        vector = self.vectorizer.transform([normalize_example(text)])
        similarities = (self.examples @ vector.T).tocoo()
        best_by_label: dict[str, float] = {}
        for index, score in zip(similarities.row, similarities.data):
            label = self.labels[index]
            best_by_label[label] = max(score, best_by_label.get(label, 0.0))
        ranked = sorted(best_by_label.items(), key=lambda pair: pair[1], reverse=True)
        if not ranked:
            return None
        label, best = ranked[0]
        second = ranked[1][1] if len(ranked) > 1 else 0.0
        if best >= 0.56 and best - second >= 0.10:
            return label if label != "Жалоба" or allow_complaint else None
        # При отсутствии одного близкого примера проверяем, складываются ли
        # признаки всей фразы в уверенное решение о жалобе.
        if allow_complaint and self.complaint_model.decision_function(vector)[0] >= 0.70:
            return "Жалоба"
        return None
