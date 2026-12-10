"""Детектор неявных жалоб, обученный на контрастных ситуациях."""

import re
from pathlib import Path

from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.svm import LinearSVC

from reference_intents import normalize_example


SIGNALS = {
    "expectation": r"\b(?:обеща\w*|пообеща\w*|подтверди\w*|заявлен\w*|согласован\w*|действующ\w*|оплачен\w*|по записи)\b",
    "contrast": r",\s*(?:но|а|хотя|однако|прич[её]м|а на деле)\b|\bвместо\b",
    "negation": r"\b(?:не|нет|нигде|ничего|никто|никак|отсут\w*|нехват\w*)\b",
    "unfulfilled": r"\b(?:так и не|до сих пор|вс[её] ещ[её] нет|по-прежнему недоступ\w*|(?:вс[её] ещ[её]|и не)\s+работа\w*)\b",
    "denial": r"\b(?:отказал\w*|отказыва\w*|не пустил\w*|не впустил\w*|не разреш\w*|попросили заплатить второй раз)\b",
    "failure": r"\b(?:не|перестал\w*)\s+(?:включ\w*|откры\w*|выда\w*|поступ\w*|загруз\w*|запуск\w*|найти|получи\w*|присла\w*|ответи\w*|появ\w*|отобраз\w*)\b",
    "damaged": r"\b(?:сломан\w*|разбит\w*|поцарапа\w*|брак\w*|трещин\w*|пятн\w*|смят\w*|разбил\w*|повред\w*|сквозняк\w*|порв\w*|сломал\w*|вырван\w*|испорти\w*|незакреп\w*|отломил\w*|треснул\w*|облупил\w*|залит\w*\s+(?:краск\w*|чернил\w*))\b",
    "accident": r"\b(?:споткнул\w*|зацепил\w*\s+ногой|чуть\s+не\s+упал\w*|подскользнул\w*|поскользнул\w*)\b",
    "closed": r"\b(?:закрыт\w*|перекры\w*|заперт\w*|отключ\w*|заблокир\w*|недоступ\w*|отмен\w*|снял\w*|удалил\w*)\b",
    "price": r"\b(?:оплат\w*|списал\w*|плат\w*|сбор\w*|комисс\w*|сч[её]т\w*|залог\w*|взяли|доплат\w*)\b",
    "surprise": r"\b(?:только после|оказал\w*|выяснил\w*|в последний момент|на месте оказалось|без предупреждени\w*)\b",
    "other_item": r"\b(?:друг\w*|чуж\w*|стар\w*|прежн\w*|опять|заново|второй раз|повторно)\b",
    "duration": r"\b(?:раньше|позже|дольше|два часа|полчаса|весь день|каждые|уже|ещ[её])\b",
    "incomplete": r"\b(?:не хват\w*|только один|половин\w*|часть комплекта|только исходник|пуст\w*\s+(?:страниц\w*|лист\w*|файл\w*|конверт\w*|коробк\w*|бланк\w*|запис\w*))\b",
    "demand": r"\b(?:потребовал\w*|затребовал\w*|заставил\w*|пришлось|вынужден\w*|запросил\w*|менять планы)\b",
    "absence": r"\bбез\s+(?:объяснен\w*|уведомлен\w*|предупрежден\w*|осмотр\w*|огражден\w*|обход\w*)\b",
    "conflict": r"\b(?:вопреки|игнорир\w*|не совп\w*|не соответств\w*|ошиб\w*|выше согласованн\w*|перепута\w*)\b",
    "evidence": r"\b(?:документ\w*|подтверждени\w*|указан\w*|объявлени\w*|расписани\w*|в письме|на табличке)\b",
    "first_person": r"\b(?:я|меня|мне|мы|нас|нам|мо[её]м|моего|моей|мой|моя|мою)\b",
    "routine": r"\b(?:хранится|располож\w*|находится|лежит|висит|записан\w*|указан\w*|сохранил\w*|внес[её]н\w*|размещ[её]н\w*|перечисл\w*)\b",
    "routine_completion": r"\b(?:отрегулировал\w*|уладил\w*|прислал\w*|подписал\w*|проверил\w*|отметил\w*|сохранил\w*|реш[её]н\w*)\b",
    "scope": r"\b(?:на этой неделе|сегодня|на втором этаже|рядом|на листке|в памятке|в списке)\b",
}
PATTERNS = {name: re.compile(pattern) for name, pattern in SIGNALS.items()}
RELATIONS = {
    "unmet_expectation": ("expectation", "contrast", "negation"),
    "unpaid_result": ("price", "negation"),
    "difference_from_record": ("evidence", "contrast", "other_item"),
    "disrupted_schedule": ("evidence", "contrast", "duration"),
    "blocked_access": ("closed", "duration"),
    "new_charge": ("price", "surprise"),
    "damage_report": ("damaged", "first_person"),
    "ongoing_issue": ("duration", "negation"),
    "procedural_failure": ("evidence", "failure"),
    "injury_risk": ("accident", "first_person"),
    "misplaced_item": ("other_item", "contrast"),
}


def features(texts):
    rows = []
    for text in texts:
        present = {name for name, pattern in PATTERNS.items() if pattern.search(text)}
        row = dict.fromkeys(present, 1.0)
        row.update({name: 1.0 for name, parts in RELATIONS.items() if present.issuperset(parts)})
        rows.append(row)
    return rows


def read_pairs(path: Path):
    examples = []
    observed = set()
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        group, complaint, neutral = (part.strip() for part in line.split(" | "))
        for label, message in ((True, complaint), (False, neutral)):
            text = normalize_example(message)
            if not group or not text or text in observed:
                raise ValueError(f"Некорректная или повторная пара в {path.name}: {line}")
            observed.add(text)
            examples.append((group, label, text))
    return examples


class ComplaintContext:
    def __init__(self, examples):
        self.pipeline = Pipeline([
            ("features", FeatureUnion([
                ("signals", Pipeline([
                    ("extract", FunctionTransformer(features)),
                    ("encode", DictVectorizer()),
                ])),
                ("words", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
                ("characters", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
            ], transformer_weights={"signals": 2.5, "words": 0.6, "characters": 0.6})),
            ("classifier", LinearSVC(random_state=42)),
        ])
        self.pipeline.fit([text for _, _, text in examples], [label for _, label, _ in examples])

    def scores(self, texts):
        normalized = [normalize_example(text) for text in texts]
        return self.pipeline.decision_function(normalized)

    def matches(self, text: str, lexical_score: float) -> bool:
        # Порог выбран при проверке целыми группами и сверке числа ложных жалоб.
        return self.scores([text])[0] + 0.6 * lexical_score >= 0.65
