
from dataset import build_dataset

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import accuracy_score, classification_report
from sklearn.svm import LinearSVC


# Загружаем данные
examples = build_dataset()

texts = [text for text, label, group in examples]
labels = [label for text, label, group in examples]
groups = [group for text, label, group in examples]


# Разделяем данные по темам
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=42
)

train_index, test_index = next(
    splitter.split(texts, labels, groups)
)

X_train = [texts[i] for i in train_index]
X_test = [texts[i] for i in test_index]

y_train = [labels[i] for i in train_index]
y_test = [labels[i] for i in test_index]


# Создаём модель
model = Pipeline([
    ("features", FeatureUnion([
        (
            "word_tfidf",
            TfidfVectorizer(
                analyzer="word",
                ngram_range=(1, 2),
                sublinear_tf=True
            )
        ),
        (
            "char_tfidf",
            TfidfVectorizer(
                analyzer="char",
                ngram_range=(2, 5),
                sublinear_tf=True
            )
        )
    ])),

    ("classifier", LinearSVC(
        C=1.0,
        class_weight="balanced"
    ))
])


# Первичное обучение
model.fit(X_train, y_train)


# Проверяем качество
predictions = model.predict(X_test)

print("\nТОЧНОСТЬ МОДЕЛИ:")
print(f"{accuracy_score(y_test, predictions) * 100:.2f}%")


print("\nОТЧЁТ ПО КАТЕГОРИЯМ:")
print(classification_report(
    y_test,
    predictions,
    zero_division=0
))


# Переобучаем итоговую модель на всех данных
model.fit(texts, labels)


def classify_text(text: str) -> str:
    text = text.strip()

    if not text:
        return "Не удалось определить категорию"

    return model.predict([text])[0]


# Проверочные сообщения
if __name__ == "__main__":
    test_messages = [
        "снова приходится ждать по несколько часов",
        "сколько ещё ждать?",
        "вы вообще собираетесь решать эту проблему?",
        "может добавим голосовой ввод?",
        "спасибо, вы мне очень помогли",
        "че делаешь?",
        "деньги списали, а заказ не пришёл",
        "когда доставят мой заказ?",
        "опять ничего не работает, надоело",
        "было бы удобно добавить поиск"
    ]

    print("\nПРОВЕРКА СООБЩЕНИЙ:")

    for message in test_messages:
        print(f"{message} -> {classify_text(message)}") 
