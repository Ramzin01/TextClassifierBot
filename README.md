# TextClassifierBot

Telegram-бот для классификации русскоязычных сообщений. Категории — жалоба, благодарность, предложение, вопрос и другое.

Классификатор сочетает TF-IDF и LinearSVC, правила для типичных формулировок и дообученную модель RuBERT-tiny2. Нейросеть работает локально через ONNX Runtime.

## Запуск в Windows

Установите зависимости в Python 3.13 и задайте токен своего бота в PowerShell. При первой настройке `prepare_model.py` скачивает неизменённую таблицу эмбеддингов из базовой модели RuBERT-tiny2 и проверяет её контрольную сумму.

```powershell
python -m pip install -r requirements.txt
python prepare_model.py
$env:TELEGRAM_BOT_TOKEN = 'токен от BotFather'
python main.py
```

Откройте чат с ботом и отправьте текст. Для локальной проверки классификатора используйте `python evaluate_classifier.py`.

## Модель

Веса получены дообучением [RuBERT-tiny2](https://huggingface.co/cointegrated/rubert-tiny2) на пяти категориях и экспортом в ONNX. Базовая модель распространяется по [лицензии MIT](LICENSE-rubert-tiny2.txt).
