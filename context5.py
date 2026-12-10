from pathlib import Path
import sys
import numpy as np
import logging
import re
from functools import lru_cache

ROOT = Path(__file__).resolve().parent
LABELS = ('Жалоба','Благодарность','Предложение','Вопрос','Другое')

@lru_cache(maxsize=1)
def load():
    try:
        if (ROOT/'intent_runtime').is_dir():
            sys.path.append(str(ROOT/'intent_runtime'))
        import onnxruntime as ort
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(ROOT/'intent_tokenizer.json'))
        tok.enable_truncation(max_length=64)
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = 2
        return tok, ort.InferenceSession(str(ROOT/'intent5.onnx'), opt, providers=['CPUExecutionProvider'])
    except Exception:
        logging.exception('RuBERT недоступен, используется базовый классификатор')
        return None

def predict(text):
    engine = load()
    if not engine:
        return None, 0.
    tok, session = engine
    encoded = tok.encode(text.strip().lower())
    x = np.array([encoded.ids], dtype=np.int64)
    logits = session.run(None, {'ids': x, 'mask': np.ones_like(x)})[0][0]
    probs = np.exp(logits - logits.max())
    return LABELS[int(probs.argmax())], float(probs.max()/probs.sum())

def refine(text, base):
    if len(text.split()) > 18 or len(text)>160 or base not in LABELS or base == 'Благодарность':
        return base
    lower = text.lower().strip()
    if base in ('Другое','Вопрос'):
        if base == 'Другое' and re.search(r'\b(?:спросил|уточнил|поинтересовал)(?:а|и|ся|ась|ись)?\b', lower):
            return base
        if re.search(r'\b(?:(?:вовсе|совсем|далеко|ничуть) )?не (?:ужас\w*|плох\w*|отврат\w*|худш\w*|противн\w*|скучн\w*)[.!]*$', lower):
            return base
        if re.match(r'^(?:ну |да )?сколько (?:же )?можно (?!хранить|держать|взять|купить|получить|заказать|провозить|снять|перевести|отправить|потратить|сэкономить|набирать)\w+ть\b.*\b(?:уже|опять|кажд\w*|снова|подряд)\b', lower):
            return 'Жалоба'
        if re.match(r'^(?:я )?ненавижу\b|^ну и (?:гадость|мерзость|кошмар|убожество|отстой|дрянь|позорище)\b', lower):
            return 'Жалоба'
        if re.search(r'\b(?:обещали|заказывал[аи]?|просил[аи]?|договаривались)\b.+\b(?:а|но)\s+(?:мне |я |мы )?(?:попал\w*|получил\w*|принес\w*|дали|приш\w*|оказал\w*|выдали|достал\w*)\b',lower):
            return 'Жалоба'
        if re.search(r'\b(?:второй|третий|четв[её]ртый|пятый|\d+)\s+(?:день|час|сутки|недел\w*)\s+(?:сижу |сидим |живу |живем |живём )?без\b',lower):
            return 'Жалоба'
        if re.match(r'^(?:а )?(?:поч[её]м|по какой цене)\b',lower):
            return 'Вопрос'
        if re.match(r'^(?:а )?(?:как насч[её]т |может,? (?:мы )?\w+(?:ем|ём|им)\b)',lower):
            return 'Предложение'
        if re.search(r'\b(?:написано|надпись|заголовок|название)\s*[:–-]?\s*«[^»]+»',lower):
            return base
        if base == 'Другое' and re.search(r'\b(?:я .{1,35}сам[а]?|был[аио]? от \w+)\.?$',lower):
            return base
    if base == 'Вопрос':
        if re.match(r'^(?:а )?не \w+ть ли\b', lower):
            return 'Предложение'
        if re.match(r'^(?:да )?сколько (?:же |ещ[её] )*терпеть\b|^это (?:вообще )?нормально[ ,–—-]+(?:что |\w+ раз )', lower):
            return 'Жалоба'
        if '?' in text or ',' not in text:
            return base
    if base == 'Предложение' and (not lower.startswith('можно ') or lower.startswith('можно ли ')):
        return base
    label, score = predict(text)
    if label == 'Другое' and score >= .9 and re.match(r'^(?:кто|что|куда|где|когда|как|зачем|почему)\b.+,\s*(?:я |мы )?не (?:знаю|знаем|помню|помним)[.!]*$',lower):
        return label
    if base == 'Другое' and label == 'Вопрос' and lower.endswith(' есть') and score > .4:
        return label
    # Сохраняем нейтральные описания расположения, расписаний и косвенных вопросов.
    if base == 'Другое' and label == 'Жалоба':
        if re.match(r'^где (?:стоял|лежал|висел|был|находил)\w* .+,\s*(?:теперь|сейчас|раньше)\b', lower):
            return base
        if re.search(r'\b(?:не знаю|не помню|не уверен[аы]?|есть значок|висит|повесили|разместили|опубликован|хранится|сохранился|по расписанию|по таймеру)\b', lower):
            return base
        return label if score >= (.75 if len(text.split()) <= 10 else .95) else base
    if base == 'Другое' and score >= .85:
        return label
    if base == 'Предложение' and label == 'Вопрос' and score >= .98 and '?' in text:
        return label
    if base in ('Вопрос','Жалоба') and label == 'Другое' and score >= .985:
        return label
    return base
