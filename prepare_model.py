"""Prepare the unchanged RuBERT embedding table for the ONNX model."""

import hashlib
import json
from pathlib import Path
import struct
import sys
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


SOURCE = 'https://huggingface.co/cointegrated/rubert-tiny2/resolve/main/model.safetensors'
DESTINATION = Path(__file__).resolve().parent / 'model_cache' / 'word_embeddings.bin'
EMBEDDING_SHA256 = '18a03f08e29d293f2a77ff29ac93ec5763455393483ce1d718e4c47dcbc0da6b'
EMBEDDING_SIZE = 83828 * 312 * 4

def prepare(local_weights=None):
    if DESTINATION.is_file():
        with DESTINATION.open('rb') as current:
            if hashlib.file_digest(current, 'sha256').hexdigest() == EMBEDDING_SHA256:
                print('Модель уже подготовлена.')
                return
    DESTINATION.parent.mkdir(exist_ok=True)
    source = local_weights.open('rb') if local_weights else urlopen(SOURCE, timeout=60)
    temporary = None
    try:
        with source:
            header_size = struct.unpack('<Q', source.read(8))[0]
            if not 0 < header_size < 1_000_000:
                raise ValueError('Некорректный заголовок весов')
            header = json.loads(source.read(header_size))
            table = header['bert.embeddings.word_embeddings.weight']
            start, end = table['data_offsets']
            if table['dtype'] != 'F32' or table['shape'] != [83828, 312] or end - start != EMBEDDING_SIZE:
                raise ValueError('Неожиданный формат таблицы эмбеддингов')
            if len(source.read(start)) != start:
                raise ValueError('Не удалось прочитать начало файла весов')
            digest = hashlib.sha256()
            with NamedTemporaryFile(dir=DESTINATION.parent, delete=False) as target:
                temporary = Path(target.name)
                remaining = EMBEDDING_SIZE
                while remaining:
                    chunk = source.read(min(remaining, 1024 * 1024))
                    if not chunk:
                        raise ValueError('Загрузка весов прервалась')
                    target.write(chunk)
                    digest.update(chunk)
                    remaining -= len(chunk)
            if digest.hexdigest() != EMBEDDING_SHA256:
                raise ValueError('Контрольная сумма весов не совпала')
            temporary.replace(DESTINATION)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    print('Модель подготовлена.')

if __name__ == '__main__':
    prepare(Path(sys.argv[1]) if len(sys.argv) > 1 else None)
