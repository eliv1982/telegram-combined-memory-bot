"""Офлайн-заглушка embeddings: TF-IDF по основам слов в хешированном пространстве.

Не имитирует OpenAI и не претендует на качество семантического поиска: это детерминированный
лексический поиск, достаточный, чтобы проверять логику конвейера (маршрутизацию, порог
релевантности, источники, изоляцию пользователей) без сети и ключей.

IDF считается по корпусу, переданному при создании (`corpus=`): настоящая модель знает, что
«станции» в документах о станции ничего не различает, а «калибровка» различает. Без корпуса
все слова весят одинаково. Векторы единичной длины, поэтому расстояние Chroma (квадрат L2)
равно 2 − 2·cos, как и у настоящих embeddings.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter

_TOKEN_RE = re.compile(r"[a-zа-я0-9]+")
STEM_LENGTH = 5

# Порог релевантности для этой заглушки — середина зазора между самым далёким нужным
# доказательством (1.712) и самым близким лишним фрагментом (1.830) в golden-наборе; зазор
# проверяет tests/test_relevance.py. К настоящим embeddings число отношения не имеет:
# у них своя геометрия и свой порог (config.RETRIEVAL_DISTANCE_BY_EMBED_MODEL).
STUB_MAX_DISTANCE = 1.77

# Служебные и вопросительные слова: тему вопроса они не несут.
STOPWORDS = frozenset(
    """и в во на с со к по о об от до за из у а но или же бы ли не ни то та те это этот эта
    что как какой какая какое какие какого каком кто где когда сколько почему зачем
    он она они его ее их есть был была были быть будет при для если""".split()
)  # fmt: skip


def _stems(text: str) -> list[str]:
    words = _TOKEN_RE.findall(text.lower().replace("ё", "е"))
    # Если после отсева ничего не осталось (например, «Что это?»), берём все слова.
    kept = [w for w in words if w not in STOPWORDS] or words
    return [w[:STEM_LENGTH] for w in kept]


class LexicalEmbedding:
    """Детерминированные офлайн embeddings; считает вызовы (в сеть не ходит)."""

    def __init__(self, dim: int = 4096, *, corpus: list[str] | None = None) -> None:
        self.dim = dim
        self.calls = 0
        self._documents = len(corpus) if corpus else 0
        self._document_frequency: Counter[str] = Counter()
        for text in corpus or []:
            self._document_frequency.update(set(_stems(text)))

    def __call__(self, input: list[str]) -> list[list[float]]:
        self.calls += 1
        return [self._vector(text) for text in input]

    def _idf(self, stem: str) -> float:
        if not self._documents:
            return 1.0
        return math.log((self._documents + 1) / (self._document_frequency[stem] + 1)) + 1.0

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        for stem, count in Counter(_stems(text)).items():
            index = int.from_bytes(hashlib.sha256(stem.encode("utf-8")).digest()[:4], "big") % self.dim
            vector[index] += (1.0 + math.log(count)) * self._idf(stem)
        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0:
            vector[0] = 1.0
            return vector
        return [value / norm for value in vector]
