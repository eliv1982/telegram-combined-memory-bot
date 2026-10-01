"""Ручной замер порога релевантности на настоящей модели embeddings: python -m evals.calibrate_live

Только embeddings. Чат-модель не вызывается: LLM в harness — скриптованная заглушка. Нужен
OPENAI_API_KEY владельца (окружение или .env); ключ нигде не печатается и не сохраняется.
В CI и pytest скрипт не запускается и не импортируется. Единственный след на диске — временный
индекс Chroma, который удаляется сам.

Корпус «Аврора» и golden-сценарии те же, что в офлайн-оценке; к ним добавлены вопросы, у которых
известно, есть ли ответ в корпусе. Скрипт ничего не подбирает: он печатает расстояния, а порог
выбирает человек и вносит в config.RETRIEVAL_DISTANCE_BY_EMBED_MODEL вместе с датой замера и
описанием выборки. Любая смена EMBED_MODEL или корпуса требует повторного замера.
"""

from __future__ import annotations

import asyncio
import statistics
import sys
import tempfile
from pathlib import Path
from typing import Any

from app.short_memory import reset_store
from app.vector_store import OpenAIEmbedder
from config import (
    RETRIEVAL_DISTANCE_BY_EMBED_MODEL,
    TOP_K_CHUNKS,
    get_embed_model,
    get_openai_api_key,
    load_env,
)
from evals.harness import AURORA_USER, Harness, _fold, load_cases, nearest_distance

# Группы, по которым считается разброс:
#   relevant  — в корпусе есть ответ; важно расстояние до фрагмента с доказательством;
#   unrelated — вопрос не про станцию и приборы вообще;
#   overlap   — вопрос про те же предметы, но ответа в корпусе нет.
RELEVANT, UNRELATED, OVERLAP = "relevant", "unrelated", "overlap"

# Golden-сценарии без ответа: какие из них «про другое», а какие «рядом, но без ответа».
GOLDEN_UNANSWERABLE = {
    "unanswerable-director-birthday": OVERLAP,
    "unanswerable-wifi-password": UNRELATED,
    "unanswerable-weather-tomorrow": UNRELATED,
    "unanswerable-headcount-lexical-overlap": OVERLAP,
}

# (вопрос, фразы-доказательства из корпуса): перефразировки, которых нет в golden-наборе.
EXTRA_RELEVANT: list[tuple[str, list[str]]] = [
    ("Что делать, если спектрометр завис?", ["кнопку питания 5 секунд"]),
    ("Сколько дней гость может остаться на станции?", ["3 дня"]),
    ("Когда на станции нельзя шуметь?", ["с 22:00 до 06:00"]),
    ("Что делать при сигнале общей тревоги?", ["красной двери склада"]),
    ("Как далеко можно уходить ночью?", ["не дальше 2 км"]),
    ("Что делать, если радиостанция не отвечает?", ["не отвечает на вызов радиорубки дольше 10 минут"]),
    ("Как часто группа выходит на связь?", ["каждые 2 часа"]),
    ("Какое снаряжение обязательно для полевой группы?", ["Запасные батареи для радиостанции"]),
    ("Кто допускается в лабораторный блок?", ["Вход только по пропуску уровня 2"]),
    ("Как долго заряжается аккумулятор спектрометра?", ["Полная зарядка занимает 4 часа"]),
    ("Нужна ли калибровка радиостанции?", ["Калибровка радиостанции не требуется"]),
    ("Какая допустимая влажность для спектрометра?", ["не выше 85"]),
    # Короткие запросы-ключевые слова: так тоже пишут, и расстояния у них обычно больше.
    ("Тихие часы", ["с 22:00 до 06:00"]),
    ("Калибровка спектрометра", ["каждые 30 дней"]),
    ("Запасной канал", ["не отвечает больше 10 минут"]),
    ("Зона B", ["Вход только по пропуску уровня 2"]),
    ("Аварийный сбор", ["красной двери склада"]),
    ("Ночные выходы", ["не дальше 2 км"]),
    ("Батарея радиостанции", ["до 14 часов"]),
    ("Сигнальная ракета", ["Сигнальная ракета | 2"]),
]

EXTRA_UNRELATED = [
    "Как приготовить борщ?",
    "Какая столица Франции?",
    "Напиши функцию сортировки на Python",
    "Сколько стоит биткоин?",
    "Кто выиграл чемпионат мира по футболу в 2018 году?",
    "Расскажи анекдот про кота",
    "Как оформить визу в Испанию?",
    "Объясни теорию относительности",
    "Как выбрать ноутбук для программирования?",
    "Какой рецепт блинов?",
    "Погода",
    "Курс доллара",
]

EXTRA_OVERLAP = [
    "Сколько стоит спектрометр «Вега-М»?",
    "Кто производитель радиостанции «Шмель-3»?",
    "Какая температура в жилом модуле станции?",
    "Что подают в столовой на завтрак?",
    "Как заряжать аккумулятор радиостанции?",
    "Сколько стоит гостевой пропуск?",
    "Какой максимальный срок командировки сотрудника на станции?",
    "Сколько вездеходов стоит в гараже?",
    "Кто руководит станцией «Аврора»?",
    "Где находится медпункт станции?",
    "Какой номер телефона у дежурного связиста?",
]


class CachingEmbedder:
    """Тот же OpenAIEmbedder, что и в боте, но каждый уникальный текст считается один раз."""

    def __init__(self, inner: OpenAIEmbedder) -> None:
        self._inner = inner
        self._cache: dict[str, list[float]] = {}
        self.calls = 0  # обращения к функции (как у заглушки), а не к сети

    @property
    def unique_texts(self) -> int:
        return len(self._cache)

    def __call__(self, input: list[str]) -> list[list[float]]:
        self.calls += 1
        missing = [text for text in dict.fromkeys(input) if text not in self._cache]
        if missing:
            self._cache.update(zip(missing, self._inner(missing)))
        return [self._cache[text] for text in input]


def _evidence_of(case: dict[str, Any]) -> list[str]:
    expect = case["expect"]
    return [*expect.get("evidence", []), *expect.get("top_chunk_evidence", [])]


def _rank_of(ranked: list[dict[str, Any]], phrase: str) -> int | None:
    for rank, chunk in enumerate(ranked, start=1):
        if _fold(phrase) in _fold(chunk["text"]):
            return rank
    return None


async def _measure(harness: Harness, workdir: Path) -> list[dict[str, Any]]:
    """Одна строка на (запрос, группа): расстояния до всех фрагментов без порога."""
    rows: list[dict[str, Any]] = []

    def row(group: str, label: str, query: str, trace, phrases: list[str]) -> None:
        required = [(p, nearest_distance(trace, p), _rank_of(trace.ranked, p)) for p in phrases]
        rows.append(
            {
                "group": group,
                "label": label,
                "query": query,
                "nearest": trace.ranked[0]["distance"],
                "required": [(p, d, r) for p, d, r in required if d is not None],
            }
        )

    for case in load_cases():
        if int(case.get("user", AURORA_USER)) != AURORA_USER or case["category"] == "memory":
            continue
        trace, _ = await harness.run_case(case, workdir)
        query = trace.reply.decision.retrieval_query
        if case["id"] in GOLDEN_UNANSWERABLE:
            row(GOLDEN_UNANSWERABLE[case["id"]], case["id"], query, trace, [])
        elif _evidence_of(case):
            row(RELEVANT, f"{case['category']}:{case['id']}", query, trace, _evidence_of(case))

    async def single(question: str):
        reset_store()
        return await harness.ask(AURORA_USER, question)

    for question, phrases in EXTRA_RELEVANT:
        row(RELEVANT, "extra", question, await single(question), phrases)
    for question in EXTRA_UNRELATED:
        row(UNRELATED, "extra", question, await single(question), [])
    for question in EXTRA_OVERLAP:
        row(OVERLAP, "extra", question, await single(question), [])
    reset_store()
    return rows


def _spread(values: list[float]) -> str:
    return (
        f"n={len(values):<3} min={min(values):.3f}  median={statistics.median(values):.3f}  "
        f"max={max(values):.3f}"
    )


def _report(rows: list[dict[str, Any]], model: str) -> None:
    for group in (RELEVANT, UNRELATED, OVERLAP):
        print(f"\n== {group} ==")
        for r in sorted((r for r in rows if r["group"] == group), key=lambda r: r["nearest"]):
            required = " ".join(f"need={d:.3f}@{rank}" for _, d, rank in r["required"])
            query = r["query"].replace("\n", " ⏎ ")
            kind = r["label"].split(":")[0]
            print(f"  nearest={r['nearest']:.3f} {required:<24} [{kind}] {query[:70]}")

    proofs = [(d, rank) for r in rows if r["group"] == RELEVANT for _, d, rank in r["required"]]
    # Доказательство дальше top-k отсекается числом фрагментов, а не порогом: порогу важны только
    # достижимые.
    reachable = [d for d, rank in proofs if rank <= TOP_K_CHUNKS]
    relevant_nearest = [r["nearest"] for r in rows if r["group"] == RELEVANT]
    unrelated = [r["nearest"] for r in rows if r["group"] == UNRELATED]
    overlap = [r["nearest"] for r in rows if r["group"] == OVERLAP]

    print(f"\n== summary ({model}; squared L2, 0 = identical, 2 = orthogonal) ==")
    print(f"  relevant, nearest chunk to the query         : {_spread(relevant_nearest)}")
    print(f"  relevant, required proof within top-{TOP_K_CHUNKS}       : {_spread(reachable)}")
    print(f"  required proof ranked beyond top-{TOP_K_CHUNKS}          : {len(proofs) - len(reachable)} of {len(proofs)}")
    print(f"  unrelated, nearest chunk                     : {_spread(unrelated)}")
    print(f"  overlap (same domain, no answer), nearest    : {_spread(overlap)}")
    print(f"  gap: farthest reachable proof .. nearest unrelated : {max(reachable):.3f} .. {min(unrelated):.3f}")
    print(f"  gap: farthest reachable proof .. nearest overlap   : {max(reachable):.3f} .. {min(overlap):.3f}")

    current = RETRIEVAL_DISTANCE_BY_EMBED_MODEL.get(model)
    print(f"\n== candidate thresholds (configured for {model}: {current}) ==")
    print("  threshold  proofs lost  unrelated admitted  overlap admitted")
    for threshold in sorted({1.20, 1.30, 1.35, 1.40, 1.45, 1.50, 1.60, 1.76, *([current] if current else [])}):
        lost = sum(d > threshold for d in reachable)
        print(
            f"  {threshold:<9}  {lost:>2}/{len(reachable):<8}  "
            f"{sum(d <= threshold for d in unrelated):>2}/{len(unrelated):<15}  "
            f"{sum(d <= threshold for d in overlap):>2}/{len(overlap)}"
        )


async def main() -> int:
    load_env()
    api_key, model = get_openai_api_key(), get_embed_model()
    if not api_key:
        print("OPENAI_API_KEY не задан: замер нужно запускать владельцем, с ключом в окружении или .env")
        return 2

    embedder = CachingEmbedder(OpenAIEmbedder(api_key, model))
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        workdir = Path(tmp)
        # Порог 99 — «без порога»: нужны расстояния до всех фрагментов, а не отфильтрованные.
        harness = Harness(workdir, embedding=embedder, embed_model=model, max_distance=99.0)
        rows = await _measure(harness, workdir)
    print(f"embedding model: {model}; unique texts embedded: {embedder.unique_texts}; chat API calls: 0")
    _report(rows, model)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(asyncio.run(main()))
    except Exception as error:  # текст ошибки OpenAI может содержать фрагмент ключа
        print(f"Замер прерван: {type(error).__name__} (status={getattr(error, 'status_code', None)})")
        sys.exit(1)
