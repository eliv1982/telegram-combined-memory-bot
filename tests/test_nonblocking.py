"""Тяжёлая синхронная работа не должна вставать на event loop.

Детектор — «пульс»: фоновая задача раз в 10 мс отмечает, что цикл жив. Если обработчик
блокирует цикл, в пульсе появляется провал во всю длину блокировки.
"""

import asyncio
import threading
import time

import pytest

import bot
from app.short_memory import get_history
from evals.embedding import LexicalEmbedding

DELAY = 0.5  # блокирующая работа в потоке
MAX_GAP = 0.25  # цикл не должен «замолкать» дольше этого

DOC = "Основной канал связи станции — радиоканал Север-1.".encode("utf-8")
QUESTION = "Какой канал связи используется на станции?"


class LoopMonitor:
    def __init__(self) -> None:
        self.gaps: list[float] = []

    async def __aenter__(self) -> "LoopMonitor":
        self._last = time.perf_counter()
        self._task = asyncio.create_task(self._beat())
        await asyncio.sleep(0)  # дать пульсу стартовать
        return self

    async def _beat(self) -> None:
        while True:
            await asyncio.sleep(0.01)
            now = time.perf_counter()
            self.gaps.append(now - self._last)
            self._last = now

    async def __aexit__(self, *exc: object) -> None:
        self._task.cancel()
        # Если цикл ни разу не отдали пульсу (всё выполнено прямо в нём), провал виден только здесь.
        self.gaps.append(time.perf_counter() - self._last)

    @property
    def max_gap(self) -> float:
        return max(self.gaps, default=0.0)


@pytest.fixture
def slow_embeddings(monkeypatch: pytest.MonkeyPatch):
    """Embeddings, которые «ходят в сеть»: блокируют поток, считают одновременные вызовы."""
    state = {"delay": 0.0, "active": 0, "max_active": 0}
    lock = threading.Lock()
    original = LexicalEmbedding.__call__

    def slow_call(self, input):
        with lock:
            state["active"] += 1
            state["max_active"] = max(state["max_active"], state["active"])
        try:
            time.sleep(state["delay"])
            return original(self, input)
        finally:
            with lock:
                state["active"] -= 1

    monkeypatch.setattr(LexicalEmbedding, "__call__", slow_call)
    return state


@pytest.mark.asyncio
async def test_monitor_detects_a_blocked_loop() -> None:
    async with LoopMonitor() as monitor:
        await asyncio.sleep(0.05)
        time.sleep(0.3)  # ровно то, чего обработчики делать не должны
        await asyncio.sleep(0.05)

    assert monitor.max_gap >= 0.25


@pytest.mark.asyncio
async def test_parsing_a_document_does_not_block_the_loop(
    make_telegram, monkeypatch: pytest.MonkeyPatch
) -> None:
    telegram = make_telegram()
    original = bot.chunk_document

    def slow_parse(*args, **kwargs):
        time.sleep(DELAY)
        return original(*args, **kwargs)

    monkeypatch.setattr(bot, "chunk_document", slow_parse)

    async with LoopMonitor() as monitor:
        await telegram.send_document("station.txt", DOC)

    assert "добавлен в базу знаний" in telegram.texts[0]
    assert monitor.max_gap < MAX_GAP


@pytest.mark.asyncio
async def test_embedding_and_indexing_do_not_block_the_loop(make_telegram, slow_embeddings) -> None:
    telegram = make_telegram()
    slow_embeddings["delay"] = DELAY

    async with LoopMonitor() as monitor:
        await telegram.send_document("station.txt", DOC)

    assert "добавлен в базу знаний" in telegram.texts[0]
    assert monitor.max_gap < MAX_GAP


@pytest.mark.asyncio
async def test_retrieval_does_not_block_the_loop(make_telegram, slow_embeddings) -> None:
    telegram = make_telegram()
    await telegram.send_document("station.txt", DOC)
    slow_embeddings["delay"] = DELAY  # embedding самого вопроса

    async with LoopMonitor() as monitor:
        await telegram.send_text(QUESTION)

    assert "Источники" in telegram.texts[-1]
    assert monitor.max_gap < MAX_GAP


@pytest.mark.asyncio
async def test_embeddings_of_different_users_are_computed_concurrently(
    make_telegram, slow_embeddings
) -> None:
    telegram = make_telegram()
    slow_embeddings["delay"] = 0.3

    await asyncio.gather(
        telegram.send_document("a.txt", DOC, user_id=1),
        telegram.send_document("b.txt", DOC, user_id=2),
    )

    # Сетевой вызов не держит замок записи: два пользователя не ждут друг друга.
    assert slow_embeddings["max_active"] == 2


@pytest.mark.asyncio
async def test_concurrent_uploads_of_the_same_file_leave_one_complete_version(
    make_telegram, store, slow_embeddings
) -> None:
    telegram = make_telegram()
    slow_embeddings["delay"] = 0.2
    # Абзацы по 400 символов не склеиваются: 5 абзацев — 5 фрагментов, 2 — 2.
    old = [f"старый {n} " + "я" * 390 for n in range(5)]
    new = [f"новый {n} " + "ю" * 390 for n in range(2)]

    await asyncio.gather(
        telegram.send_document("menu.txt", "\n\n".join(old).encode()),
        telegram.send_document("menu.txt", "\n\n".join(new).encode()),
    )

    texts = {item["text"] for item in store.retrieve_context(1, "q", top_k=10)}
    assert texts in ({*old}, {*new})  # без перемешанных фрагментов двух версий


@pytest.mark.asyncio
async def test_a_slow_question_of_one_user_does_not_stop_another_user(
    make_telegram, slow_embeddings
) -> None:
    telegram = make_telegram()
    await telegram.send_document("a.txt", DOC, user_id=1)
    slow_embeddings["delay"] = DELAY
    answered: list[float] = []

    async def slow_question() -> None:
        await telegram.send_text(QUESTION, user_id=1)

    async def quick_command() -> None:
        await asyncio.sleep(0.05)
        await telegram.send_text("/help", user_id=2)
        answered.append(time.perf_counter())

    started = time.perf_counter()
    await asyncio.gather(slow_question(), quick_command())

    assert answered[0] - started < DELAY  # /help не дождался чужого медленного вопроса
    assert get_history(1)  # а медленный вопрос при этом дошёл до конца
