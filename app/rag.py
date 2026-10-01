"""Конвейер ответа: маршрут → поиск → проверка доказательств → LLM → ответ с источниками.

Один вход для бота и для офлайн-оценки (evals/): оба проходят один и тот же код.
Блокирующие вызовы (Chroma, embeddings) уходят в поток, чтобы не вставать на event loop;
LLM — асинхронный.
"""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from enum import Enum
from typing import Any

from app.citations import Source, format_sources_footer, sources_from_chunks
from app.errors import UserFacingError
from app.llm_client import build_messages
from app.routing import HistoryMessage, Route, RoutingDecision, answer_memory_question, route_question
from app.short_memory import add_message
from app.vector_store import VectorStore
from config import NO_ANSWER_MARKER, TOP_K_CHUNKS

logger = logging.getLogger(__name__)

NO_DOCUMENTS_TEXT = (
    "Документы ещё не загружены. Отправьте файл TXT, PDF или DOCX — и я отвечу по нему."
)
NO_EVIDENCE_TEXT = "В загруженных документах нет ответа на этот вопрос."
EMPTY_ANSWER_TEXT = "Модель не вернула ответ. Попробуйте переформулировать вопрос."

# Если модель всё же написала свой список источников — он обрезается: показывается
# только тот, что построен по метаданным поиска.
_MODEL_SOURCES_RE = re.compile(r"^[\s*_#>\-]*(?:источники?|sources?)[\s*_]*:", re.IGNORECASE | re.MULTILINE)


class Outcome(str, Enum):
    MEMORY = "memory"  # вопрос о диалоге: без поиска и LLM
    NO_DOCUMENTS = "no_documents"  # у пользователя нет документов
    NO_EVIDENCE = "no_evidence"  # документы есть, подходящих фрагментов нет
    ANSWERED = "answered"  # фрагменты найдены, ответ дала модель


@dataclass(frozen=True)
class Reply:
    text: str  # ровно то, что видит пользователь
    outcome: Outcome
    decision: RoutingDecision
    answer: str = ""  # ответ модели без списка источников; для ANSWERED
    chunks: tuple[dict[str, Any], ...] = ()  # фрагменты, ушедшие в LLM
    sources: tuple[Source, ...] = ()


LlmCall = Callable[[list[dict[str, str]]], Awaitable[str]]


def _retrieve(store: VectorStore, user_id: int, query: str) -> tuple[bool, list[dict[str, Any]]]:
    """(есть ли у пользователя документы, релевантные фрагменты). Блокирующий."""
    if not store.has_documents(user_id):
        return False, []
    chunks = store.retrieve_context(
        user_id, query, top_k=TOP_K_CHUNKS, max_distance=store.max_distance
    )
    return True, chunks


def _strip_model_sources(answer: str) -> str:
    match = _MODEL_SOURCES_RE.search(answer)
    return (answer[: match.start()] if match else answer).strip()


async def answer_question(
    question: str,
    *,
    user_id: int,
    history: list[HistoryMessage],
    store: VectorStore,
    llm: LlmCall,
    before_llm: Callable[[], Awaitable[None]] | None = None,
) -> Reply:
    """Ответить на вопрос; history — состояние до него, в историю функция ничего не пишет."""
    current = question.strip()
    decision = route_question(current, history)

    if decision.route is Route.MEMORY:
        return Reply(answer_memory_question(current, history), Outcome.MEMORY, decision)

    has_documents, chunks = await asyncio.to_thread(
        _retrieve, store, user_id, decision.retrieval_query
    )
    logger.info(
        "route=%s reason=%s retrieval_query=%r documents=%s relevant_chunks=%d",
        decision.route.value,
        decision.reason,
        decision.retrieval_query,
        has_documents,
        len(chunks),
    )
    for chunk in chunks:
        logger.info(
            "retrieved: %s chunk=%s page=%s distance=%s",
            chunk.get("filename"),
            chunk.get("chunk_index"),
            chunk.get("page_number"),
            chunk.get("distance"),
        )
    if not has_documents:
        return Reply(NO_DOCUMENTS_TEXT, Outcome.NO_DOCUMENTS, decision)
    if not chunks:
        return Reply(NO_EVIDENCE_TEXT, Outcome.NO_EVIDENCE, decision)

    messages = build_messages(current, chunks, history=decision.context)
    if before_llm is not None:
        await before_llm()
    raw = await llm(messages)

    if NO_ANSWER_MARKER.lower() in raw.lower():
        return Reply(NO_EVIDENCE_TEXT, Outcome.NO_EVIDENCE, decision, chunks=tuple(chunks))
    answer = _strip_model_sources(raw)
    if not answer:
        raise UserFacingError(EMPTY_ANSWER_TEXT)

    sources = sources_from_chunks(chunks)
    return Reply(
        f"{answer}\n\n{format_sources_footer(sources)}",
        Outcome.ANSWERED,
        decision,
        answer=answer,
        chunks=tuple(chunks),
        sources=tuple(sources),
    )


def remember(user_id: int, question: str, reply: Reply) -> None:
    """Записать ход в короткую память — всё, кроме вопросов о самом диалоге.

    Вопрос «какой был мой предыдущий вопрос?» и ответ на него в историю не попадают:
    иначе повторный такой вопрос отвечал бы сам себе, а следующее уточнение
    опиралось бы на реплику о диалоге вместо темы.
    """
    if reply.outcome is Outcome.MEMORY:
        return
    add_message(user_id, "user", question.strip())
    add_message(user_id, "assistant", reply.answer or reply.text)
