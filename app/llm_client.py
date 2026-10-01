"""Клиент OpenAI: сборка промпта и генерация ответа."""

from __future__ import annotations

from typing import Any

from openai import AsyncOpenAI

from app.citations import Source
from config import (
    HISTORY_DISCLAIMER,
    OPENAI_MAX_RETRIES,
    OPENAI_TIMEOUT_SECONDS,
    SYSTEM_INSTRUCTION,
    get_chat_model,
    get_openai_api_key,
)

_client: AsyncOpenAI | None = None


def _get_client() -> AsyncOpenAI:
    global _client
    if _client is None:
        _client = AsyncOpenAI(
            api_key=get_openai_api_key(),
            timeout=OPENAI_TIMEOUT_SECONDS,
            max_retries=OPENAI_MAX_RETRIES,
        )
    return _client


def format_source_block(item: dict[str, Any]) -> str:
    """Блок контекста: метка фрагмента нужна модели, чтобы различать фрагменты."""
    source = Source(
        filename=item.get("filename", "документ"),
        chunk_index=int(item.get("chunk_index", 0)),
        page=item.get("page_number"),
    )
    return f"[Источник: {source.filename}, {source.locator}]\n{item.get('text', '')}"


def format_source_context(context_items: list[dict[str, Any]] | list[str]) -> str:
    """Собрать source-aware контекст из найденных фрагментов."""
    if not context_items:
        return ""

    if isinstance(context_items[0], str):
        return "\n\n".join(str(item) for item in context_items)

    blocks = [format_source_block(item) for item in context_items]  # type: ignore[arg-type]
    return "\n\n".join(blocks)


def format_history_block(history: list[dict[str, str]]) -> str:
    """Отформатировать историю диалога с дисклеймером."""
    lines = [HISTORY_DISCLAIMER, ""]
    for message in history:
        role_label = "Пользователь" if message.get("role") == "user" else "Ассистент"
        lines.append(f"{role_label}: {message.get('content', '')}")
    return "\n".join(lines)


def build_messages(
    current_question: str,
    context_items: list[dict[str, Any]] | list[str],
    *,
    history: list[dict[str, str]] | tuple[dict[str, str], ...] = (),
) -> list[dict[str, str]]:
    """
    Собрать messages: system → [history] → document context + current question.

    Вызывается только когда фрагменты найдены: без них LLM не вызывается вовсе.
    history — уже отобранный роутером минимум для уточнения; у самостоятельного вопроса
    он пуст, и истории в промпте нет. current_question всегда в отдельном блоке с явной
    пометкой приоритета.
    """
    if not context_items:
        raise ValueError("build_messages требует найденные фрагменты документов")

    messages: list[dict[str, str]] = [
        {"role": "system", "content": SYSTEM_INSTRUCTION},
    ]

    if history:
        messages.append(
            {
                "role": "user",
                "content": f"Conversation history:\n{format_history_block(list(history))}",
            }
        )

    messages.append(
        {
            "role": "user",
            "content": (
                f"Document context:\n{format_source_context(context_items)}\n\n"
                f"Текущий вопрос, на который нужно ответить: {current_question}"
            ),
        }
    )
    return messages


async def get_chat_response(messages: list[dict[str, str]]) -> str:
    """Получить ответ модели (асинхронно, с timeout из конфига)."""
    response = await _get_client().chat.completions.create(
        model=get_chat_model(),
        messages=messages,  # type: ignore[arg-type]
    )
    return (response.choices[0].message.content or "").strip()


def reset_client() -> None:
    """Сбросить клиент (для тестов)."""
    global _client
    _client = None
