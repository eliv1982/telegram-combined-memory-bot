"""Клиент OpenAI: сборка промпта и генерация ответа."""

from __future__ import annotations

from typing import Any

from openai import OpenAI

from config import (
    HISTORY_DISCLAIMER,
    SYSTEM_INSTRUCTION,
    get_chat_model,
    get_openai_api_key,
)

_client: OpenAI | None = None


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(api_key=get_openai_api_key())
    return _client


def format_source_block(item: dict[str, Any]) -> str:
    """Сформировать блок контекста с меткой источника."""
    filename = item.get("filename", "документ")
    chunk_index = item.get("chunk_index", 0)
    header = f"[Источник: {filename}"
    page = item.get("page_number")
    if page is not None:
        header += f", страница {page}"
    header += f", фрагмент {chunk_index}]"
    return f"{header}\n{item.get('text', '')}"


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
    history: list[dict[str, str]] | None = None,
    include_history: bool = False,
    use_document_context: bool = True,
) -> list[dict[str, str]]:
    """
    Собрать messages: system → [history] → document context + current question.

    current_question всегда в отдельном блоке с явной пометкой приоритета.
    """
    messages: list[dict[str, str]] = [
        {"role": "system", "content": SYSTEM_INSTRUCTION},
    ]

    if include_history and history:
        messages.append(
            {
                "role": "user",
                "content": f"Conversation history:\n{format_history_block(history)}",
            }
        )

    answer_parts: list[str] = []

    if use_document_context and context_items:
        answer_parts.append(
            f"Document context:\n{format_source_context(context_items)}"
        )

    answer_parts.append(
        f"Текущий вопрос, на который нужно ответить: {current_question}"
    )

    messages.append({"role": "user", "content": "\n\n".join(answer_parts)})
    return messages


def get_chat_response(messages: list[dict[str, str]]) -> str:
    """Получить ответ модели."""
    response = _get_client().chat.completions.create(
        model=get_chat_model(),
        messages=messages,  # type: ignore[arg-type]
    )
    return (response.choices[0].message.content or "").strip()


def reset_client() -> None:
    """Сбросить клиент (для тестов)."""
    global _client
    _client = None
