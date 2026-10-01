"""Тесты сборки промпта для LLM."""

import pytest

from app.llm_client import build_messages, format_source_block, format_source_context
from config import HISTORY_DISCLAIMER, NO_ANSWER_MARKER, SYSTEM_INSTRUCTION

CONTEXT = [
    {
        "text": "Основной канал связи станции — радиоканал «Север-1».",
        "filename": "station_handbook.pdf",
        "chunk_index": 1,
        "page_number": 1,
    }
]
QUESTION = "Какой канал связи используется на станции?"


def test_build_messages_contains_required_parts() -> None:
    messages = build_messages(QUESTION, CONTEXT)

    assert messages[0] == {"role": "system", "content": SYSTEM_INSTRUCTION}
    last = messages[-1]
    assert last["role"] == "user"
    assert "Document context:" in last["content"]
    assert "[Источник: station_handbook.pdf, стр. 1, фрагмент 2]" in last["content"]
    assert "Север-1" in last["content"]
    assert f"Текущий вопрос, на который нужно ответить: {QUESTION}" in last["content"]
    assert HISTORY_DISCLAIMER not in last["content"]


def test_no_history_message_without_history() -> None:
    messages = build_messages(QUESTION, CONTEXT)

    assert len(messages) == 2
    assert not any("Conversation history" in m["content"] for m in messages)


def test_history_is_included_when_the_router_passes_it() -> None:
    history = ({"role": "user", "content": QUESTION}, {"role": "assistant", "content": "Север-1."})

    messages = build_messages("А запасной?", CONTEXT, history=history)

    assert len(messages) == 3
    assert messages[1]["content"].startswith("Conversation history:")
    assert HISTORY_DISCLAIMER in messages[1]["content"]
    assert QUESTION in messages[1]["content"]
    assert messages[-1]["content"].endswith("А запасной?")  # текущий вопрос последний


def test_building_a_prompt_without_found_fragments_is_refused() -> None:
    # Без фрагментов LLM не вызывается вовсе; промпт «из общих знаний» не собирается.
    with pytest.raises(ValueError):
        build_messages(QUESTION, [])


def test_source_block_numbers_fragments_from_one_and_shows_the_page() -> None:
    block = format_source_block(
        {"text": "Текст.", "filename": "equipment_guide.txt", "chunk_index": 0, "page_number": None}
    )
    assert block.startswith("[Источник: equipment_guide.txt, фрагмент 1]")

    with_page = format_source_block(CONTEXT[0])
    assert "стр. 1" in with_page


def test_context_joins_blocks() -> None:
    context = format_source_context(CONTEXT + CONTEXT)
    assert context.count("[Источник:") == 2


def test_system_prompt_grounds_the_model_and_defines_the_no_answer_marker() -> None:
    text = SYSTEM_INSTRUCTION.lower()
    assert "только по" in text and "свои знания не используй" in text
    assert NO_ANSWER_MARKER in SYSTEM_INSTRUCTION
    # Источники строит приложение: модель просят их не называть.
    assert "не называй источники" in text
    assert "kitchen" not in text
