"""Тесты сборки промпта для LLM."""

from app.llm_client import build_messages, format_source_block, format_source_context
from config import HISTORY_DISCLAIMER, SYSTEM_INSTRUCTION


def test_build_messages_contains_required_parts() -> None:
    history = [
        {"role": "user", "content": "Привет"},
        {"role": "assistant", "content": "Здравствуйте"},
    ]
    context_items = [
        {
            "text": "Курица с рисом и морковью — тушение в одной сковороде.",
            "filename": "kitchen_helper_knowledge_base_ru.txt",
            "chunk_index": 2,
            "page_number": None,
        }
    ]
    current_question = "Что приготовить из курицы, риса и моркови?"

    messages = build_messages(
        current_question,
        context_items,
        history=history,
        include_history=False,
    )

    assert messages[0]["role"] == "system"
    assert messages[0]["content"] == SYSTEM_INSTRUCTION
    assert "приоритет" in messages[0]["content"].lower()

    last = messages[-1]
    assert last["role"] == "user"
    assert "Document context:" in last["content"]
    assert "[Источник: kitchen_helper_knowledge_base_ru.txt" in last["content"]
    assert "Текущий вопрос, на который нужно ответить:" in last["content"]
    assert current_question in last["content"]
    assert HISTORY_DISCLAIMER not in last["content"]


def test_build_messages_includes_history_only_when_requested() -> None:
    history = [{"role": "user", "content": "Старый вопрос"}]
    messages = build_messages(
        "А если без духовки?",
        [],
        history=history,
        include_history=True,
        use_document_context=False,
    )
    assert len(messages) == 3
    assert "Conversation history:" in messages[1]["content"]
    assert HISTORY_DISCLAIMER in messages[1]["content"]
    assert "Старый вопрос" in messages[1]["content"]
    assert "Текущий вопрос, на который нужно ответить:" in messages[-1]["content"]


def test_build_messages_without_document_context() -> None:
    messages = build_messages(
        "Обычный вопрос",
        [],
        use_document_context=False,
    )
    assert messages[-1]["content"] == (
        "Текущий вопрос, на который нужно ответить: Обычный вопрос"
    )
    assert "Document context" not in messages[-1]["content"]


def test_format_source_block_with_page() -> None:
    block = format_source_block(
        {
            "text": "Правило одной посуды.",
            "filename": "kitchen_helper_recipe_rules_ru.pdf",
            "chunk_index": 1,
            "page_number": 2,
        }
    )
    assert "[Источник: kitchen_helper_recipe_rules_ru.pdf, страница 2, фрагмент 1]" in block


def test_system_prompt_requires_source_citation() -> None:
    assert "источник" in SYSTEM_INSTRUCTION.lower()


def test_prompt_requires_current_question_label() -> None:
    messages = build_messages("Новый вопрос", [])
    assert "Текущий вопрос, на который нужно ответить: Новый вопрос" in messages[-1]["content"]
