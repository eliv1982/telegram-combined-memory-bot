"""Тесты вопросов о короткой памяти диалога."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from aiogram.enums import ChatType

from app.question_utils import (
    answer_memory_question,
    is_memory_question,
)
from app.short_memory import reset_store


def test_is_memory_question_previous_question() -> None:
    assert is_memory_question("Какой был мой предыдущий вопрос?") is True
    assert is_memory_question("  какой   был   предыдущий   вопрос  ") is True


def test_is_memory_question_not_memory() -> None:
    assert is_memory_question("Какие ограничения есть у Kitchen Helper?") is False


def test_answer_memory_question_returns_last_user_question() -> None:
    history = [
        {"role": "user", "content": "Что приготовить из курицы и риса?"},
        {"role": "assistant", "content": "Курица с рисом на сковороде."},
        {"role": "user", "content": "Какие ограничения есть у Kitchen Helper?"},
        {"role": "assistant", "content": "Не заменяет врача."},
    ]
    reply = answer_memory_question("Какой был мой предыдущий вопрос?", history)
    assert "Какие ограничения есть у Kitchen Helper?" in reply
    assert "Предыдущий вопрос был" in reply


def test_answer_memory_question_empty_history() -> None:
    reply = answer_memory_question("Какой был мой предыдущий вопрос?", [])
    assert "не вижу предыдущих вопросов" in reply.lower()


def test_answer_memory_question_lists_user_questions() -> None:
    history = [
        {"role": "user", "content": "Первый вопрос"},
        {"role": "assistant", "content": "Ответ 1"},
        {"role": "user", "content": "Второй вопрос"},
    ]
    reply = answer_memory_question("Перечисли мои вопросы", history)
    assert "Первый вопрос" in reply
    assert "Второй вопрос" in reply


@pytest.mark.asyncio
async def test_memory_question_skips_retrieve_context() -> None:
    reset_store()
    call_order: list[str] = []

    with (
        patch("bot.get_history", return_value=[{"role": "user", "content": "Старый вопрос"}]),
        patch("bot.is_memory_question", return_value=True),
        patch("bot.answer_memory_question", return_value="Предыдущий вопрос был: «Старый вопрос».") as mock_answer,
        patch("bot.add_message") as mock_add,
        patch("bot.vector_store") as mock_vs,
        patch("bot.build_messages") as mock_build,
        patch("bot.get_chat_response") as mock_chat,
    ):
        mock_vs.retrieve_context.side_effect = lambda *a, **k: call_order.append("retrieve_context")

        from bot import handle_text_question

        message = MagicMock()
        message.text = "Какой был мой предыдущий вопрос?"
        message.from_user.id = 1
        message.chat.type = ChatType.PRIVATE
        message.answer = AsyncMock(return_value=None)

        await handle_text_question(message)

        mock_answer.assert_called_once()
        assert mock_answer.call_args[0][1] == [{"role": "user", "content": "Старый вопрос"}]
        mock_build.assert_not_called()
        mock_chat.assert_not_called()
        assert "retrieve_context" not in call_order
        assert mock_add.call_count == 2
