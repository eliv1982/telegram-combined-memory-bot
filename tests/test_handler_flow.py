"""Тест порядка обновления short memory."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from aiogram.enums import ChatType

from app.short_memory import reset_store


@pytest.mark.asyncio
async def test_current_question_not_in_history_before_prompt() -> None:
    reset_store()
    call_order: list[str] = []
    captured_history: list[dict] = []

    def track_get_history(user_id: int):
        call_order.append("get_history")
        return [{"role": "user", "content": "Что означает правило одной посуды?"}]

    def track_build_messages(**kwargs):
        call_order.append("build_messages")
        captured_history.extend(kwargs.get("history") or [])
        current = kwargs["current_question"]
        assert current == "Какие ограничения есть у Kitchen Helper?"
        assert all(
            msg.get("content") != current
            for msg in kwargs.get("history") or []
            if msg.get("role") == "user"
        )
        return [{"role": "user", "content": "prompt"}]

    def track_add_message(user_id: int, role: str, content: str):
        call_order.append(f"add_message:{role}")

    with (
        patch("bot.get_history", side_effect=track_get_history),
        patch("bot.build_messages", side_effect=track_build_messages),
        patch("bot.get_chat_response", return_value="Ответ про ограничения"),
        patch("bot.add_message", side_effect=track_add_message),
        patch("bot.vector_store") as mock_vs,
        patch("bot.is_memory_question", return_value=False),
        patch("bot.is_follow_up_question", return_value=False),
        patch("bot.build_retrieval_query", return_value="Какие ограничения есть у Kitchen Helper?"),
    ):
        mock_vs.has_documents.return_value = False
        mock_vs.retrieve_context.return_value = []

        from bot import handle_text_question

        message = MagicMock()
        message.text = "Какие ограничения есть у Kitchen Helper?"
        message.from_user.id = 1
        message.chat.type = ChatType.PRIVATE
        message.chat.do = AsyncMock(return_value=None)
        message.answer = AsyncMock(return_value=None)

        await handle_text_question(message)

    assert call_order.index("get_history") < call_order.index("build_messages")
    assert call_order.index("build_messages") < call_order.index("add_message:user")
    assert call_order.index("add_message:user") < call_order.index("add_message:assistant")
