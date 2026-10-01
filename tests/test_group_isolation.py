"""Состояние хранится по user_id, поэтому всё, что его читает или меняет, — только в личном чате."""

from unittest.mock import MagicMock

import pytest
import pytest_asyncio

import app.rag as rag
import bot
from app.short_memory import get_history
from bot import PRIVATE_ONLY_TEXT

USER = 42
GROUP_TYPES = ["group", "supergroup"]
PRIVATE_QUESTION = "Как варить борщ?"
PRIVATE_ANSWER = "Ответ из личного чата"


class Spies:
    """Счётчики всего, что читает/меняет состояние пользователя или стоит денег."""

    def __init__(self, store, embedding, telegram, monkeypatch: pytest.MonkeyPatch) -> None:
        self.embedding = embedding
        self.telegram = telegram
        self.calls = {
            "has_documents": MagicMock(wraps=store.has_documents),
            "retrieve_context": MagicMock(wraps=store.retrieve_context),
            "replace_document": MagicMock(wraps=store.replace_document),
            "get_history": MagicMock(wraps=bot.get_history),
            "add_message": MagicMock(wraps=rag.add_message),
            "clear_history": MagicMock(wraps=bot.clear_history),
            "answer_memory_question": MagicMock(wraps=rag.answer_memory_question),
            "build_messages": MagicMock(wraps=rag.build_messages),
        }
        for name in ("has_documents", "retrieve_context", "replace_document"):
            monkeypatch.setattr(store, name, self.calls[name])
        for name in ("get_history", "clear_history"):
            monkeypatch.setattr(bot, name, self.calls[name])
        for name in ("add_message", "answer_memory_question", "build_messages"):
            monkeypatch.setattr(rag, name, self.calls[name])
        self.embedding_calls_before = embedding.calls
        self.llm_calls_before = len(telegram.llm.calls)
        self.api_calls_before = len(telegram.session.api_calls)

    def assert_nothing_touched(self) -> None:
        assert {name: spy.call_count for name, spy in self.calls.items()} == dict.fromkeys(self.calls, 0)
        assert self.embedding.calls == self.embedding_calls_before
        assert len(self.telegram.llm.calls) == self.llm_calls_before
        # Единственное, что ушло в Telegram, — сам ответ: ни «печатает…», ни загрузок.
        assert self.telegram.session.api_calls[self.api_calls_before :] == ["sendMessage"]


@pytest_asyncio.fixture
async def private_session(make_telegram, store, embedding, monkeypatch: pytest.MonkeyPatch):
    """Пользователь в личном чате загрузил документ и накопил историю; затем включаются счётчики."""
    telegram = make_telegram(frozenset({USER}))
    telegram.llm.answer = PRIVATE_ANSWER
    await telegram.send_document("borsch.txt", "Борщ варят сорок минут: свёкла, капуста.".encode("utf-8"), user_id=USER)
    await telegram.send_text(PRIVATE_QUESTION, user_id=USER)
    history = get_history(USER)
    assert [m["content"] for m in history] == [PRIVATE_QUESTION, PRIVATE_ANSWER]
    assert store.has_documents(USER)

    spies = Spies(store, embedding, telegram, monkeypatch)
    sent_before = len(telegram.sent)
    return telegram, spies, history, sent_before


@pytest.mark.asyncio
@pytest.mark.parametrize("chat_type", GROUP_TYPES)
async def test_group_question_does_not_touch_documents_llm_or_history(
    private_session, chat_type: str
) -> None:
    telegram, spies, history, sent_before = private_session

    await telegram.send_text("Что в моих документах про борщ?", user_id=USER, chat_type=chat_type)

    assert telegram.texts[sent_before:] == [PRIVATE_ONLY_TEXT]
    assert PRIVATE_ANSWER not in telegram.texts[sent_before:]
    spies.assert_nothing_touched()
    assert get_history(USER) == history


@pytest.mark.asyncio
@pytest.mark.parametrize("chat_type", GROUP_TYPES)
async def test_group_memory_question_does_not_reveal_private_history(
    private_session, chat_type: str
) -> None:
    telegram, spies, history, sent_before = private_session

    await telegram.send_text("Какой был мой предыдущий вопрос?", user_id=USER, chat_type=chat_type)

    replies = telegram.texts[sent_before:]
    assert replies == [PRIVATE_ONLY_TEXT]
    assert PRIVATE_QUESTION not in replies[0]
    spies.assert_nothing_touched()
    assert get_history(USER) == history


@pytest.mark.asyncio
@pytest.mark.parametrize("chat_type", GROUP_TYPES)
async def test_group_clear_cannot_wipe_private_state(private_session, chat_type: str, store) -> None:
    telegram, spies, history, sent_before = private_session

    await telegram.send_text("/clear", user_id=USER, chat_type=chat_type)

    assert telegram.texts[sent_before:] == [PRIVATE_ONLY_TEXT]
    spies.assert_nothing_touched()
    assert get_history(USER) == history
    assert store.has_documents(USER)


@pytest.mark.asyncio
async def test_group_unknown_command_falls_through_to_the_same_guard(private_session) -> None:
    telegram, spies, history, sent_before = private_session

    await telegram.send_text("/whatever", user_id=USER, chat_type="supergroup")

    assert telegram.texts[sent_before:] == [PRIVATE_ONLY_TEXT]
    spies.assert_nothing_touched()
    assert get_history(USER) == history


@pytest.mark.asyncio
async def test_group_message_is_refused_without_an_allowlist_too(make_telegram, store, embedding) -> None:
    telegram = make_telegram()  # ALLOWED_USER_IDS не задан

    await telegram.send_text("Что в моих документах?", user_id=USER, chat_type="group")

    assert telegram.texts == [PRIVATE_ONLY_TEXT]
    assert telegram.llm.calls == []
    assert embedding.calls == 0
    assert get_history(USER) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("command", ["/start", "/help"])
async def test_informational_commands_still_work_in_a_group(private_session, command: str) -> None:
    telegram, spies, history, sent_before = private_session

    await telegram.send_text(command, user_id=USER, chat_type="supergroup")

    replies = telegram.texts[sent_before:]
    assert len(replies) == 1
    assert replies[0] != PRIVATE_ONLY_TEXT
    spies.assert_nothing_touched()
    assert get_history(USER) == history


# --- личный чат работает как раньше -------------------------------------------------------


@pytest.mark.asyncio
async def test_private_chat_is_unaffected_by_refused_group_attempts(private_session) -> None:
    telegram, spies, history, sent_before = private_session

    await telegram.send_text("Что в моих документах?", user_id=USER, chat_type="group")
    await telegram.send_text("Какой был мой предыдущий вопрос?", user_id=USER)

    assert telegram.texts[sent_before] == PRIVATE_ONLY_TEXT
    assert PRIVATE_QUESTION in telegram.texts[sent_before + 1]
    assert spies.calls["get_history"].call_count == 1
    assert spies.calls["answer_memory_question"].call_count == 1


@pytest.mark.asyncio
async def test_private_question_still_uses_documents_and_llm(private_session) -> None:
    telegram, spies, history, sent_before = private_session

    await telegram.send_text("Что в документе про борщ?", user_id=USER)

    (reply,) = telegram.texts[sent_before:]
    assert reply.startswith(PRIVATE_ANSWER) and "borsch.txt" in reply
    assert spies.calls["retrieve_context"].call_count == 1
    assert len(telegram.llm.calls) == spies.llm_calls_before + 1
    assert len(get_history(USER)) == len(history) + 2


@pytest.mark.asyncio
async def test_private_clear_still_clears_history_but_keeps_documents(private_session, store) -> None:
    telegram, spies, history, sent_before = private_session

    await telegram.send_text("/clear", user_id=USER)

    assert "Короткая память очищена" in telegram.texts[sent_before]
    assert spies.calls["clear_history"].call_count == 1
    assert get_history(USER) == []
    assert store.has_documents(USER)
