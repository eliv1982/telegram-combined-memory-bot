"""Вопросы о самом диалоге: ответ из короткой памяти, без поиска, embeddings и LLM."""

import pytest

from app.routing import answer_memory_question, is_memory_question
from app.short_memory import get_history

DOC = "Основной канал связи станции — радиоканал Север-1.".encode("utf-8")
CHANNEL_Q = "Какой канал связи используется на станции?"


def test_is_memory_question_previous_question() -> None:
    assert is_memory_question("Какой был мой предыдущий вопрос?") is True
    assert is_memory_question("  какой   был   предыдущий   вопрос  ") is True


def test_is_memory_question_not_memory() -> None:
    assert is_memory_question(CHANNEL_Q) is False


def test_answer_returns_last_user_question() -> None:
    history = [
        {"role": "user", "content": "Как перезапустить спектрометр?"},
        {"role": "assistant", "content": "Держите кнопку питания."},
        {"role": "user", "content": CHANNEL_Q},
        {"role": "assistant", "content": "Радиоканал Север-1."},
    ]

    reply = answer_memory_question("Какой был мой предыдущий вопрос?", history)

    assert CHANNEL_Q in reply
    assert "Предыдущий вопрос был" in reply


def test_answer_with_empty_history() -> None:
    reply = answer_memory_question("Какой был мой предыдущий вопрос?", [])
    assert "не вижу предыдущих вопросов" in reply.lower()


def test_answer_lists_user_questions() -> None:
    history = [
        {"role": "user", "content": "Первый вопрос"},
        {"role": "assistant", "content": "Ответ 1"},
        {"role": "user", "content": "Второй вопрос"},
    ]

    reply = answer_memory_question("Перечисли мои вопросы", history)

    assert "1. «Первый вопрос»" in reply and "2. «Второй вопрос»" in reply


def test_answer_names_the_last_message_and_recap() -> None:
    history = [
        {"role": "user", "content": "Первый вопрос"},
        {"role": "assistant", "content": "Первый ответ"},
    ]

    assert "Первый ответ" in answer_memory_question("Что было в прошлом сообщении?", history)
    recap = answer_memory_question("О чём мы говорили?", history)
    assert "Первый вопрос" in recap and "Первый ответ" in recap
    assert "Kitchen" not in recap


# --- через настоящий бот ----------------------------------------------------------------


@pytest.mark.asyncio
async def test_memory_question_is_not_remembered_so_it_cannot_answer_itself(make_telegram) -> None:
    telegram = make_telegram()
    await telegram.send_document("station.txt", DOC)
    await telegram.send_text(CHANNEL_Q)

    await telegram.send_text("Какой был мой предыдущий вопрос?")
    await telegram.send_text("Какой был мой предыдущий вопрос?")
    await telegram.send_text("Перечисли мои вопросы")

    first, second, listing = telegram.texts[-3:]
    assert first == second  # раньше второй ответ называл сам вопрос о памяти
    assert CHANNEL_Q in first and "Какой был мой" not in first
    assert listing.count("«") == 1 and CHANNEL_Q in listing  # в списке только настоящий вопрос
    assert [m["content"] for m in get_history(1)][0] == CHANNEL_Q
    assert len(get_history(1)) == 2


@pytest.mark.asyncio
async def test_memory_question_does_not_touch_retrieval_embeddings_or_llm(
    make_telegram, embedding
) -> None:
    telegram = make_telegram()
    await telegram.send_document("station.txt", DOC)
    await telegram.send_text(CHANNEL_Q)
    embeddings_before = embedding.calls
    llm_before = len(telegram.llm.calls)
    api_before = len(telegram.session.api_calls)

    await telegram.send_text("Какой был мой предыдущий вопрос?")

    assert embedding.calls == embeddings_before
    assert len(telegram.llm.calls) == llm_before
    assert telegram.session.api_calls[api_before:] == ["sendMessage"]  # даже «печатает…» не нужно


@pytest.mark.asyncio
async def test_follow_up_after_a_memory_question_still_resolves_to_the_real_topic(make_telegram) -> None:
    telegram = make_telegram()
    await telegram.send_document("station.txt", DOC)
    await telegram.send_text(CHANNEL_Q)
    await telegram.send_text("Какой был мой предыдущий вопрос?")

    await telegram.send_text("А запасной?")

    prompt = telegram.llm.calls[-1]
    history_block = next(m["content"] for m in prompt if m["content"].startswith("Conversation history"))
    assert CHANNEL_Q in history_block
    assert "предыдущий вопрос" not in history_block
