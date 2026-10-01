"""Конвейер целиком через настоящий бот: три состояния документов, уточнения и смена темы."""

from unittest.mock import MagicMock

import pytest

from app.rag import NO_DOCUMENTS_TEXT, NO_EVIDENCE_TEXT
from app.short_memory import get_history

STATION = "Основной канал связи станции — радиоканал Север-1. Запасной канал связи — спутниковый терминал Мост-2."
FIELD = "Минимальный состав полевой группы — 3 человека. В ночное время группа должна быть не меньше 4 человек."
EQUIPMENT = "Перезапуск спектрометра: удерживайте кнопку питания 5 секунд, затем подождите 30 секунд."

CHANNEL_Q = "Какой канал связи используется на станции?"
FIELD_Q = "Каков минимальный состав полевой группы?"
RESTART_Q = "Как перезапустить спектрометр?"


async def _with_documents(make_telegram, store, monkeypatch):
    telegram = make_telegram()
    await telegram.send_document("station.txt", STATION.encode())
    await telegram.send_document("field.txt", FIELD.encode())
    await telegram.send_document("equipment.txt", EQUIPMENT.encode())
    spy = MagicMock(wraps=store.retrieve_context)
    monkeypatch.setattr(store, "retrieve_context", spy)
    return telegram, spy


def _queries(spy: MagicMock) -> list[str]:
    return [call.args[1] for call in spy.call_args_list]


# --- три состояния ----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_no_documents_says_so_and_never_calls_the_model(make_telegram, embedding) -> None:
    telegram = make_telegram()

    await telegram.send_text(CHANNEL_Q)

    assert telegram.texts == [NO_DOCUMENTS_TEXT]
    assert telegram.llm.calls == []
    assert embedding.calls == 0
    assert "sendChatAction" not in telegram.session.api_calls


@pytest.mark.asyncio
async def test_documents_without_relevant_evidence_say_so_and_never_call_the_model(
    make_telegram,
) -> None:
    telegram = make_telegram()
    await telegram.send_document("station.txt", STATION.encode())
    telegram.session.sent.clear()

    await telegram.send_text("Как приготовить борщ?")

    assert telegram.texts == [NO_EVIDENCE_TEXT]
    assert telegram.llm.calls == []  # нерелевантные фрагменты в LLM не отправляются
    assert "sendChatAction" not in telegram.session.api_calls


@pytest.mark.asyncio
async def test_relevant_evidence_reaches_the_model_and_the_answer_gets_sources(
    make_telegram,
) -> None:
    telegram = make_telegram()
    await telegram.send_document("station.txt", STATION.encode())
    telegram.session.sent.clear()
    telegram.llm.answer = "Север-1."

    await telegram.send_text(CHANNEL_Q)

    (prompt,) = telegram.llm.calls
    assert "Север-1" in prompt[-1]["content"] and "[Источник: station.txt" in prompt[-1]["content"]
    assert telegram.session.api_calls.count("sendChatAction") == 1
    assert telegram.texts == ["Север-1.\n\nИсточники:\n• station.txt — фрагмент 1"]


@pytest.mark.asyncio
async def test_no_evidence_and_no_documents_turns_are_part_of_the_conversation(
    make_telegram,
) -> None:
    telegram = make_telegram()

    await telegram.send_text(CHANNEL_Q)

    assert [m["role"] for m in get_history(1)] == ["user", "assistant"]
    assert get_history(1)[0]["content"] == CHANNEL_Q


# --- уточнение и смена темы --------------------------------------------------------------


@pytest.mark.asyncio
async def test_follow_up_uses_the_previous_question_for_retrieval_and_the_prompt(
    make_telegram, store, monkeypatch
) -> None:
    telegram, spy = await _with_documents(make_telegram, store, monkeypatch)
    await telegram.send_text(CHANNEL_Q)

    await telegram.send_text("А запасной?")

    assert _queries(spy) == [CHANNEL_Q, f"{CHANNEL_Q}\nА запасной?"]
    prompt = telegram.llm.calls[-1]
    history_block = prompt[1]["content"]
    assert history_block.startswith("Conversation history:") and CHANNEL_Q in history_block
    assert "А запасной?" not in history_block  # текущего вопроса в истории нет
    assert prompt[-1]["content"].endswith("Текущий вопрос, на который нужно ответить: А запасной?")
    assert "Мост-2" in prompt[-1]["content"]


@pytest.mark.asyncio
async def test_new_standalone_question_does_not_inherit_the_previous_topic(
    make_telegram, store, monkeypatch
) -> None:
    telegram, spy = await _with_documents(make_telegram, store, monkeypatch)
    await telegram.send_text(FIELD_Q)

    await telegram.send_text(RESTART_Q)

    assert _queries(spy)[-1] == RESTART_Q  # ровно вопрос, без «группы» и «состава»
    prompt = telegram.llm.calls[-1]
    prompt_text = "\n".join(m["content"] for m in prompt)
    assert len(prompt) == 2  # system + вопрос: истории в промпте нет
    assert "Conversation history" not in prompt_text
    assert FIELD_Q not in prompt_text and "полевой группы" not in prompt_text
    assert "[Источник: equipment.txt" in prompt_text and "field.txt" not in prompt_text


@pytest.mark.asyncio
async def test_switch_that_opens_with_a_continuation_phrase_still_inherits_nothing(
    make_telegram, store, monkeypatch
) -> None:
    telegram, spy = await _with_documents(make_telegram, store, monkeypatch)
    await telegram.send_text(CHANNEL_Q)

    await telegram.send_text("А если спектрометр не отвечает?")  # «а если», но предмет назван сам

    assert _queries(spy)[-1] == "А если спектрометр не отвечает?"
    prompt = telegram.llm.calls[-1]
    prompt_text = "\n".join(m["content"] for m in prompt)
    assert len(prompt) == 2  # system + вопрос: истории в промпте нет
    assert "Conversation history" not in prompt_text
    assert CHANNEL_Q not in prompt_text and "Север-1" not in prompt_text
    assert "[Источник: equipment.txt" in prompt_text and "station.txt" not in prompt_text


@pytest.mark.asyncio
async def test_follow_up_after_a_topic_switch_follows_the_new_topic(
    make_telegram, store, monkeypatch
) -> None:
    telegram, spy = await _with_documents(make_telegram, store, monkeypatch)
    await telegram.send_text(FIELD_Q)
    await telegram.send_text(RESTART_Q)

    await telegram.send_text("А если он не включается?")

    assert _queries(spy)[-1] == f"{RESTART_Q}\nА если он не включается?"
    history_block = telegram.llm.calls[-1][1]["content"]
    assert RESTART_Q in history_block and FIELD_Q not in history_block


# --- история ----------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_history_stores_the_answer_without_the_sources_footer(make_telegram) -> None:
    telegram = make_telegram()
    await telegram.send_document("station.txt", STATION.encode())
    telegram.llm.answer = "Север-1."

    await telegram.send_text(CHANNEL_Q)

    assert get_history(1) == [
        {"role": "user", "content": CHANNEL_Q},
        {"role": "assistant", "content": "Север-1."},
    ]


@pytest.mark.asyncio
async def test_the_current_question_is_recorded_only_after_the_reply_was_sent(
    make_telegram,
) -> None:
    telegram = make_telegram()
    await telegram.send_document("station.txt", STATION.encode())
    telegram.session.failures["sendMessage"] = ConnectionError("telegram unreachable")

    await telegram.send_text(CHANNEL_Q)

    assert get_history(1) == []  # ответ не дошёл — хода в памяти нет


@pytest.mark.asyncio
async def test_two_users_never_see_each_others_documents_or_history(make_telegram) -> None:
    telegram = make_telegram()
    await telegram.send_document("station.txt", STATION.encode(), user_id=1)
    await telegram.send_document("pool.txt", "Бассейн открыт с 8:00 до 20:00.".encode(), user_id=2)

    await telegram.send_text(CHANNEL_Q, user_id=1)
    await telegram.send_text("Когда открыт бассейн?", user_id=2)
    await telegram.send_text(CHANNEL_Q, user_id=2)

    prompt_one, prompt_two = (call[-1]["content"] for call in telegram.llm.calls)
    assert "station.txt" in prompt_one and "pool.txt" not in prompt_one
    assert "pool.txt" in prompt_two and "station.txt" not in prompt_two
    assert telegram.texts[-1] == NO_EVIDENCE_TEXT  # документ пользователя 1 для пользователя 2 невидим
    assert [m["content"] for m in get_history(1) if m["role"] == "user"] == [CHANNEL_Q]
