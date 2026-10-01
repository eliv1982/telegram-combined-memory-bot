"""Произвольный текст (ответы модели, имена файлов) не должен ломать доставку в Telegram."""

import re

import pytest

import bot
from app.rag import EMPTY_ANSWER_TEXT

QUESTION = "Сколько варить борщ?"  # находит документ ниже, поэтому доходит до LLM

UNSAFE_TEXTS = [
    "<5 минут & потом >10",
    "<b>не закрыто",
    "<script>alert(1)</script> &amp; &lt;",
    "*звёздочки* _подчёркивания_ `код` [ссылка](http://example.com)",
]


async def _telegram_with_document(make_telegram):
    telegram = make_telegram()
    await telegram.send_document("borsch.txt", "Борщ варят сорок минут.".encode("utf-8"))
    telegram.session.sent.clear()
    return telegram


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", UNSAFE_TEXTS)
async def test_model_answer_is_delivered_verbatim_as_plain_text(make_telegram, answer: str) -> None:
    telegram = await _telegram_with_document(make_telegram)
    telegram.llm.answer = answer

    await telegram.send_text(QUESTION)

    (sent,) = telegram.sent
    assert sent.text.startswith(answer.strip())  # дальше только список источников
    assert sent.parse_mode is None  # без разметки Telegram не разбирает <, > и &


@pytest.mark.asyncio
async def test_filename_with_html_metacharacters_is_shown_as_plain_text(
    make_telegram, store
) -> None:
    telegram = make_telegram()
    filename = '<i>Борщ & "суп" >10 <u onclick=1>.txt'

    await telegram.send_document(filename, "Текст".encode("utf-8"))

    (sent,) = telegram.sent
    assert filename in sent.text
    assert sent.parse_mode is None
    (item,) = store.retrieve_context(1, "q")
    assert item["filename"] == filename


@pytest.mark.asyncio
async def test_error_replies_are_plain_text_too(make_telegram) -> None:
    telegram = make_telegram()

    await telegram.send_document("<b>x</b> & y.exe", b"data")

    assert all(sent.parse_mode is None for sent in telegram.sent)
    assert "не поддерживается" in telegram.texts[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("command", ["/start", "/help"])
async def test_static_help_texts_are_valid_html(make_telegram, command: str) -> None:
    telegram = make_telegram()

    await telegram.send_text(command)

    (sent,) = telegram.sent
    assert sent.parse_mode == "HTML"
    # Единственная разметка — парные <b>…</b>; других <, > и & в тексте нет.
    assert sent.text.count("<b>") == sent.text.count("</b>") > 0
    assert not re.search(r"[<>&]", sent.text.replace("<b>", "").replace("</b>", ""))


@pytest.mark.asyncio
async def test_long_answer_is_split_without_losing_text(make_telegram) -> None:
    telegram = await _telegram_with_document(make_telegram)
    telegram.llm.answer = "".join(f"{n:05d} " for n in range(1500))  # 9000 символов

    await telegram.send_text(QUESTION)

    assert len(telegram.texts) == 3
    assert all(len(text) <= bot.TELEGRAM_MESSAGE_LIMIT for text in telegram.texts)
    full = "".join(telegram.texts)
    assert full.startswith(telegram.llm.answer.strip())
    assert full.endswith("• borsch.txt — фрагмент 1")  # источники не потерялись при разбиении


@pytest.mark.asyncio
async def test_empty_model_answer_gets_a_message_instead_of_a_failed_send(make_telegram) -> None:
    telegram = await _telegram_with_document(make_telegram)
    telegram.llm.answer = ""

    await telegram.send_text(QUESTION)

    assert telegram.texts == [EMPTY_ANSWER_TEXT]
