"""Необязательный allowlist: разбор настройки и то, что чужие пользователи ничего не запускают."""

from unittest.mock import MagicMock

import pytest

import bot
from app.access import ACCESS_DENIED_TEXT
from config import get_allowed_user_ids, parse_allowed_user_ids

AUTHORIZED = 42
STRANGER = 7


# --- разбор настройки ---------------------------------------------------------------------


@pytest.mark.parametrize("raw", [None, "", "   "])
def test_unset_or_blank_allowlist_means_open_bot(raw: str | None) -> None:
    assert parse_allowed_user_ids(raw) == frozenset()


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("42", {42}),
        ("42,7", {42, 7}),
        (" 42 , 7 ,", {42, 7}),  # пробелы и хвостовая запятая допустимы
        ("42,42", {42}),
    ],
)
def test_valid_allowlist_is_parsed(raw: str, expected: set[int]) -> None:
    assert parse_allowed_user_ids(raw) == frozenset(expected)


@pytest.mark.parametrize(
    "raw",
    ["abc", "42;7", "42 7", "-5", "0", "1.5", "@username", "١٢٣", "42,abc", ",", ",,", "12345678901234567890x"],
)
def test_malformed_allowlist_fails_instead_of_silently_opening_the_bot(raw: str) -> None:
    with pytest.raises(ValueError, match="ALLOWED_USER_IDS"):
        parse_allowed_user_ids(raw)


def test_allowlist_is_read_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ALLOWED_USER_IDS", raising=False)
    assert get_allowed_user_ids() == frozenset()

    monkeypatch.setenv("ALLOWED_USER_IDS", "42,7")
    assert get_allowed_user_ids() == frozenset({42, 7})

    monkeypatch.setenv("ALLOWED_USER_IDS", "oops")
    with pytest.raises(ValueError):
        get_allowed_user_ids()


# --- поведение бота -----------------------------------------------------------------------


def _spy_on_expensive_work(store, monkeypatch: pytest.MonkeyPatch) -> dict[str, MagicMock]:
    """Счётчики всего, что стоит денег или трогает данные."""
    spies = {
        "chunk_document": MagicMock(wraps=bot.chunk_document),
        "has_documents": MagicMock(wraps=store.has_documents),
        "retrieve_context": MagicMock(wraps=store.retrieve_context),
        "replace_document": MagicMock(wraps=store.replace_document),
    }
    monkeypatch.setattr(bot, "chunk_document", spies["chunk_document"])
    for name in ("has_documents", "retrieve_context", "replace_document"):
        monkeypatch.setattr(store, name, spies[name])
    return spies


@pytest.mark.asyncio
async def test_authorized_user_gets_full_service(make_telegram, store) -> None:
    telegram = make_telegram(frozenset({AUTHORIZED}))

    await telegram.send_document("menu.txt", "Борщ варят сорок минут.".encode("utf-8"), user_id=AUTHORIZED)
    await telegram.send_text("Как варить борщ?", user_id=AUTHORIZED)

    assert "добавлен в базу знаний" in telegram.texts[0]
    assert telegram.texts[1].startswith(telegram.llm.answer)
    assert len(telegram.llm.calls) == 1
    assert store.has_documents(AUTHORIZED)


@pytest.mark.asyncio
async def test_stranger_reaches_no_parsing_embedding_retrieval_or_llm(
    make_telegram, store, embedding, monkeypatch: pytest.MonkeyPatch
) -> None:
    telegram = make_telegram(frozenset({AUTHORIZED}))
    spies = _spy_on_expensive_work(store, monkeypatch)

    await telegram.send_document("menu.txt", "Борщ варят сорок минут.".encode("utf-8"), user_id=STRANGER)
    await telegram.send_text("Как варить борщ?", user_id=STRANGER)
    await telegram.send_text("/start", user_id=STRANGER)
    await telegram.send_text("/clear", user_id=STRANGER)

    assert telegram.texts == [ACCESS_DENIED_TEXT] * 4
    assert telegram.llm.calls == []
    assert embedding.calls == 0
    assert {name: spy.call_count for name, spy in spies.items()} == dict.fromkeys(spies, 0)
    assert not {"getFile", "download", "sendChatAction"} & set(telegram.session.api_calls)
    assert not store.has_documents(STRANGER)


@pytest.mark.asyncio
async def test_message_without_sender_is_denied_when_allowlist_is_set(make_telegram) -> None:
    telegram = make_telegram(frozenset({AUTHORIZED}))

    await telegram.send_text("Как варить борщ?", user_id=None)

    assert telegram.texts == [ACCESS_DENIED_TEXT]
    assert telegram.llm.calls == []


@pytest.mark.asyncio
async def test_without_allowlist_the_bot_stays_open(make_telegram) -> None:
    telegram = make_telegram()  # ALLOWED_USER_IDS не задан

    await telegram.send_document("menu.txt", "Борщ варят сорок минут.".encode("utf-8"), user_id=STRANGER)
    await telegram.send_text("Как варить борщ?", user_id=STRANGER)

    assert ACCESS_DENIED_TEXT not in telegram.texts
    assert telegram.texts[1].startswith(telegram.llm.answer)


@pytest.mark.asyncio
async def test_authorized_user_still_cannot_upload_from_a_group(make_telegram, store) -> None:
    telegram = make_telegram(frozenset({AUTHORIZED}))

    await telegram.send_document(
        "menu.txt", b"text", user_id=AUTHORIZED, chat_type="supergroup"
    )

    assert "личном чате" in telegram.texts[0]
    assert "getFile" not in telegram.session.api_calls
    assert not store.has_documents(AUTHORIZED)
