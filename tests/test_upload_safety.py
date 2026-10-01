"""Безопасная загрузка: имя файла не становится путём, лимиты размера, личный чат."""

import asyncio
from pathlib import Path

import pytest

import bot
from app.uploads import DEFAULT_FILENAME, safe_display_filename
from config import MAX_DISPLAY_FILENAME_LENGTH

HOSTILE_NAMES = [
    "../../evil.txt",
    "..\\..\\evil.txt",
    "/etc/evil.txt",
    "C:\\Windows\\System32\\evil.txt",
    "C:evil.txt",
    "\\\\server\\share\\evil.txt",
    "a/b\\c/../evil.txt",
    "evil\x00.txt",
    "evil\u202e.txt",
]


@pytest.mark.parametrize("raw", HOSTILE_NAMES)
def test_display_name_loses_directories_and_control_characters(raw: str) -> None:
    assert safe_display_filename(raw) == "evil.txt"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, DEFAULT_FILENAME),
        ("", DEFAULT_FILENAME),
        ("..", DEFAULT_FILENAME),
        ("../", DEFAULT_FILENAME),
        ("/", DEFAULT_FILENAME),
        ("Борщ с мясом.docx", "Борщ с мясом.docx"),
        ("<i>x & y>.txt", "<i>x & y>.txt"),  # для показа как есть; экранирование не нужно
    ],
)
def test_display_name_keeps_ordinary_names(raw: str | None, expected: str) -> None:
    assert safe_display_filename(raw) == expected


def test_long_display_name_is_truncated_but_keeps_extension() -> None:
    name = safe_display_filename("я" * 500 + ".pdf")

    assert len(name) == MAX_DISPLAY_FILENAME_LENGTH
    assert name.endswith(".pdf")
    assert len(safe_display_filename("x." + "z" * 500)) <= MAX_DISPLAY_FILENAME_LENGTH


@pytest.mark.asyncio
@pytest.mark.parametrize("raw", HOSTILE_NAMES)
async def test_hostile_filename_never_reaches_the_filesystem(
    make_telegram, store, tmp_path: Path, raw: str
) -> None:
    telegram = make_telegram()

    await telegram.send_document(raw, "Рецепт борща.".encode("utf-8"))

    sandbox = tmp_path / "sandbox"
    (destination,) = telegram.download_destinations
    assert destination.parent.parent == sandbox  # своя временная папка внутри песочницы
    assert destination.name == "upload.txt"  # имя не зависит от клиента
    assert list(sandbox.iterdir()) == []  # исходник не хранится
    assert not [p for p in tmp_path.rglob("*evil*")]  # ничего с этим именем нигде нет

    (item,) = store.retrieve_context(1, "q")
    assert item["filename"] == "evil.txt"


@pytest.mark.asyncio
async def test_same_filename_from_two_users_cannot_overwrite_each_other(
    make_telegram, store
) -> None:
    telegram = make_telegram()

    await asyncio.gather(
        telegram.send_document("menu.txt", "Текст пользователя A".encode(), user_id=1),
        telegram.send_document("menu.txt", "Текст пользователя B".encode(), user_id=2),
    )

    first, second = telegram.download_destinations
    assert first != second
    assert [i["text"] for i in store.retrieve_context(1, "q")] == ["Текст пользователя A"]
    assert [i["text"] for i in store.retrieve_context(2, "q")] == ["Текст пользователя B"]


@pytest.mark.asyncio
@pytest.mark.parametrize("raw", ["virus.exe", "../../script.sh", "noextension", None, "a.txt.exe"])
async def test_unsupported_types_are_rejected_before_download(make_telegram, store, raw) -> None:
    telegram = make_telegram()

    await telegram.send_document(raw, b"data")

    assert "getFile" not in telegram.session.api_calls
    assert len(telegram.texts) == 1 and "не поддерживается" in telegram.texts[0]
    assert not store.has_documents(1)


@pytest.mark.asyncio
async def test_documents_are_accepted_only_in_private_chats(make_telegram, store) -> None:
    telegram = make_telegram()

    await telegram.send_document("menu.txt", b"text", chat_type="supergroup")

    assert "getFile" not in telegram.session.api_calls
    assert "личном чате" in telegram.texts[0]
    assert not store.has_documents(1)


@pytest.mark.asyncio
async def test_declared_oversize_is_rejected_before_download(make_telegram, store) -> None:
    telegram = make_telegram()

    # Файла такого размера нет: Telegram сообщает размер заранее, а мы его проверяем.
    await telegram.send_document("big.txt", b"x", file_size=bot.MAX_UPLOAD_BYTES + 1)

    assert "getFile" not in telegram.session.api_calls
    assert "слишком большой" in telegram.texts[0]
    assert not store.has_documents(1)


@pytest.mark.asyncio
async def test_upload_size_boundary(
    make_telegram, store, monkeypatch: pytest.MonkeyPatch
) -> None:
    limit = 100_000  # ASCII-текст такого размера укладывается и в лимиты текста и фрагментов
    monkeypatch.setattr(bot, "MAX_UPLOAD_BYTES", limit)
    telegram = make_telegram()

    await telegram.send_document("at_limit.txt", b"a" * limit)
    await telegram.send_document("over_limit.txt", b"a" * (limit + 1), file_size=limit)  # размер «солгал»
    await telegram.send_document("no_size.txt", b"a" * (limit + 1), file_size=None)

    assert "добавлен в базу знаний" in telegram.texts[0]
    assert all("слишком большой" in text for text in telegram.texts[1:])
    filenames = {i["filename"] for i in store.retrieve_context(1, "q", top_k=10)}
    assert filenames == {"at_limit.txt"}
