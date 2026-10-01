"""Декодирование TXT: UTF-8, UTF-8 с BOM, запасной cp1251; нечитаемое — понятная ошибка."""

from pathlib import Path

import pytest

from app.document_loader import UNREADABLE_TEXT_ERROR, chunk_document
from app.errors import UserFacingError
from app.vector_store import VectorStore

TEXT = "Основной канал связи — радиоканал «Север-1». Запасной — терминал «Мост-2»."


def _chunks_text(path: Path) -> str:
    return "\n".join(c["text"] for c in chunk_document(path, path.name))


def test_utf8_text_is_read_as_is(tmp_path: Path) -> None:
    path = tmp_path / "a.txt"
    path.write_bytes(TEXT.encode("utf-8"))

    assert _chunks_text(path) == TEXT


def test_utf8_bom_is_removed(tmp_path: Path) -> None:
    path = tmp_path / "bom.txt"
    path.write_bytes(b"\xef\xbb\xbf" + TEXT.encode("utf-8"))

    text = _chunks_text(path)

    assert text == TEXT and "﻿" not in text


def test_windows_1251_text_is_decoded_as_cyrillic(tmp_path: Path) -> None:
    path = tmp_path / "old.txt"
    path.write_bytes("Основной канал связи — Север-1.\nЗапасной — Мост-2.".encode("cp1251"))

    text = _chunks_text(path)

    assert "Основной канал связи — Север-1." in text and "Запасной — Мост-2." in text
    assert "�" not in text


def test_crlf_and_cr_line_endings_are_handled(tmp_path: Path) -> None:
    path = tmp_path / "crlf.txt"
    path.write_bytes("# Связь\r\n\r\nКанал Север-1.\r\n".encode("utf-8"))

    chunks = chunk_document(path, "crlf.txt")

    assert chunks[0]["section_title"] == "Связь" and "\r" not in chunks[0]["text"]


@pytest.mark.parametrize(
    "payload",
    [
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x01\x00",  # бинарный файл с расширением .txt
        "Текст".encode("utf-16"),  # UTF-16 с BOM: внутри нулевые байты
        bytes(range(256)) * 4,  # случайные байты
        b"abc \x98 def",  # 0x98 не определён в cp1251 и не валиден в UTF-8
        "Хороший текст � с уже испорченным символом".encode("utf-8"),
    ],
    ids=["png", "utf16", "all-bytes", "undefined-cp1251-byte", "replacement-char-in-file"],
)
def test_unreadable_text_fails_clearly_instead_of_indexing_garbage(tmp_path: Path, payload: bytes) -> None:
    path = tmp_path / "bad.txt"
    path.write_bytes(payload)

    with pytest.raises(UserFacingError) as error:
        chunk_document(path, "bad.txt")

    assert str(error.value) == UNREADABLE_TEXT_ERROR
    assert "UTF-8" in UNREADABLE_TEXT_ERROR and "1251" in UNREADABLE_TEXT_ERROR


# --- через бот: ничего не попадает в индекс ----------------------------------------------


@pytest.mark.asyncio
async def test_bot_accepts_cp1251_and_bom_uploads(make_telegram, store: VectorStore) -> None:
    telegram = make_telegram()

    await telegram.send_document("old.txt", "Канал связи — Север-1.".encode("cp1251"))
    await telegram.send_document("bom.txt", b"\xef\xbb\xbf" + "Канал связи — Мост-2.".encode("utf-8"))

    assert all("добавлен в базу знаний" in text for text in telegram.texts)
    texts = {i["filename"]: i["text"] for i in store.retrieve_context(1, "канал", top_k=10)}
    assert texts == {"old.txt": "Канал связи — Север-1.", "bom.txt": "Канал связи — Мост-2."}


@pytest.mark.asyncio
async def test_bot_rejects_unreadable_text_with_a_clear_message_and_indexes_nothing(
    make_telegram, store: VectorStore
) -> None:
    telegram = make_telegram()

    await telegram.send_document("broken.txt", b"\x00\x01\x02 binary \xff\xfe")

    assert telegram.texts == [UNREADABLE_TEXT_ERROR]
    assert not store.has_documents(1)
