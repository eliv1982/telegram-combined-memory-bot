"""Внутренние сбои не раскрываются пользователю, но подробно попадают в лог.

В каждое место отказа подставляется исключение с «секретом» в тексте: ключ, путь,
ответ провайдера. Пользователь должен получить только заранее написанное сообщение.
"""

from pathlib import Path

import pytest

import bot
from app.short_memory import get_history
from app.vector_store import VectorStore
from evals.embedding import LexicalEmbedding
from support import FailingEmbedding

SECRET = "sk-proj-LEAKED-KEY /home/owner/.env C:\\Users\\owner\\data\\chroma Traceback"
DOC = "Рецепт борща: свёкла, капуста, мясо.".encode("utf-8")
QUESTION = "Какой рецепт борща?"  # находит DOC, поэтому доходит до LLM


def _assert_no_leak(telegram, caplog: pytest.LogCaptureFixture, *, expected: str) -> None:
    assert telegram.texts == [expected]
    assert "sk-proj" not in expected and "owner" not in expected
    assert SECRET not in "\n".join(telegram.texts)
    # Для диагностики подробности остаются на сервере.
    assert SECRET in caplog.text


async def _with_indexed_document(telegram) -> None:
    await telegram.send_document("menu.txt", DOC)
    telegram.session.sent.clear()


@pytest.mark.asyncio
async def test_llm_failure_is_generic_and_logged(
    make_telegram, caplog: pytest.LogCaptureFixture
) -> None:
    telegram = make_telegram()
    await _with_indexed_document(telegram)
    telegram.llm.error = RuntimeError(SECRET)

    await telegram.send_text(QUESTION)

    _assert_no_leak(telegram, caplog, expected=bot.GENERIC_ERROR_TEXT)
    assert get_history(1) == []  # неудачный ход не попадает в историю


@pytest.mark.asyncio
async def test_retrieval_failure_is_generic_and_logged(
    make_telegram, store: VectorStore, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    telegram = make_telegram()
    await _with_indexed_document(telegram)

    def broken(*args, **kwargs):
        raise RuntimeError(SECRET)

    monkeypatch.setattr(store, "retrieve_context", broken)

    await telegram.send_text(QUESTION)

    _assert_no_leak(telegram, caplog, expected=bot.GENERIC_ERROR_TEXT)
    assert telegram.llm.calls == []


@pytest.mark.asyncio
async def test_failure_to_send_the_error_reply_does_not_crash_the_handler(
    make_telegram, caplog: pytest.LogCaptureFixture
) -> None:
    telegram = make_telegram()
    await _with_indexed_document(telegram)
    telegram.llm.error = RuntimeError(SECRET)
    telegram.session.failures["sendMessage"] = ConnectionError("telegram unreachable")

    await telegram.send_text(QUESTION)  # не должен бросить исключение

    assert "Не удалось отправить сообщение об ошибке" in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["getFile", "download"])
async def test_telegram_download_failure_is_generic_and_logged(
    make_telegram, store: VectorStore, caplog: pytest.LogCaptureFixture, stage: str
) -> None:
    telegram = make_telegram()
    telegram.session.failures[stage] = RuntimeError(SECRET)

    await telegram.send_document("menu.txt", DOC)

    _assert_no_leak(telegram, caplog, expected=bot.GENERIC_ERROR_TEXT)
    assert not store.has_documents(1)


@pytest.mark.asyncio
async def test_unexpected_parser_failure_gets_a_stable_message(
    make_telegram, store: VectorStore, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    telegram = make_telegram()

    def broken(*args, **kwargs):
        raise RuntimeError(SECRET)

    monkeypatch.setattr(bot, "chunk_document", broken)

    await telegram.send_document("menu.txt", DOC)

    _assert_no_leak(telegram, caplog, expected=bot.FILE_PARSE_ERROR_TEXT)
    assert not store.has_documents(1)


@pytest.mark.asyncio
@pytest.mark.parametrize("filename", ["broken.pdf", "broken.docx"])
async def test_corrupt_files_get_a_stable_message_without_paths(
    make_telegram, store: VectorStore, filename: str
) -> None:
    telegram = make_telegram()

    await telegram.send_document(filename, b"this is not a real document")

    assert telegram.texts == [bot.FILE_PARSE_ERROR_TEXT]
    assert "docbot_" not in telegram.texts[0] and "upload" not in telegram.texts[0]
    assert not store.has_documents(1)


@pytest.mark.asyncio
async def test_embedding_failure_during_upload_is_generic_and_keeps_the_old_version(
    make_telegram, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    failing_store = VectorStore(
        persist_directory=tmp_path / "failing",
        embedding_function=FailingEmbedding("СЛОМАТЬ", RuntimeError(SECRET)),
        embed_model="stub-embed",
    )
    monkeypatch.setattr(bot, "vector_store", failing_store)
    telegram = make_telegram()
    await _with_indexed_document(telegram)

    await telegram.send_document("menu.txt", "СЛОМАТЬ новая версия".encode("utf-8"))

    _assert_no_leak(telegram, caplog, expected=bot.GENERIC_ERROR_TEXT)
    (item,) = failing_store.retrieve_context(1, "q")
    assert item["text"] == DOC.decode("utf-8")


@pytest.mark.asyncio
async def test_index_built_with_another_embedding_dimension_gives_no_chroma_internals(
    make_telegram, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    # Индекс создан 8-мерными векторами, а модель теперь выдаёт 16-мерные.
    path = tmp_path / "mismatch"
    VectorStore(
        persist_directory=path, embedding_function=LexicalEmbedding(dim=8), embed_model="same-name"
    ).replace_document(1, "old.txt", [{"text": "старый", "chunk_index": 0}])
    mismatched = VectorStore(
        persist_directory=path, embedding_function=LexicalEmbedding(dim=16), embed_model="same-name"
    )
    monkeypatch.setattr(bot, "vector_store", mismatched)
    telegram = make_telegram()

    await telegram.send_document("menu.txt", DOC)
    await telegram.send_text("Что приготовить?")

    assert telegram.texts == [bot.GENERIC_ERROR_TEXT, bot.GENERIC_ERROR_TEXT]
    assert "dimension" not in "".join(telegram.texts).lower()
    assert "dimension" in caplog.text.lower()  # причина понятна из лога


@pytest.mark.asyncio
async def test_validation_errors_are_shown_to_the_user_verbatim(make_telegram, store) -> None:
    telegram = make_telegram()

    await telegram.send_document("empty.txt", b"   \n\n  ")

    assert telegram.texts == ["Файл пустой или не содержит извлекаемого текста."]
    assert not store.has_documents(1)
