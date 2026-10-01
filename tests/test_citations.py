"""Источники строит приложение по метаданным найденных фрагментов, а не модель."""

import pytest

from app.citations import Source, format_sources_footer, sources_from_chunks

STATION_DOC = "Основной канал связи станции — радиоканал Север-1. Запасной канал — терминал Мост-2.".encode()
QUESTION = "Какой канал связи используется на станции?"


def _chunk(filename: str, index: int, page: int | None = None) -> dict:
    return {"filename": filename, "chunk_index": index, "page_number": page, "text": "т"}


def test_sources_keep_retrieval_order_and_drop_duplicates() -> None:
    chunks = [_chunk("b.txt", 2), _chunk("a.pdf", 0, 3), _chunk("b.txt", 2), _chunk("b.txt", 5)]

    sources = sources_from_chunks(chunks)

    assert sources == [Source("b.txt", 2), Source("a.pdf", 0, 3), Source("b.txt", 5)]


def test_locator_counts_fragments_from_one_and_shows_the_page_when_known() -> None:
    assert Source("a.txt", 0).locator == "фрагмент 1"
    assert Source("a.pdf", 4, 2).locator == "стр. 2, фрагмент 5"


def test_footer_lists_every_source_once() -> None:
    footer = format_sources_footer(sources_from_chunks([_chunk("a.pdf", 0, 1), _chunk("b.txt", 1)]))

    assert footer == "Источники:\n• a.pdf — стр. 1, фрагмент 1\n• b.txt — фрагмент 2"
    assert format_sources_footer([]) == ""


# --- через настоящий бот ----------------------------------------------------------------


@pytest.mark.asyncio
async def test_footer_comes_from_retrieval_metadata(make_telegram) -> None:
    telegram = make_telegram()
    await telegram.send_document("station.txt", STATION_DOC)
    telegram.llm.answer = "Основной канал — Север-1."

    await telegram.send_text(QUESTION)

    assert telegram.texts[-1] == "Основной канал — Север-1.\n\nИсточники:\n• station.txt — фрагмент 1"


@pytest.mark.asyncio
async def test_source_the_model_invents_is_cut_and_replaced_by_the_real_one(make_telegram) -> None:
    telegram = make_telegram()
    await telegram.send_document("station.txt", STATION_DOC)
    telegram.llm.answer = (
        "Основной канал — Север-1.\n\nИсточник: ghost_manual.pdf, страница 99\n"
        "**Источники:** secret.docx"
    )

    await telegram.send_text(QUESTION)

    reply = telegram.texts[-1]
    assert "ghost_manual" not in reply and "secret.docx" not in reply
    assert reply.endswith("Источники:\n• station.txt — фрагмент 1")
    assert reply.count("Источник") == 1  # только настоящая подпись


@pytest.mark.asyncio
async def test_only_retrieved_files_are_cited_when_the_user_has_several(make_telegram) -> None:
    telegram = make_telegram()
    await telegram.send_document("station.txt", STATION_DOC)
    await telegram.send_document("pool.txt", "Бассейн открыт с 8:00 до 20:00. Вход по абонементу.".encode())

    await telegram.send_text(QUESTION)

    reply = telegram.texts[-1]
    assert "station.txt" in reply and "pool.txt" not in reply


@pytest.mark.asyncio
async def test_several_contributing_fragments_are_listed_without_repeats(
    make_telegram, store
) -> None:
    telegram = make_telegram()
    await telegram.send_document("station.txt", STATION_DOC)
    # Абзацы по ~330 символов не склеиваются (два не помещаются в чанк), поэтому 3 абзаца — 3 фрагмента.
    paragraph = (
        "Канал связи станции, часть {n}. Дежурный связист проверяет канал связи каждые два часа "
        "и записывает результат проверки в журнал станции. Если канал связи не отвечает, "
        "дежурный сообщает об этом старшему смены и включает запасной канал связи станции. "
        "Результаты проверок хранятся в журнале связи один год и доступны старшему смены."
    )
    assert 2 * len(paragraph.format(n=0)) > 560
    long_doc = "\n\n".join(paragraph.format(n=n) for n in range(3))
    await telegram.send_document("long.txt", long_doc.encode())

    await telegram.send_text("Канал связи станции, часть?")

    footer = telegram.texts[-1].split("Источники:\n", 1)[1].splitlines()
    assert len(footer) == len(set(footer)) >= 2
    assert all(line.startswith("• ") for line in footer)


@pytest.mark.asyncio
async def test_no_answer_marker_gives_no_evidence_and_no_sources(make_telegram) -> None:
    from app.rag import NO_EVIDENCE_TEXT

    telegram = make_telegram()
    await telegram.send_document("station.txt", STATION_DOC)
    telegram.llm.answer = "NO_ANSWER"

    await telegram.send_text(QUESTION)

    assert telegram.texts[-1] == NO_EVIDENCE_TEXT
    assert "Источники" not in telegram.texts[-1]
