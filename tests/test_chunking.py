"""Тесты разбиения текста на чанки."""

from pathlib import Path

import pytest
from docx import Document

from app.document_loader import chunk_document, chunk_text
from config import CHUNK_SIZE

MIN_SIZE = CHUNK_SIZE // 3


def _write(tmp_path: Path, text: str, name: str = "doc.txt") -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def test_chunk_text_splits_long_text() -> None:
    chunks = chunk_text("а" * 2500, chunk_size=550, overlap=90)

    assert len(chunks) > 1
    assert all(len(chunk) <= 600 for chunk in chunks)


def test_chunk_text_returns_single_chunk_for_short_text() -> None:
    chunks = chunk_text("Короткий текст.", chunk_size=550, overlap=90)

    assert chunks == ["Короткий текст."]


def test_chunk_text_empty() -> None:
    assert chunk_text("   ") == []


def test_chunk_text_multiple_sections() -> None:
    text = (
        "## Связь\n\n"
        + ("Канал связи проверяют каждые два часа. " * 20)
        + "\n\n## Снаряжение\n\n"
        + ("Каждая группа берёт запасные батареи и аптечку. " * 20)
    )

    chunks = chunk_text(text, chunk_size=550, overlap=90)

    assert len(chunks) >= 2
    assert chunks[0].startswith("Связь")


# --- нумерация не режет текст на обломки -------------------------------------------------


NUMBERED_SECTION = (
    "## Перезапуск\n\n"
    "Перезапуск нужен, если прибор завис:\n"
    "1. Сохраните текущее измерение.\n"
    "2. Удерживайте кнопку питания 5 секунд.\n"
    "3. Подождите 30 секунд.\n"
    "4. Включите прибор.\n"
)


def test_numbered_list_stays_in_one_chunk_with_its_heading_and_lead_in() -> None:
    (chunk,) = chunk_text(NUMBERED_SECTION)

    assert chunk.startswith("Перезапуск")
    for fragment in ("завис:", "1. Сохраните", "2. Удерживайте", "3. Подождите", "4. Включите"):
        assert fragment in chunk


def test_numbered_items_of_a_long_list_are_split_by_size_not_one_per_item(tmp_path: Path) -> None:
    items = "\n".join(f"{n}. Выполните шаг номер {n} и запишите результат в журнал." for n in range(1, 31))

    chunks = chunk_document(_write(tmp_path, items), "steps.txt")

    assert len(chunks) < 10  # не 30 обломков по пункту
    assert all(len(c["text"]) >= MIN_SIZE for c in chunks[:-1])
    assert "1. Выполните" in chunks[0]["text"]


def test_isolated_numbered_line_is_a_section_heading_but_list_items_are_not(tmp_path: Path) -> None:
    text = (
        "1. ЗОНЫ СТАНЦИИ\n"
        "Зона A — жилой модуль.\n"
        "2. СВЯЗЬ\n"
        "Основной канал — радиоканал Север-1.\n"
        "Порядок действий:\n"
        "1. Включить рацию.\n"
        "2. Проверить канал.\n"
    )

    chunks = chunk_document(_write(tmp_path, text), "doc.txt")

    titles = [c["section_title"] for c in chunks]
    assert titles[0] == "1. ЗОНЫ СТАНЦИИ"
    # Пункты «1. Включить рацию.» / «2. Проверить канал.» заголовками не стали.
    assert not any(t and "Включить" in t for t in titles)
    joined = "\n".join(c["text"] for c in chunks)
    assert "1. Включить рацию." in joined and "2. Проверить канал." in joined


def test_numbered_line_ending_with_punctuation_is_never_a_heading() -> None:
    chunks = chunk_text("Введение.\n\n1. Это обычное предложение.\n\nПродолжение текста.")

    assert len(chunks) == 1


# --- заголовок, размер, метаданные -------------------------------------------------------


def test_continuation_chunks_repeat_the_section_heading(tmp_path: Path) -> None:
    sentence = "Дежурный записывает результат проверки в журнал станции. "
    text = "# Журнал\n\n" + "\n\n".join(sentence * 6 for _ in range(4))

    chunks = chunk_document(_write(tmp_path, text), "journal.txt")

    assert len(chunks) >= 3
    assert all(c["text"].startswith("Журнал") for c in chunks)
    assert all(c["section_title"] == "Журнал" for c in chunks)
    assert all(len(c["text"]) <= CHUNK_SIZE + MIN_SIZE for c in chunks)


def test_short_sections_are_merged_instead_of_becoming_fragments(tmp_path: Path) -> None:
    text = "\n\n".join(f"## Раздел {n}\n\nКороткая запись номер {n}." for n in range(6))

    chunks = chunk_document(_write(tmp_path, text), "short.txt")

    assert len(chunks) < 6
    assert all(len(c["text"]) >= MIN_SIZE for c in chunks[:-1])
    joined = "\n".join(c["text"] for c in chunks)
    assert all(f"Раздел {n}" in joined for n in range(6))  # ничего не потеряно


def test_a_short_tail_is_merged_into_the_previous_chunk_when_it_fits(tmp_path: Path) -> None:
    tail = " ".join(["хвост"] * 10)  # 59 символов: в обычный чанк уже не помещается
    text = "а" * 520 + "\n\n" + tail
    assert CHUNK_SIZE < len(text) <= CHUNK_SIZE + MIN_SIZE

    chunks = chunk_document(_write(tmp_path, text), "tail.txt")

    assert len(chunks) == 1 and chunks[0]["text"].endswith(tail)


def test_a_short_tail_that_would_exceed_the_hard_maximum_stays_separate(tmp_path: Path) -> None:
    # 100 + 540 склеиваются в 642 символа (короткое начало дорастает), с хвостом было бы 744 > 733.
    text = "а" * 100 + "\n\n" + "б" * 540 + "\n\n" + "в" * 100

    chunks = chunk_document(_write(tmp_path, text), "tail.txt")

    assert [len(c["text"]) for c in chunks] == [642, 100]
    assert all(len(c["text"]) <= CHUNK_SIZE + MIN_SIZE for c in chunks)


def test_chunk_indexes_are_sequential_and_metadata_is_complete(tmp_path: Path) -> None:
    text = "\n\n".join(f"## Тема {n}\n\n" + ("слово " * 80) for n in range(5))

    chunks = chunk_document(_write(tmp_path, text), "topics.txt")

    assert [c["chunk_index"] for c in chunks] == list(range(len(chunks)))
    for chunk in chunks:
        assert chunk["filename"] == "topics.txt" and chunk["source_type"] == "txt"
        assert chunk["page_number"] is None and chunk["section_title"]
        assert chunk["text"].strip()


# --- DOCX ------------------------------------------------------------------------------


def test_docx_headings_lists_and_tables_become_readable_chunks(tmp_path: Path) -> None:
    path = tmp_path / "ops.docx"
    doc = Document()
    doc.add_heading("Регламент", level=1)
    doc.add_heading("Выход", level=2)
    for step in ("Запишите состав группы.", "Получите отметку дежурного.", "Выходите на связь."):
        doc.add_paragraph(step, style="List Number")
    doc.add_heading("Снаряжение", level=2)
    table = doc.add_table(rows=2, cols=2)
    table.rows[0].cells[0].text, table.rows[0].cells[1].text = "Рация", "1"
    table.rows[1].cells[0].text, table.rows[1].cells[1].text = "Аптечка", "1"
    doc.save(path)

    chunks = chunk_document(path, "ops.docx")

    assert len(chunks) == 1  # всё вместе мельче одного чанка — обломков нет
    text = chunks[0]["text"]
    assert text.startswith("Регламент")
    assert "Запишите состав группы." in text and "Выходите на связь." in text
    assert "Рация | 1" in text and "Аптечка | 1" in text
    assert chunks[0]["source_type"] == "docx"


def test_docx_without_any_headings_is_still_chunked(tmp_path: Path) -> None:
    path = tmp_path / "plain.docx"
    doc = Document()
    for n in range(8):
        doc.add_paragraph(f"Абзац номер {n}. " + "текст " * 40)
    doc.save(path)

    chunks = chunk_document(path, "plain.docx")

    assert len(chunks) >= 2
    assert all(c["section_title"] is None for c in chunks)
    assert all(len(c["text"]) <= CHUNK_SIZE + MIN_SIZE for c in chunks)


@pytest.mark.parametrize("filename", ["a.txt", "b.docx"])
def test_empty_documents_produce_no_chunks(tmp_path: Path, filename: str) -> None:
    path = tmp_path / filename
    if filename.endswith(".docx"):
        Document().save(path)
    else:
        path.write_text("  \n\n  ", encoding="utf-8")

    assert chunk_document(path, filename) == []
