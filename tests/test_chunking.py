"""Тесты разбиения текста на чанки."""

from pathlib import Path

import pytest
from docx import Document

from app.document_loader import (
    chunk_document,
    chunk_text,
    is_faq_question_line,
)

SAMPLE_TXT = Path(__file__).resolve().parents[1] / "sample_docs" / "kitchen_helper_knowledge_base_ru.txt"
SAMPLE_FAQ = Path(__file__).resolve().parents[1] / "sample_docs" / "kitchen_helper_faq_ru.docx"


def test_chunk_text_splits_long_text() -> None:
    text = "а" * 2500
    chunks = chunk_text(text, chunk_size=550, overlap=90)

    assert len(chunks) > 1
    assert all(len(chunk) <= 600 for chunk in chunks)


def test_chunk_text_returns_single_chunk_for_short_text() -> None:
    text = "Короткий текст."
    chunks = chunk_text(text, chunk_size=550, overlap=90)
    assert len(chunks) == 1
    assert chunks[0] == text


def test_chunk_text_empty() -> None:
    assert chunk_text("   ") == []


def test_chunk_text_multiple_sections() -> None:
    text = (
        "## Замены ингредиентов\n\n"
        + ("Сливки можно заменить молоком с маслом. " * 20)
        + "\n\n## Курица и рис\n\n"
        + ("Курицу тушат с рисом и морковью в одной кастрюле. " * 20)
    )
    chunks = chunk_text(text, chunk_size=550, overlap=90)
    assert len(chunks) >= 2


def test_chunk_document_returns_metadata() -> None:
    if not SAMPLE_TXT.exists():
        return

    chunks = chunk_document(SAMPLE_TXT, SAMPLE_TXT.name)
    assert len(chunks) >= 2
    for chunk in chunks:
        assert chunk["filename"] == SAMPLE_TXT.name
        assert "chunk_index" in chunk
        assert chunk["source_type"] == "txt"
        assert chunk["text"].strip()


def test_is_faq_question_line() -> None:
    assert is_faq_question_line("Какие ограничения есть у Kitchen Helper?")
    assert is_faq_question_line("Что означает правило одной посуды?")
    assert is_faq_question_line("Как адаптировать рецепт без духовки?")
    assert not is_faq_question_line("Правило одной посуды означает одну сковороду.")


def test_docx_faq_chunking_creates_multiple_semantic_chunks(tmp_path: Path) -> None:
    path = tmp_path / "faq_test.docx"
    doc = Document()
    doc.add_paragraph("Какие ограничения есть у Kitchen Helper?")
    doc.add_paragraph(
        "Kitchen Helper не заменяет врача. Он даёт бытовые советы по готовке."
    )
    doc.add_paragraph("Что означает правило одной посуды?")
    doc.add_paragraph(
        "Правило одной посуды означает готовку в одной сковороде или кастрюле."
    )
    doc.add_paragraph("Как адаптировать рецепт, если нет духовки?")
    doc.add_paragraph("Используйте сковороду с крышкой вместо духовки.")
    doc.save(path)

    chunks = chunk_document(path, path.name)
    assert len(chunks) >= 3
    assert all(c["source_type"] == "docx" for c in chunks)
    assert all(len(c["text"]) <= 900 for c in chunks)

    limits_chunk = next(
        c
        for c in chunks
        if "ограничения" in (c.get("section_title") or "").lower()
        or "ограничения" in c["text"].lower()
    )
    assert "Kitchen Helper" in limits_chunk["text"]
    assert limits_chunk.get("section_title") == "Какие ограничения есть у Kitchen Helper?"


@pytest.mark.skipif(not SAMPLE_FAQ.exists(), reason="sample FAQ docx missing")
def test_sample_faq_docx_has_semantic_chunks() -> None:
    chunks = chunk_document(SAMPLE_FAQ, SAMPLE_FAQ.name)
    assert len(chunks) >= 4
    titles = [c.get("section_title") or "" for c in chunks]
    assert any("ограничения" in t.lower() for t in titles) or any(
        "ограничения" in c["text"].lower() for c in chunks
    )
