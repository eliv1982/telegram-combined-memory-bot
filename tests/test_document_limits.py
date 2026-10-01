"""Жёсткие лимиты на содержимое документа: страницы, текст, распаковка DOCX, число чанков.

Пределы подменяются маленькими значениями, чтобы не создавать большие файлы.
"""

import zipfile
from pathlib import Path

import pytest
from docx import Document
from fpdf import FPDF

import app.document_loader as loader
from app.document_loader import chunk_document
from app.errors import UserFacingError


def _pdf(path: Path, pages: int, text_per_page: str = "Recipe page") -> Path:
    pdf = FPDF()
    pdf.set_font("Helvetica", size=12)
    for number in range(pages):
        pdf.add_page()
        pdf.cell(text=f"{text_per_page} {number}")
    pdf.output(str(path))
    return path


def _docx(path: Path, paragraphs: list[str]) -> Path:
    document = Document()
    for text in paragraphs:
        document.add_paragraph(text)
    document.save(path)
    return path


def test_txt_text_limit_boundary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(loader, "MAX_EXTRACTED_CHARS", 1000)
    at_limit = tmp_path / "at_limit.txt"
    at_limit.write_text("a" * 1000, encoding="utf-8")
    over_limit = tmp_path / "over_limit.txt"
    over_limit.write_text("a" * 1001, encoding="utf-8")

    assert chunk_document(at_limit, "at_limit.txt")
    with pytest.raises(UserFacingError, match="слишком много текста"):
        chunk_document(over_limit, "over_limit.txt")


def test_chunk_count_limit_boundary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Абзацы по 400 символов не склеиваются в один чанк (лимит склейки 550).
    path = tmp_path / "many.txt"
    path.write_text("\n\n".join(f"{n:04d} " + "я" * 395 for n in range(5)), encoding="utf-8")

    monkeypatch.setattr(loader, "MAX_CHUNKS_PER_DOCUMENT", 5)
    assert len(chunk_document(path, "many.txt")) == 5

    monkeypatch.setattr(loader, "MAX_CHUNKS_PER_DOCUMENT", 4)
    with pytest.raises(UserFacingError, match="слишком большой"):
        chunk_document(path, "many.txt")


def test_pdf_page_limit_boundary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = _pdf(tmp_path / "three.pdf", pages=3)

    monkeypatch.setattr(loader, "MAX_PDF_PAGES", 3)
    assert chunk_document(path, "three.pdf")

    monkeypatch.setattr(loader, "MAX_PDF_PAGES", 2)
    with pytest.raises(UserFacingError, match="слишком много страниц"):
        chunk_document(path, "three.pdf")


def test_pdf_text_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = _pdf(tmp_path / "text.pdf", pages=3)
    monkeypatch.setattr(loader, "MAX_EXTRACTED_CHARS", 20)  # 3 страницы по ~13 символов

    with pytest.raises(UserFacingError, match="слишком много текста"):
        chunk_document(path, "text.pdf")


def test_docx_text_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = _docx(tmp_path / "text.docx", ["а" * 600, "б" * 600])

    monkeypatch.setattr(loader, "MAX_EXTRACTED_CHARS", 1200)
    assert chunk_document(path, "text.docx")

    monkeypatch.setattr(loader, "MAX_EXTRACTED_CHARS", 1199)
    with pytest.raises(UserFacingError, match="слишком много текста"):
        chunk_document(path, "text.docx")


def test_docx_zip_bomb_is_rejected_before_it_is_parsed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 2 МБ нулей сжимаются в пару килобайт: маленький файл, большой распакованный XML.
    bomb = tmp_path / "bomb.docx"
    with zipfile.ZipFile(bomb, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("word/document.xml", b"0" * (2 * 1024 * 1024))
    assert bomb.stat().st_size < 10_000
    monkeypatch.setattr(loader, "MAX_DOCX_UNCOMPRESSED_BYTES", 1024 * 1024)

    def must_not_parse(*args: object, **kwargs: object) -> None:
        raise AssertionError("python-docx не должен открывать архив, превысивший лимит")

    monkeypatch.setattr(loader, "Document", must_not_parse)

    with pytest.raises(UserFacingError, match="после распаковки"):
        chunk_document(bomb, "bomb.docx")


def test_docx_expansion_boundary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = _docx(tmp_path / "ok.docx", ["Короткий текст."])
    with zipfile.ZipFile(path) as archive:
        total = sum(info.file_size for info in archive.infolist())

    monkeypatch.setattr(loader, "MAX_DOCX_UNCOMPRESSED_BYTES", total)
    assert chunk_document(path, "ok.docx")

    monkeypatch.setattr(loader, "MAX_DOCX_UNCOMPRESSED_BYTES", total - 1)
    with pytest.raises(UserFacingError):
        chunk_document(path, "ok.docx")


def test_sample_documents_fit_the_default_limits() -> None:
    sample_dir = Path(__file__).resolve().parents[1] / "sample_docs"
    for path in sample_dir.iterdir():
        assert chunk_document(path, path.name), path.name
