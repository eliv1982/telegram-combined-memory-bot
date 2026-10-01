"""Загрузка документов и разбиение текста на чанки с метаданными."""

from __future__ import annotations

import re
import zipfile
from pathlib import Path
from typing import Iterator, TypedDict

from docx import Document
from docx.document import Document as DocxDocument
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph
from pypdf import PdfReader

from app.errors import UserFacingError
from config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    MAX_CHUNKS_PER_DOCUMENT,
    MAX_DOCX_UNCOMPRESSED_BYTES,
    MAX_EXTRACTED_CHARS,
    MAX_PDF_PAGES,
)

HEADING_RE = re.compile(r"^(#{1,6}\s+|\d+[\.\)]\s+).+")
NUMBERED_LINE_RE = re.compile(r"^\d+[\.\)]\s+\S")
FAQ_QUESTION_START_RE = re.compile(
    r"^(Что|Как|Какие|Можно ли|Когда|Зачем|Почему)\b",
    re.IGNORECASE,
)

MIN_CHUNK_SIZE = 450
MAX_CHUNK_SIZE = 600
DOCX_TARGET_CHUNK = 600
DOCX_MIN_CHUNK = 500
DOCX_MAX_CHUNK = 700
DOCX_HARD_MAX = 900


class DocumentChunk(TypedDict, total=False):
    text: str
    filename: str
    chunk_index: int
    page_number: int | None
    section_title: str | None
    source_type: str


class _Section(TypedDict, total=False):
    text: str
    page_number: int | None
    section_title: str | None
    atomic: bool


class _DocxBlock(TypedDict, total=False):
    text: str
    is_heading: bool
    is_empty: bool
    is_table: bool


def extract_text_from_file(file_path: Path) -> str:
    """Извлечь плоский текст из TXT, PDF или DOCX (для обратной совместимости)."""
    chunks = chunk_document(file_path, file_path.name)
    return "\n\n".join(c["text"] for c in chunks)


def chunk_document(file_path: Path, filename: str | None = None) -> list[DocumentChunk]:
    """Извлечь текст и разбить документ на чанки с метаданными.

    Документ сверх лимитов (страницы, текст, распакованный DOCX, число чанков)
    отклоняется с UserFacingError — до embeddings.
    """
    chunks = _chunk_by_type(file_path, filename or file_path.name)
    if len(chunks) > MAX_CHUNKS_PER_DOCUMENT:
        raise UserFacingError(
            f"Документ слишком большой: получилось {len(chunks)} фрагментов, "
            f"максимум {MAX_CHUNKS_PER_DOCUMENT}. Загрузите файл поменьше."
        )
    return chunks


def _chunk_by_type(file_path: Path, name: str) -> list[DocumentChunk]:
    suffix = file_path.suffix.lower()
    source_type = suffix.lstrip(".")

    if suffix == ".txt":
        raw = file_path.read_text(encoding="utf-8", errors="replace")
        _check_extracted_chars(len(raw))
        sections = _sections_from_plain_text(raw)
        return _build_chunks_from_sections(
            sections, filename=name, source_type=source_type
        )
    if suffix == ".pdf":
        sections = _sections_from_pdf(file_path)
        return _build_chunks_from_sections(
            sections, filename=name, source_type=source_type
        )
    if suffix == ".docx":
        return _chunk_docx(file_path, filename=name)
    raise ValueError(f"Неподдерживаемый формат: {suffix}")


def _check_extracted_chars(total_chars: int) -> None:
    if total_chars > MAX_EXTRACTED_CHARS:
        limit = f"{MAX_EXTRACTED_CHARS:,}".replace(",", " ")
        raise UserFacingError(
            f"В документе слишком много текста: максимум {limit} символов. "
            "Загрузите файл поменьше."
        )


def _check_docx_expansion(file_path: Path) -> None:
    """DOCX — это zip: небольшой файл может распаковаться в гигабайты XML (zip-бомба)."""
    with zipfile.ZipFile(file_path) as archive:
        uncompressed = sum(info.file_size for info in archive.infolist())
    if uncompressed > MAX_DOCX_UNCOMPRESSED_BYTES:
        raise UserFacingError(
            "Содержимое DOCX слишком большое после распаковки. Загрузите файл поменьше."
        )


def chunk_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
    *,
    filename: str = "inline.txt",
    source_type: str = "txt",
) -> list[str]:
    """Разбить текст на чанки (только текст; для тестов и простых случаев)."""
    sections = _sections_from_plain_text(text)
    chunks = _build_chunks_from_sections(
        sections,
        filename=filename,
        source_type=source_type,
        chunk_size=chunk_size,
        overlap=overlap,
    )
    return [c["text"] for c in chunks]


def is_faq_question_line(line: str) -> bool:
    """Строка — начало FAQ-блока (вопрос)."""
    stripped = line.strip()
    if not stripped:
        return False
    if stripped.endswith("?"):
        return True
    return bool(FAQ_QUESTION_START_RE.match(stripped))


def _is_heading_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped or len(stripped) > 120:
        return False
    if HEADING_RE.match(stripped):
        return True
    if stripped.startswith("#"):
        return True
    if stripped.isupper() and len(stripped.split()) <= 12:
        return True
    return False


def _normalize_heading(line: str) -> str:
    return re.sub(r"^#{1,6}\s+", "", line.strip())


def _iter_docx_blocks(doc: DocxDocument) -> Iterator[_DocxBlock]:
    """Параграфы и таблицы DOCX в порядке следования в документе."""
    body = doc.element.body
    for child in body.iterchildren():
        if isinstance(child, CT_P):
            para = Paragraph(child, doc)
            text = para.text.strip()
            style_name = (para.style.name or "").lower()
            is_heading = "heading" in style_name or (
                bool(text) and _is_heading_line(text) and len(text) < 120
            )
            if not text:
                yield {"text": "", "is_heading": False, "is_empty": True, "is_table": False}
            else:
                yield {
                    "text": text,
                    "is_heading": is_heading,
                    "is_empty": False,
                    "is_table": False,
                }
        elif isinstance(child, CT_Tbl):
            table = Table(child, doc)
            table_text = _table_to_text(table)
            if table_text:
                yield {
                    "text": table_text,
                    "is_heading": False,
                    "is_empty": False,
                    "is_table": True,
                }


def _table_to_text(table: Table) -> str:
    """Извлечь текст таблицы DOCX построчно."""
    rows: list[str] = []
    for row in table.rows:
        cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
        if cells:
            rows.append(" | ".join(cells))
    return "\n".join(rows)


def _group_docx_blocks_into_sections(blocks: list[_DocxBlock]) -> tuple[list[_Section], bool]:
    """
    Сгруппировать блоки DOCX в секции.

    Returns:
        sections, is_faq_document
    """
    sections: list[_Section] = []
    current_lines: list[str] = []
    current_title: str | None = None
    faq_signals = 0

    def flush() -> None:
        nonlocal current_lines, current_title
        body = "\n\n".join(current_lines).strip()
        if body:
            sections.append(
                {
                    "text": body,
                    "page_number": None,
                    "section_title": current_title,
                    "atomic": True,
                }
            )
        current_lines = []
        current_title = None

    for block in blocks:
        if block.get("is_empty"):
            if current_lines:
                flush()
            continue

        text = block["text"]
        is_heading = block.get("is_heading", False)
        is_faq_start = is_faq_question_line(text) or is_heading

        if is_faq_start:
            faq_signals += 1
            if current_lines:
                flush()
            current_title = _normalize_heading(text) if is_heading else text
            current_lines.append(text)
            continue

        current_lines.append(text)

    flush()

    is_faq = faq_signals >= 2 or (
        faq_signals >= 1 and any(is_faq_question_line(s.get("section_title") or "") for s in sections)
    )
    if not is_faq:
        for section in sections:
            section["atomic"] = False
    return sections, is_faq


def _sections_from_docx(file_path: Path) -> list[_Section]:
    """Извлечь секции из DOCX (параграфы + таблицы в порядке документа)."""
    doc = Document(str(file_path))
    blocks = list(_iter_docx_blocks(doc))
    sections, _ = _group_docx_blocks_into_sections(blocks)
    return sections


def _chunk_docx(file_path: Path, *, filename: str) -> list[DocumentChunk]:
    """Разбить DOCX: FAQ — по блокам вопрос+ответ; иначе — paragraph-based."""
    _check_docx_expansion(file_path)
    doc = Document(str(file_path))
    blocks = list(_iter_docx_blocks(doc))
    _check_extracted_chars(sum(len(block["text"]) for block in blocks))
    sections, is_faq = _group_docx_blocks_into_sections(blocks)

    if not sections:
        return []

    if is_faq:
        return _chunks_from_faq_sections(sections, filename=filename)

    return _build_chunks_from_sections(
        sections,
        filename=filename,
        source_type="docx",
        chunk_size=DOCX_TARGET_CHUNK,
        overlap=CHUNK_OVERLAP,
        max_chunk_size=DOCX_HARD_MAX,
        merge_target=DOCX_MAX_CHUNK,
    )


def _chunks_from_faq_sections(
    sections: list[_Section],
    *,
    filename: str,
) -> list[DocumentChunk]:
    """Каждый FAQ-блок — отдельный chunk; крупные блоки делятся на 500–700 символов."""
    result: list[DocumentChunk] = []

    for section in sections:
        text = section.get("text", "").strip()
        if not text:
            continue
        title = section.get("section_title")
        page = section.get("page_number")

        if len(text) <= DOCX_MAX_CHUNK:
            result.append(
                _make_chunk(
                    text,
                    filename=filename,
                    chunk_index=len(result),
                    page_number=page,
                    section_title=title,
                    source_type="docx",
                )
            )
            continue

        for part in _split_oversized(text, DOCX_MAX_CHUNK, CHUNK_OVERLAP):
            if len(part) > DOCX_HARD_MAX:
                for sub in _split_oversized(part, DOCX_HARD_MAX, CHUNK_OVERLAP):
                    result.append(
                        _make_chunk(
                            sub,
                            filename=filename,
                            chunk_index=len(result),
                            page_number=page,
                            section_title=title,
                            source_type="docx",
                        )
                    )
            else:
                result.append(
                    _make_chunk(
                        part,
                        filename=filename,
                        chunk_index=len(result),
                        page_number=page,
                        section_title=title,
                        source_type="docx",
                    )
                )

    for i, chunk in enumerate(result):
        chunk["chunk_index"] = i
    return result


def _make_chunk(
    text: str,
    *,
    filename: str,
    chunk_index: int,
    page_number: int | None,
    section_title: str | None,
    source_type: str,
) -> DocumentChunk:
    return {
        "text": text.strip(),
        "filename": filename,
        "chunk_index": chunk_index,
        "page_number": page_number,
        "section_title": section_title,
        "source_type": source_type,
    }


def _sections_from_plain_text(text: str) -> list[_Section]:
    """Разбить текст на смысловые секции по заголовкам и абзацам."""
    sections: list[_Section] = []
    current_title: str | None = None
    buffer: list[str] = []

    def flush() -> None:
        nonlocal buffer, current_title
        body = "\n\n".join(buffer).strip()
        if body:
            sections.append(
                {
                    "text": body,
                    "page_number": None,
                    "section_title": current_title,
                    "atomic": False,
                }
            )
        buffer = []

    for block in re.split(r"\n\s*\n", text):
        block = block.strip()
        if not block:
            continue
        lines = block.splitlines()
        if len(lines) == 1 and _is_heading_line(lines[0]):
            flush()
            current_title = _normalize_heading(lines[0])
            continue
        if _is_heading_line(lines[0]):
            flush()
            current_title = _normalize_heading(lines[0])
            body_lines = lines[1:]
            if body_lines:
                buffer.append("\n".join(body_lines).strip())
        else:
            buffer.append(block)

    flush()
    if not sections and text.strip():
        sections.append(
            {"text": text.strip(), "page_number": None, "section_title": None, "atomic": False}
        )
    return sections


def _sections_from_pdf(file_path: Path) -> list[_Section]:
    """Извлечь секции с сохранением номера страницы."""
    reader = PdfReader(str(file_path))
    if len(reader.pages) > MAX_PDF_PAGES:
        raise UserFacingError(
            f"В PDF слишком много страниц: максимум {MAX_PDF_PAGES}. Загрузите файл поменьше."
        )
    sections: list[_Section] = []
    total_chars = 0
    for page_num, page in enumerate(reader.pages, start=1):
        page_text = (page.extract_text() or "").strip()
        if not page_text:
            continue
        total_chars += len(page_text)
        _check_extracted_chars(total_chars)
        page_sections = _sections_from_plain_text(page_text)
        for sec in page_sections:
            sections.append(
                {
                    "text": sec["text"],
                    "page_number": page_num,
                    "section_title": sec.get("section_title"),
                    "atomic": False,
                }
            )
    return sections


def _paragraphs_from_section(sec_text: str) -> list[str]:
    """Абзацы секции: по пустым строкам или по нумерованным пунктам."""
    blocks = [p.strip() for p in re.split(r"\n\s*\n", sec_text) if p.strip()]
    if not blocks:
        return []

    paragraphs: list[str] = []
    for block in blocks:
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        numbered = sum(1 for line in lines if NUMBERED_LINE_RE.match(line))
        if numbered >= 2 and numbered >= max(2, len(lines) // 2):
            paragraphs.extend(lines)
        else:
            paragraphs.append(block)
    return paragraphs


def _split_oversized(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Разбить слишком длинный абзац по символам с overlap."""
    cleaned = text.strip()
    if len(cleaned) <= chunk_size:
        return [cleaned] if cleaned else []

    parts: list[str] = []
    start = 0
    while start < len(cleaned):
        end = start + chunk_size
        parts.append(cleaned[start:end])
        if end >= len(cleaned):
            break
        start = max(end - overlap, start + 1)
    return parts


def _effective_chunk_size(requested: int, max_chunk_size: int) -> int:
    return max(MIN_CHUNK_SIZE, min(requested, max_chunk_size))


def _build_chunks_from_sections(
    sections: list[_Section],
    *,
    filename: str,
    source_type: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
    max_chunk_size: int = MAX_CHUNK_SIZE,
    merge_target: int | None = None,
) -> list[DocumentChunk]:
    """Собрать чанки из секций; atomic-секции не объединяются."""
    target = _effective_chunk_size(chunk_size, max_chunk_size)
    merge_limit = merge_target or target
    result: list[DocumentChunk] = []
    buffer = ""
    buf_page: int | None = None
    buf_title: str | None = None

    def emit(text: str, page: int | None, title: str | None) -> None:
        if not text.strip():
            return
        body = text.strip()
        if len(body) > max_chunk_size:
            for part in _split_oversized(body, merge_limit, overlap):
                result.append(
                    _make_chunk(
                        part,
                        filename=filename,
                        chunk_index=len(result),
                        page_number=page,
                        section_title=title,
                        source_type=source_type,
                    )
                )
            return
        result.append(
            _make_chunk(
                body,
                filename=filename,
                chunk_index=len(result),
                page_number=page,
                section_title=title,
                source_type=source_type,
            )
        )

    def flush_buffer() -> None:
        nonlocal buffer, buf_page, buf_title
        if buffer.strip():
            emit(buffer, buf_page, buf_title)
        buffer = ""
        buf_page = None
        buf_title = None

    for section in sections:
        if section.get("atomic"):
            flush_buffer()
            emit(
                section.get("text", ""),
                section.get("page_number"),
                section.get("section_title"),
            )
            continue

        sec_text = section.get("text", "").strip()
        if not sec_text:
            continue
        page = section.get("page_number")
        title = section.get("section_title")

        paragraphs = _paragraphs_from_section(sec_text)
        if not paragraphs:
            paragraphs = [sec_text]

        for para in paragraphs:
            if NUMBERED_LINE_RE.match(para):
                flush_buffer()

            if len(para) > merge_limit:
                flush_buffer()
                for part in _split_oversized(para, merge_limit, overlap):
                    emit(part, page, title)
                continue

            candidate = f"{buffer}\n\n{para}".strip() if buffer else para
            if len(candidate) <= merge_limit:
                buffer = candidate
                buf_page = page if buf_page is None else buf_page
                buf_title = title if buf_title is None else buf_title
            else:
                flush_buffer()
                buffer = para
                buf_page = page
                buf_title = title

    flush_buffer()

    for i, chunk in enumerate(result):
        chunk["chunk_index"] = i

    return result
