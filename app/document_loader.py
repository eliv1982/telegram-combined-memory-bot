"""Загрузка документов и разбиение текста на чанки с метаданными.

TXT, PDF и DOCX приводятся к одной последовательности блоков (заголовок или текст),
и дальше работает один упаковщик `_pack`. Правила чанка:

* заголовок раздела всегда идёт вместе с текстом под ним и повторяется в начале
  продолжения раздела, поэтому чанк понятен и сам по себе;
* блоки складываются подряд, пока чанк не достигнет CHUNK_SIZE символов;
* новый заголовок начинает новый чанк, только если текущий уже не короче
  CHUNK_SIZE // 3; короткий чанк не остаётся обломком, а берёт следующий блок;
* блок длиннее чанка режется по строкам, а сплошная строка длиннее — по символам
  с перекрытием.

Нумерация сама по себе ничего не разрезает: пункты списка — обычные строки внутри блока.
"""

from __future__ import annotations

import re
import unicodedata
import zipfile
from dataclasses import dataclass, field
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

NUMBERED_RE = re.compile(r"^\d+(\.\d+)*[.)]\s+\S")
MAX_HEADING_CHARS = 80
SENTENCE_END = ".,;:!?…"
# Разделитель частей чанка (заголовок, блоки текста).
JOINER = "\n\n"

UNREADABLE_TEXT_ERROR = (
    "Не удалось прочитать текстовый файл: поддерживаются кодировки UTF-8 и Windows-1251."
)


class DocumentChunk(TypedDict, total=False):
    text: str
    filename: str
    chunk_index: int
    page_number: int | None
    section_title: str | None
    source_type: str


@dataclass(frozen=True)
class _Unit:
    """Строка (TXT, PDF) или абзац/таблица (DOCX) до разбора на блоки; пустой text — разрыв."""

    text: str
    page: int | None = None
    style_heading: bool = False  # заголовок по стилю DOCX
    table: bool = False  # таблица всегда остаётся отдельным блоком


@dataclass(frozen=True)
class _Block:
    text: str
    page: int | None
    heading: bool = False


@dataclass
class _Draft:
    """Открытый чанк: части, страница и раздел берутся у первой части."""

    parts: list[str] = field(default_factory=list)
    page: int | None = None
    title: str | None = None
    carried_heading: bool = False  # parts[0] — повтор заголовка раздела, а не его начало

    @property
    def text(self) -> str:
        return JOINER.join(self.parts)

    def size(self) -> int:
        return len(self.text)


# --- публичный вход -------------------------------------------------------------------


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


def chunk_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
    *,
    filename: str = "inline.txt",
    source_type: str = "txt",
) -> list[str]:
    """Разбить текст на чанки (только текст; для тестов и простых случаев)."""
    chunks = _pack(
        _blocks_from_units(_units_from_text(text)),
        filename=filename,
        source_type=source_type,
        chunk_size=chunk_size,
        overlap=overlap,
    )
    return [c["text"] for c in chunks]


def _chunk_by_type(file_path: Path, name: str) -> list[DocumentChunk]:
    suffix = file_path.suffix.lower()
    if suffix == ".txt":
        units = _units_from_text(_read_text(file_path))
    elif suffix == ".pdf":
        units = _units_from_pdf(file_path)
    elif suffix == ".docx":
        units = _units_from_docx(file_path)
    else:
        raise ValueError(f"Неподдерживаемый формат: {suffix}")
    return _pack(_blocks_from_units(units), filename=name, source_type=suffix.lstrip("."))


# --- чтение форматов ------------------------------------------------------------------


def _read_text(file_path: Path) -> str:
    """TXT в UTF-8 (с BOM или без) или Windows-1251; нечитаемое — понятная ошибка.

    Декодирование строгое: `errors="replace"` молча подсунул бы в индекс символы «�».
    Windows-1251 берётся только если файл не декодируется как UTF-8 (корректный UTF-8 с
    лишними символами — это испорченный файл, а не повод читать его как cp1251). Она же
    принимает почти любые байты, поэтому результат проверяется на «похожесть на текст» —
    иначе бинарный файл превратился бы в мусор из кириллицы.
    """
    raw = file_path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        try:
            text = raw.decode("cp1251")
        except UnicodeDecodeError:
            raise UserFacingError(UNREADABLE_TEXT_ERROR) from None
    if not _looks_like_text(text):
        raise UserFacingError(UNREADABLE_TEXT_ERROR)
    _check_extracted_chars(len(text))
    return text


def _looks_like_text(text: str) -> bool:
    if "�" in text or "\x00" in text:
        return False
    controls = sum(
        1 for ch in text if unicodedata.category(ch) == "Cc" and ch not in "\t\n\r\f\v"
    )
    return controls <= len(text) // 100


def _units_from_text(text: str) -> list[_Unit]:
    return [_Unit(line.strip()) for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")]


def _units_from_pdf(file_path: Path) -> list[_Unit]:
    reader = PdfReader(str(file_path))
    if len(reader.pages) > MAX_PDF_PAGES:
        raise UserFacingError(
            f"В PDF слишком много страниц: максимум {MAX_PDF_PAGES}. Загрузите файл поменьше."
        )
    units: list[_Unit] = []
    total_chars = 0
    for page_number, page in enumerate(reader.pages, start=1):
        page_text = (page.extract_text() or "").strip()
        if not page_text:
            continue
        total_chars += len(page_text)
        _check_extracted_chars(total_chars)
        # Выровненный по ширине текст извлекается с растянутыми пробелами — схлопываем их.
        units.extend(
            _Unit(" ".join(line.split()), page=page_number) for line in page_text.splitlines()
        )
        units.append(_Unit(""))  # абзац не переходит на следующую страницу
    return units


def _units_from_docx(file_path: Path) -> list[_Unit]:
    _check_docx_expansion(file_path)
    units = list(_iter_docx_units(Document(str(file_path))))
    _check_extracted_chars(sum(len(unit.text) for unit in units))
    return units


def _iter_docx_units(doc: DocxDocument) -> Iterator[_Unit]:
    """Параграфы и таблицы DOCX в порядке следования в документе."""
    for child in doc.element.body.iterchildren():
        if isinstance(child, CT_P):
            paragraph = Paragraph(child, doc)
            style_name = (paragraph.style.name or "").lower()
            yield _Unit(
                paragraph.text.strip(),
                style_heading=style_name.startswith(("heading", "title")),
            )
        elif isinstance(child, CT_Tbl):
            table_text = _table_to_text(Table(child, doc))
            if table_text:
                yield _Unit(table_text, table=True)


def _table_to_text(table: Table) -> str:
    """Текст таблицы DOCX построчно."""
    rows: list[str] = []
    for row in table.rows:
        cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
        if cells:
            rows.append(" | ".join(cells))
    return "\n".join(rows)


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


# --- блоки ----------------------------------------------------------------------------


def _is_heading_line(line: str, *, in_list: bool = False) -> bool:
    """Заголовок: `# …`, короткая строка ПРОПИСНЫМИ или короткий «1. Название» без точки.

    Строка с завершающей пунктуацией — предложение или пункт списка, не заголовок.
    Нумерованная строка внутри списка (рядом другая нумерованная) заголовком не бывает.
    """
    stripped = line.strip()
    if not stripped or len(stripped) > MAX_HEADING_CHARS:
        return False
    if stripped.startswith("#"):
        return True
    if stripped[-1] in SENTENCE_END:
        return False
    if NUMBERED_RE.match(stripped):
        return not in_list
    return stripped.isupper()


def _normalize_heading(line: str) -> str:
    return re.sub(r"^#+\s*", "", line.strip())


def _list_item_positions(units: list[_Unit]) -> set[int]:
    """Номера нумерованных строк, рядом с которыми (по непустым строкам) есть ещё одна."""
    lines = [i for i, unit in enumerate(units) if unit.text and not unit.table]
    numbered = {i for i in lines if NUMBERED_RE.match(units[i].text)}
    items: set[int] = set()
    for position, index in enumerate(lines):
        if index not in numbered:
            continue
        neighbours = lines[max(position - 1, 0) : position] + lines[position + 1 : position + 2]
        if any(neighbour in numbered for neighbour in neighbours):
            items.add(index)
    return items


def _blocks_from_units(units: list[_Unit]) -> list[_Block]:
    """Строки/абзацы → блоки: заголовки отдельно, остальное — абзацы между разрывами."""
    list_items = _list_item_positions(units)
    blocks: list[_Block] = []
    paragraph: list[_Unit] = []

    def end_paragraph() -> None:
        if paragraph:
            blocks.append(_Block("\n".join(u.text for u in paragraph), paragraph[0].page))
            paragraph.clear()

    for index, unit in enumerate(units):
        if not unit.text:
            end_paragraph()
        elif unit.table:
            end_paragraph()
            blocks.append(_Block(unit.text, unit.page))
        elif unit.style_heading or _is_heading_line(unit.text, in_list=index in list_items):
            end_paragraph()
            blocks.append(_Block(_normalize_heading(unit.text), unit.page, heading=True))
        else:
            paragraph.append(unit)
    end_paragraph()
    return blocks


def _split_oversized(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Разбить слишком длинную сплошную строку по символам с перекрытием."""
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


def _split_block(text: str, limit: int, overlap: int) -> list[str]:
    """Блок длиннее лимита: по строкам; строка длиннее лимита — по символам."""
    if len(text) <= limit:
        return [text]

    parts: list[str] = []
    current = ""
    for line in text.split("\n"):
        if len(line) > limit:
            if current:
                parts.append(current)
                current = ""
            parts.extend(_split_oversized(line, limit, overlap))
            continue
        candidate = f"{current}\n{line}" if current else line
        if len(candidate) <= limit:
            current = candidate
        else:
            parts.append(current)
            current = line
    if current:
        parts.append(current)
    return parts


# --- упаковка -------------------------------------------------------------------------


def _make_chunk(
    draft_text: str,
    *,
    filename: str,
    chunk_index: int,
    page_number: int | None,
    section_title: str | None,
    source_type: str,
) -> DocumentChunk:
    return {
        "text": draft_text.strip(),
        "filename": filename,
        "chunk_index": chunk_index,
        "page_number": page_number,
        "section_title": section_title,
        "source_type": source_type,
    }


def _pack(
    blocks: list[_Block],
    *,
    filename: str,
    source_type: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[DocumentChunk]:
    """Сложить блоки в чанки по правилам из docstring модуля."""
    min_size = chunk_size // 3
    drafts: list[_Draft] = []
    current = _Draft()
    heading: _Block | None = None  # заголовок раздела, в котором сейчас идёт текст

    def flush() -> None:
        nonlocal current
        if current.parts:
            drafts.append(current)
        current = _Draft()

    def start_with_heading(page: int | None, *, carried: bool) -> None:
        assert heading is not None
        current.parts.append(heading.text)
        current.page = page
        current.title = heading.text
        current.carried_heading = carried

    def add_text(piece: str, page: int | None) -> None:
        # Короткий чанк может дорасти до chunk_size + min_size: так не остаётся обломков.
        # Двойка — разделитель частей.
        cap = chunk_size + (min_size + 2 if current.size() < min_size else 0)
        if current.parts and current.size() + len(JOINER) + len(piece) > cap:
            flush()
            if heading is not None:
                start_with_heading(page, carried=True)
        if not current.parts:
            current.page = page
            current.title = heading.text if heading else None
        current.parts.append(piece)

    for block in blocks:
        if block.heading:
            heading = block
            if current.size() >= min_size:
                flush()
            if not current.parts:
                start_with_heading(block.page, carried=False)
            else:
                current.parts.append(block.text)
            continue
        # С заголовком в начале чанка любой кусок обязан помещаться в chunk_size.
        limit = chunk_size - (len(heading.text) + len(JOINER) if heading else 0)
        for piece in _split_block(block.text, max(limit, 1), overlap):
            add_text(piece, block.page)

    if current.parts:
        tail_body = current.parts[1:] if current.carried_heading else current.parts
        tail_text = JOINER.join(tail_body)
        if (
            drafts
            and current.size() < min_size
            and drafts[-1].size() + len(JOINER) + len(tail_text) <= chunk_size + min_size
        ):
            drafts[-1].parts.extend(tail_body)
        else:
            flush()

    return [
        _make_chunk(
            draft.text,
            filename=filename,
            chunk_index=index,
            page_number=draft.page,
            section_title=draft.title,
            source_type=source_type,
        )
        for index, draft in enumerate(drafts)
        if draft.text.strip()
    ]
