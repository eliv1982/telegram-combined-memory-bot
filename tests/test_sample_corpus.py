"""Вымышленный корпус «Аврора»: он загружается, чанки читаемы, файлы воспроизводимы генератором."""

import re
import sys
from pathlib import Path

import pytest

from app.document_loader import chunk_document
from config import CHUNK_SIZE

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DIR = ROOT / "sample_docs"
sys.path.insert(0, str(ROOT / "scripts"))

import generate_sample_docs  # noqa: E402

MIN_SIZE = CHUNK_SIZE // 3
EXPECTED_CHUNKS = {"station_handbook.pdf": 5, "field_operations.docx": 6, "equipment_guide.txt": 5}


def _chunks(directory: Path = SAMPLE_DIR) -> dict[str, list[dict]]:
    return {name: chunk_document(directory / name, name) for name in EXPECTED_CHUNKS}


def _needs_font() -> None:
    try:
        generate_sample_docs._find_cyrillic_font()
    except FileNotFoundError:
        pytest.skip("нет TTF-шрифта с кириллицей для пересборки PDF")


def test_sample_corpus_is_exactly_the_three_aurora_documents() -> None:
    assert sorted(p.name for p in SAMPLE_DIR.iterdir()) == sorted(EXPECTED_CHUNKS)


def test_every_sample_document_produces_the_expected_number_of_chunks() -> None:
    counts = {name: len(chunks) for name, chunks in _chunks().items()}

    assert counts == EXPECTED_CHUNKS  # 16 фрагментов на всё: корпус можно проверить глазами


def test_chunks_are_readable_on_their_own() -> None:
    for name, chunks in _chunks().items():
        assert [c["chunk_index"] for c in chunks] == list(range(len(chunks))), name
        for chunk in chunks:
            text = chunk["text"]
            assert MIN_SIZE <= len(text) <= CHUNK_SIZE + MIN_SIZE, (name, chunk["chunk_index"], len(text))
            # Чанк начинается с названия раздела: без соседей понятно, о чём он.
            assert chunk["section_title"] and text.startswith(chunk["section_title"]), (name, text[:60])
            assert chunk["source_type"] == name.rsplit(".", 1)[1]
            assert "  " not in text, (name, "растянутые пробелы из PDF")


def test_pdf_chunks_keep_page_numbers_and_other_formats_have_none() -> None:
    chunks = _chunks()

    pages = [c["page_number"] for c in chunks["station_handbook.pdf"]]
    assert pages == sorted(pages) and set(pages) == {1, 2}
    assert all(c["page_number"] is None for name in ("field_operations.docx", "equipment_guide.txt") for c in chunks[name])


def test_documents_say_they_are_fictional_and_stay_consistent_with_each_other() -> None:
    texts = {name: "\n".join(c["text"] for c in chunks) for name, chunks in _chunks().items()}

    assert all("Вымышленный документ" in text for text in texts.values())
    # Один и тот же вымысел в разных файлах: каналы связи и устройства согласованы.
    assert "Мост-2" in texts["station_handbook.pdf"] and "Мост-2" in texts["field_operations.docx"]
    assert "Север-1" in texts["station_handbook.pdf"] and "Север-1" in texts["equipment_guide.txt"]
    assert "Шмель-3" in texts["field_operations.docx"] and "Шмель-3" in texts["equipment_guide.txt"]
    # Намеренное сходство терминов: «запасной» значит канал, батареи и аккумулятор в разных файлах.
    assert all("запасн" in text.lower() for text in texts.values())


def test_sample_documents_do_not_depend_on_the_old_kitchen_theme() -> None:
    for name, chunks in _chunks().items():
        text = "\n".join(c["text"] for c in chunks).lower()
        assert "kitchen" not in text and "рецепт" not in text, name


def test_no_kitchen_helper_branding_is_left_in_the_code() -> None:
    files = [ROOT / "bot.py", ROOT / "config.py"]
    for folder in ("app", "evals", "scripts"):
        files += sorted((ROOT / folder).glob("*.py"))
    files += sorted((ROOT / "evals").glob("*.json"))

    offenders = [f.name for f in files if "kitchen" in f.read_text(encoding="utf-8").lower()]

    assert offenders == []


@pytest.mark.asyncio
async def test_all_three_documents_can_be_uploaded_through_the_bot(make_telegram, store) -> None:
    telegram = make_telegram()

    for name, count in EXPECTED_CHUNKS.items():
        await telegram.send_document(name, (SAMPLE_DIR / name).read_bytes())
        assert f"Фрагментов: {count}" in telegram.texts[-1], name

    assert {i["filename"] for i in store.retrieve_context(1, "канал связи", top_k=16)} == set(EXPECTED_CHUNKS)


# --- генератор ---------------------------------------------------------------------------


def test_committed_sample_files_match_what_the_generator_produces(tmp_path: Path) -> None:
    _needs_font()

    generate_sample_docs.generate(tmp_path)

    # Сравниваем содержимое, а не байты, и без учёта переносов строк: другой шрифт (Arial или
    # DejaVu) переносит строки PDF иначе, а текст, разделы, страницы и границы чанков те же.
    def flat(text: str) -> str:
        # Перенос может прийти и после дефиса («Север-» / «1»): склеиваем и такие разрывы.
        return re.sub(r"(?<=\w)-\s+", "-", " ".join(text.split()))

    def essence(chunks: dict[str, list[dict]]) -> dict[str, list[tuple]]:
        return {
            name: [(c["section_title"], c["page_number"], flat(c["text"])) for c in items]
            for name, items in chunks.items()
        }

    assert essence(_chunks(tmp_path)) == essence(_chunks())


def test_generator_output_is_byte_for_byte_reproducible(tmp_path: Path) -> None:
    _needs_font()

    first = generate_sample_docs.generate(tmp_path / "one")
    second = generate_sample_docs.generate(tmp_path / "two")

    for a, b in zip(first, second):
        assert a.read_bytes() == b.read_bytes(), a.name
