"""Источники ответа строит приложение по метаданным найденных фрагментов, а не модель.

Модель не получает права называть источники: она видит только фрагменты. Список под
ответом собирается из того, что реально вернул поиск, поэтому сослаться на файл, которого
не находили, он не может.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Source:
    filename: str
    chunk_index: int  # как в индексе, с нуля; пользователю показывается с единицы
    page: int | None = None

    @property
    def locator(self) -> str:
        fragment = f"фрагмент {self.chunk_index + 1}"
        return f"стр. {self.page}, {fragment}" if self.page is not None else fragment


def sources_from_chunks(chunks: list[dict[str, Any]] | tuple[dict[str, Any], ...]) -> list[Source]:
    """Источники найденных фрагментов в порядке релевантности, без повторов."""
    sources: list[Source] = []
    for chunk in chunks:
        source = Source(
            filename=str(chunk.get("filename", "")),
            chunk_index=int(chunk.get("chunk_index", 0)),
            page=chunk.get("page_number"),
        )
        if source not in sources:
            sources.append(source)
    return sources


def format_sources_footer(sources: list[Source]) -> str:
    if not sources:
        return ""
    lines = [f"• {source.filename} — {source.locator}" for source in sources]
    return "Источники:\n" + "\n".join(lines)
