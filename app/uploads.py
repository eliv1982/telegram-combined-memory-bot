"""Имя загруженного файла: только для показа и метаданных, но не для файловой системы."""

from __future__ import annotations

from pathlib import Path, PureWindowsPath

from config import MAX_DISPLAY_FILENAME_LENGTH

DEFAULT_FILENAME = "document"

# Самые длинные «настоящие» расширения короче; всё, что длиннее, считаем частью имени.
_MAX_SUFFIX_LENGTH = 10


def safe_display_filename(raw_name: str | None) -> str:
    """Безопасное для показа имя файла из пользовательского `file_name` Telegram.

    Результат — одно короткое имя без каталогов: `../../x.txt`, `/etc/x.txt`,
    `C:\\dir\\x.txt` и `C:x.txt` дают `x.txt`. Управляющие и невидимые символы удалены.

    Имя никогда не используется как путь: загруженный файл сохраняется под
    фиксированным именем (см. bot.handle_document), а это имя идёт только
    в метаданные и сообщения. PureWindowsPath разбирает и `/`, и `\\`, и диск
    одинаково на любой ОС.
    """
    name = PureWindowsPath(raw_name or "").name
    name = "".join(ch for ch in name if ch.isprintable()).strip()
    if not name or name in {".", ".."}:
        return DEFAULT_FILENAME

    if len(name) > MAX_DISPLAY_FILENAME_LENGTH:
        suffix = Path(name).suffix
        if len(suffix) > _MAX_SUFFIX_LENGTH:
            suffix = ""
        stem = name[: len(name) - len(suffix)]
        name = stem[: MAX_DISPLAY_FILENAME_LENGTH - len(suffix)] + suffix
    return name
