"""Настройки приложения.

Импорт модуля не читает .env и не меняет окружение. Файл .env загружается явно
через load_env() при старте (bot.main()); значения из окружения читаются функциями
get_*() в момент использования, то есть уже после загрузки .env.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CHROMA_DIR = DATA_DIR / "chroma"


def load_env() -> None:
    """Загрузить .env из корня проекта в окружение (уже заданные переменные не меняются)."""
    load_dotenv(BASE_DIR / ".env")


def get_bot_token() -> str:
    return os.getenv("BOT_TOKEN", "")


def get_openai_api_key() -> str:
    return os.getenv("OPENAI_API_KEY", "")


def get_chat_model() -> str:
    return os.getenv("CHAT_MODEL", "gpt-4o-mini")


def get_embed_model() -> str:
    return os.getenv("EMBED_MODEL", "text-embedding-3-small")


def parse_allowed_user_ids(raw: str | None) -> frozenset[int]:
    """Разобрать список Telegram user id через запятую, например "123456789,987654321".

    Пустое или незаданное значение означает «ограничений нет» (пустое множество).
    Любое другое значение, в котором есть что-то кроме положительных целых чисел,
    — ошибка: опечатка не должна молча выключить защиту.
    """
    if raw is None or not raw.strip():
        return frozenset()

    user_ids: set[int] = set()
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        if not (item.isascii() and item.isdigit() and int(item) > 0):
            raise ValueError(
                "ALLOWED_USER_IDS должен содержать положительные целые Telegram user id "
                f"через запятую, например 123456789,987654321; не распознано: {item[:30]!r}"
            )
        user_ids.add(int(item))

    if not user_ids:
        raise ValueError(
            "ALLOWED_USER_IDS задан, но не содержит ни одного user id. "
            "Чтобы не ограничивать доступ, удалите переменную или оставьте её пустой."
        )
    return frozenset(user_ids)


def get_allowed_user_ids() -> frozenset[int]:
    """Пустое множество — бот открыт для всех (поведение по умолчанию)."""
    return parse_allowed_user_ids(os.getenv("ALLOWED_USER_IDS"))


CHUNK_SIZE = 550
CHUNK_OVERLAP = 90
TOP_K_CHUNKS = 4
SHORT_MEMORY_MAXLEN = 10

SUPPORTED_EXTENSIONS = {".txt", ".pdf", ".docx"}

# Лимиты загрузки. Консервативные значения для небольшого демо-бота на ключе владельца:
# файлы с рецептами и заметками на порядки меньше. Проверяются до embeddings.
MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # размер файла, который скачиваем и разбираем
MAX_DOCX_UNCOMPRESSED_BYTES = 25 * 1024 * 1024  # распакованное содержимое DOCX (zip-бомбы)
MAX_PDF_PAGES = 100
MAX_EXTRACTED_CHARS = 150_000  # извлечённый текст, примерно 100 страниц
MAX_CHUNKS_PER_DOCUMENT = 300  # ~150 тыс. символов при размере чанка около 500
MAX_DISPLAY_FILENAME_LENGTH = 100

SYSTEM_INSTRUCTION = (
    "Ты Kitchen Helper — AI-помощник для домашней кухни.\n"
    "Текущий вопрос пользователя имеет приоритет над историей.\n"
    "История используется только для явно уточняющих вопросов.\n"
    "Если текущий вопрос самодостаточный, не продолжай предыдущую тему.\n"
    "Если document_context содержит ответ на current_question, отвечай по document_context.\n"
    "Если в document_context нет ответа, честно скажи, что в загруженных документах "
    "такой информации не найдено.\n"
    "В конце ответа укажи источник: имя файла и фрагмент/страницу."
)

HISTORY_DISCLAIMER = (
    "История ниже дана только для связности. "
    "Не отвечай на старые вопросы, если текущий вопрос самодостаточный."
)
