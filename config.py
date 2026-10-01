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


# Чанки считаются в символах. CHUNK_SIZE — обычный предел чанка; чанк короче CHUNK_SIZE // 3
# не остаётся обломком, а поглощает соседний блок (см. app/document_loader.py).
# CHUNK_OVERLAP нужен только когда одну сплошную строку приходится резать по символам.
CHUNK_SIZE = 550
CHUNK_OVERLAP = 90

# Сколько фрагментов максимум уходит в LLM.
TOP_K_CHUNKS = 4

# Какое расстояние ещё считается «релевантным». Chroma отдаёт квадрат L2 между единичными
# векторами (2 − 2·cos): 0 — одинаковые, 2 — ортогональные, 4 — противоположные.
# У каждой модели embeddings свой разброс расстояний, поэтому порог привязан к модели и
# измерен на ней, а не взят «на глаз»: одно число на два пространства векторов было бы
# выдумкой. Замер — `python -m evals.calibrate_live` (только embeddings, нужен ключ владельца,
# в CI и тестах не запускается). У офлайн-заглушки порог свой: evals/embedding.py.
#
# text-embedding-3-small — замер 2026-10-01 на корпусе «Аврора» (16 фрагментов, 45 вопросов
# с доказательством, 14 вопросов не про станцию, 13 про станцию, но без ответа):
#   доказательство в top-4 — до 1.30; ближайший посторонний вопрос — 1.42;
#   «про станцию, но без ответа» — 0.74–1.49, то есть среди нужных; порогом их не отделить.
# Поэтому порог — грубый фильтр явно постороннего, а границу доказательств держит контракт
# NO_ANSWER. 1.40 — запас 0.10 над самым далёким нужным: потерянный нужный фрагмент
# (ложное «нет данных») хуже лишнего вызова LLM, который вернёт NO_ANSWER. Выборка небольшая:
# после смены модели или корпуса замер повторить.
RETRIEVAL_DISTANCE_BY_EMBED_MODEL: dict[str, float] = {
    "text-embedding-3-small": 1.40,
}


def get_max_retrieval_distance(embed_model: str | None = None) -> float:
    """Порог релевантности для модели embeddings (по умолчанию — настроенной в EMBED_MODEL).

    Для модели без замера порога нет, и это ошибка: порог другой модели к её векторам
    не подходит, а «без порога» значит, что в LLM уходят любые ближайшие фрагменты.
    """
    model = embed_model or get_embed_model()
    try:
        return RETRIEVAL_DISTANCE_BY_EMBED_MODEL[model]
    except KeyError:
        known = ", ".join(sorted(RETRIEVAL_DISTANCE_BY_EMBED_MODEL))
        raise ValueError(
            f"Для модели embeddings {model!r} не измерен порог релевантности. "
            "Измерьте его (python -m evals.calibrate_live) и добавьте в "
            f"RETRIEVAL_DISTANCE_BY_EMBED_MODEL в config.py либо верните модель из списка: {known}."
        ) from None


SHORT_MEMORY_MAXLEN = 10

# Внешние вызовы OpenAI (чат и embeddings): без явного лимита зависший запрос держит ответ вечно.
OPENAI_TIMEOUT_SECONDS = 30.0
OPENAI_MAX_RETRIES = 1

SUPPORTED_EXTENSIONS = {".txt", ".pdf", ".docx"}

# Лимиты загрузки. Консервативные значения для небольшого демо-бота на ключе владельца:
# личные заметки и справочные документы на порядки меньше. Проверяются до embeddings.
MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # размер файла, который скачиваем и разбираем
MAX_DOCX_UNCOMPRESSED_BYTES = 25 * 1024 * 1024  # распакованное содержимое DOCX (zip-бомбы)
MAX_PDF_PAGES = 100
MAX_EXTRACTED_CHARS = 150_000  # извлечённый текст, примерно 100 страниц
MAX_CHUNKS_PER_DOCUMENT = 300  # ~150 тыс. символов при размере чанка около 500
MAX_DISPLAY_FILENAME_LENGTH = 100

# Модель отвечает только по найденным фрагментам. Если ответа в них нет, она возвращает
# NO_ANSWER_MARKER, а приложение превращает это в «нет данных» без списка источников.
NO_ANSWER_MARKER = "NO_ANSWER"

SYSTEM_INSTRUCTION = (
    "Ты отвечаешь на вопросы пользователя только по загруженным им документам.\n"
    "Текущий вопрос пользователя имеет приоритет над историей.\n"
    "История дана лишь для того, чтобы понять, к чему относится уточняющий вопрос.\n"
    "Отвечай только по фрагментам из Document context; свои знания не используй.\n"
    f"Если во фрагментах нет ответа на текущий вопрос, ответь ровно одним словом {NO_ANSWER_MARKER}.\n"
    "Не называй источники, файлы, страницы и номера фрагментов: приложение добавит их само."
)

HISTORY_DISCLAIMER = (
    "История ниже дана только для связности. "
    "Не отвечай на старые вопросы, отвечай на текущий."
)
