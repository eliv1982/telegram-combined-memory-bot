"""Telegram-бот с комбинированной памятью: ответы по документам с учётом диалога."""

import asyncio
import functools
import logging
import tempfile
from collections.abc import Awaitable, Callable
from pathlib import Path

from aiogram import Bot, Dispatcher, F
from aiogram.enums import ChatType, ParseMode
from aiogram.filters import Command, CommandStart
from aiogram.types import Message

from app.access import AllowlistMiddleware
from app.document_loader import DocumentChunk, chunk_document
from app.errors import UserFacingError
from app.llm_client import get_chat_response
from app.rag import answer_question, remember
from app.short_memory import clear_history, get_history
from app.uploads import safe_display_filename
from app.vector_store import VectorStore
from config import (
    MAX_UPLOAD_BYTES,
    SUPPORTED_EXTENSIONS,
    get_allowed_user_ids,
    get_bot_token,
    get_embed_model,
    get_max_retrieval_distance,
    get_openai_api_key,
    load_env,
)

logger = logging.getLogger(__name__)

# Создаётся в main(): импорт модуля не должен трогать ChromaDB, OpenAI и сеть.
vector_store: VectorStore | None = None

TELEGRAM_MESSAGE_LIMIT = 4096

# Единственный текст, который видит пользователь при внутреннем сбое: подробности — в логе.
GENERIC_ERROR_TEXT = "Не удалось выполнить запрос из-за внутренней ошибки. Попробуйте позже."
FILE_PARSE_ERROR_TEXT = (
    "Не удалось прочитать файл. Проверьте, что он не повреждён и не защищён паролем."
)
PRIVATE_ONLY_TEXT = (
    "Документы, вопросы и память доступны только в личном чате с ботом. Напишите мне напрямую."
)


def _user_id(message: Message) -> int:
    if message.from_user is None:
        raise ValueError("Сообщение без from_user")
    return message.from_user.id


def _require_private_chat(message: Message) -> None:
    """Документы и история хранятся по user_id, а не по (chat_id, user_id).

    Поэтому всё, что читает или меняет состояние пользователя, работает только в личном
    чате: в группе ответ с чужим для группы контекстом увидели бы все её участники.
    Вызывать первым, до любого обращения к истории, поиску, embeddings и LLM.
    """
    if message.chat.type != ChatType.PRIVATE:
        raise UserFacingError(PRIVATE_ONLY_TEXT)


async def _reply(
    message: Message, text: str, *, parse_mode: ParseMode | None = None
) -> None:
    """Отправить текст, разбив его на сообщения не длиннее лимита Telegram.

    Разметка включается только явно и только для статических текстов (/start, /help).
    Всё, что содержит чужой текст — ответ модели, имя файла, — уходит как простой
    текст: `<`, `>` и `&` в нём не могут сломать доставку.
    """
    for start in range(0, len(text), TELEGRAM_MESSAGE_LIMIT):
        await message.answer(text[start : start + TELEGRAM_MESSAGE_LIMIT], parse_mode=parse_mode)


def _guarded(
    handler: Callable[[Message], Awaitable[None]],
) -> Callable[[Message], Awaitable[None]]:
    """Любой сбой обработчика превращается в ответ пользователю, а не в тишину.

    UserFacingError — ожидаемая ошибка валидации, её текст показываем как есть.
    Остальное — внутренний сбой: traceback в лог, пользователю общий текст без
    путей, ответов провайдеров и текста исключения.
    """

    @functools.wraps(handler)
    async def wrapper(message: Message) -> None:
        try:
            await handler(message)
        except UserFacingError as exc:
            await _reply_to_error(message, str(exc))
        except Exception:
            user = message.from_user
            logger.exception(
                "Внутренняя ошибка в %s (user_id=%s)", handler.__name__, user.id if user else None
            )
            await _reply_to_error(message, GENERIC_ERROR_TEXT)

    return wrapper


async def _reply_to_error(message: Message, text: str) -> None:
    try:
        await _reply(message, text)
    except Exception:
        logger.exception("Не удалось отправить сообщение об ошибке")


def _upload_too_large_error() -> UserFacingError:
    return UserFacingError(
        f"Файл слишком большой: максимум {MAX_UPLOAD_BYTES // (1024 * 1024)} МБ."
    )


def _parse_upload(local_path: Path, filename: str) -> list[DocumentChunk]:
    """Разобрать файл; сбой парсера (битый, зашифрованный файл) — понятное пользователю сообщение."""
    try:
        return chunk_document(local_path, filename)
    except UserFacingError:
        raise
    except Exception as exc:
        logger.exception("Не удалось разобрать файл %r", filename)
        raise UserFacingError(FILE_PARSE_ERROR_TEXT) from exc


async def cmd_start(message: Message) -> None:
    """Приветствие и описание возможностей."""
    text = (
        "Привет! Я <b>бот с комбинированной памятью</b>: отвечаю на вопросы по вашим "
        "TXT/PDF/DOCX-документам и помню ход диалога.\n\n"
        "📄 Загрузите документы.\n"
        "💬 Задавайте вопросы — под ответом я укажу источники: файл, страницу и фрагмент. "
        "Короткие уточнения («А запасной?») понимаю по предыдущему вопросу, а новый "
        "самостоятельный вопрос ищу только по его собственному тексту.\n\n"
        "Команды:\n"
        "/help — инструкция\n"
        "/clear — очистить короткую память"
    )
    await _reply(message, text, parse_mode=ParseMode.HTML)


async def cmd_help(message: Message) -> None:
    """Краткая инструкция."""
    text = (
        "<b>Как пользоваться</b>\n\n"
        "1. Загрузите документы (TXT / PDF / DOCX).\n"
        "2. Задайте вопрос — отвечу только по вашим документам и укажу источники.\n"
        "3. Уточняйте короткими фразами («А запасной?», «А ночью?») — учту предыдущий вопрос.\n"
        "4. Новый самостоятельный вопрос ищется только по своему тексту, без прошлой темы.\n"
        "5. Если в документах ответа нет, я так и скажу.\n\n"
        "<b>Примеры</b> (файлы из sample_docs/ — вымышленная станция «Аврора»)\n"
        "• Какой канал связи используется на станции?\n"
        "• А запасной? (уточнение)\n"
        "• Как перезапустить спектрометр? (новая тема)\n\n"
        "<b>Команды</b>\n"
        "/start — о боте\n"
        "/clear — очистить короткую память\n"
        "/help — эта справка"
    )
    await _reply(message, text, parse_mode=ParseMode.HTML)


@_guarded
async def cmd_clear(message: Message) -> None:
    """Очистить короткую память пользователя."""
    _require_private_chat(message)
    clear_history(_user_id(message))
    await _reply(message, "Короткая память очищена. Документы в долгой памяти сохранены.")


@_guarded
async def handle_document(message: Message) -> None:
    """Обработка загруженного документа.

    Исходный файл нужен только на время разбора, поэтому он скачивается во временную
    папку под фиксированным именем и удаляется сразу после. Имя от клиента — только
    метаданные и показ: ни в какой путь на диске оно не попадает.
    """
    if message.document is None:
        return
    _require_private_chat(message)

    user_id = _user_id(message)
    document = message.document
    filename = safe_display_filename(document.file_name)
    suffix = Path(filename).suffix.lower()

    if suffix not in SUPPORTED_EXTENSIONS:
        raise UserFacingError(
            f"Формат {suffix or 'без расширения'} не поддерживается. Отправьте TXT, PDF или DOCX."
        )
    if document.file_size is not None and document.file_size > MAX_UPLOAD_BYTES:
        raise _upload_too_large_error()

    # Своя папка на каждую загрузку: одновременные загрузки (в том числе разных
    # пользователей с одинаковым именем файла) не могут перезаписать друг друга.
    with tempfile.TemporaryDirectory(prefix="docbot_", ignore_cleanup_errors=True) as tmp:
        local_path = Path(tmp) / f"upload{suffix}"
        bot = message.bot
        file = await bot.get_file(document.file_id)
        await bot.download_file(file.file_path, destination=local_path)
        # file_size от Telegram необязателен, поэтому проверяем и фактический размер.
        if local_path.stat().st_size > MAX_UPLOAD_BYTES:
            raise _upload_too_large_error()
        # Разбор PDF/DOCX — CPU и диск: в поток, чтобы остальные пользователи не ждали.
        chunks = await asyncio.to_thread(_parse_upload, local_path, filename)

    if not chunks:
        raise UserFacingError("Файл пустой или не содержит извлекаемого текста.")

    # Embeddings — сетевой вызов, запись в Chroma — диск: тоже в поток.
    count = await asyncio.to_thread(vector_store.replace_document, user_id, filename, chunks)
    await _reply(
        message,
        f"Документ «{filename}» добавлен в базу знаний.\n"
        f"Фрагментов: {count}. Можно задавать вопросы по документу.",
    )


@_guarded
async def handle_text_question(message: Message) -> None:
    """Ответ на текстовый вопрос: маршрутизация, поиск и источники — в app.rag."""
    if not message.text:
        return
    _require_private_chat(message)

    user_id = _user_id(message)
    question = message.text.strip()

    async def show_typing() -> None:
        await message.chat.do("typing")

    reply = await answer_question(
        question,
        user_id=user_id,
        history=get_history(user_id),
        store=vector_store,
        llm=get_chat_response,
        before_llm=show_typing,
    )
    await _reply(message, reply.text)
    remember(user_id, question, reply)


def build_dispatcher(allowed_user_ids: frozenset[int] = frozenset()) -> Dispatcher:
    """Dispatcher с обработчиками; при непустом allowed_user_ids — только для этих пользователей."""
    dp = Dispatcher()

    if allowed_user_ids:
        dp.message.outer_middleware(AllowlistMiddleware(allowed_user_ids))

    dp.message.register(cmd_start, CommandStart())
    dp.message.register(cmd_help, Command("help"))
    dp.message.register(cmd_clear, Command("clear"))
    dp.message.register(handle_document, F.document)
    dp.message.register(handle_text_question, F.text)
    return dp


async def main() -> None:
    global vector_store

    logging.basicConfig(level=logging.INFO)

    # .env читается только здесь, до того как из окружения берутся секреты.
    load_env()

    bot_token = get_bot_token()
    if not bot_token:
        raise RuntimeError("BOT_TOKEN не задан. Создайте файл .env по образцу .env.example")
    if not get_openai_api_key():
        raise RuntimeError("OPENAI_API_KEY не задан. Создайте файл .env по образцу .env.example")

    # Ошибка в ALLOWED_USER_IDS должна остановить старт, а не молча открыть бота всем.
    allowed_user_ids = get_allowed_user_ids()
    if allowed_user_ids:
        logger.info("Доступ ограничен: разрешённых пользователей — %d", len(allowed_user_ids))
    else:
        logger.warning(
            "ALLOWED_USER_IDS не задан: бот открыт для всех, расходы идут на ключ OpenAI владельца"
        )

    # Модель embeddings без измеренного порога релевантности не должна доходить до первого вопроса.
    logger.info(
        "Порог релевантности поиска: %.2f (модель embeddings %s)",
        get_max_retrieval_distance(),
        get_embed_model(),
    )

    vector_store = VectorStore()

    # Без глобального parse_mode: ответы модели и имена файлов — произвольный текст.
    bot = Bot(token=bot_token)
    dp = build_dispatcher(allowed_user_ids)

    logger.info("Бот запущен")
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
