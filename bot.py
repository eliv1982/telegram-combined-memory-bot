"""Kitchen Helper — рабочий Telegram-бот с комбинированной памятью."""

import asyncio
import logging
from pathlib import Path
from typing import Any

from aiogram import Bot, Dispatcher, F
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ParseMode
from aiogram.filters import Command, CommandStart
from aiogram.types import Message

from app.document_loader import chunk_document
from app.llm_client import build_messages, get_chat_response
from app.question_utils import (
    answer_memory_question,
    build_retrieval_query,
    is_follow_up_question,
    is_memory_question,
)
from app.short_memory import add_message, clear_history, get_history
from app.vector_store import VectorStore
from config import (
    SUPPORTED_EXTENSIONS,
    UPLOADS_DIR,
    get_bot_token,
    get_openai_api_key,
    load_env,
)

logger = logging.getLogger(__name__)

# Создаётся в main(): импорт модуля не должен трогать ChromaDB, OpenAI и сеть.
vector_store: VectorStore | None = None


def _user_id(message: Message) -> int:
    if message.from_user is None:
        raise ValueError("Сообщение без from_user")
    return message.from_user.id


def _ensure_upload_dir(user_id: int) -> Path:
    path = UPLOADS_DIR / str(user_id)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _log_retrieval_debug(
    *,
    current_question: str,
    is_follow_up: bool,
    retrieval_query: str,
    context_items: list[dict[str, Any]],
) -> None:
    """Лог перед вызовом OpenAI."""
    logger.info("current_question=%r", current_question)
    logger.info("is_follow_up=%s", is_follow_up)
    logger.info("retrieval_query=%r", retrieval_query)
    for item in context_items:
        logger.info(
            "retrieved source: %s chunk=%s page=%s",
            item.get("filename"),
            item.get("chunk_index"),
            item.get("page_number"),
        )
        preview = (item.get("text") or "")[:120]
        logger.info("chunk preview: %r", preview)


async def cmd_start(message: Message) -> None:
    """Приветствие и описание возможностей."""
    text = (
        "Привет! Я <b>Kitchen Helper</b> — AI-помощник для домашней кухни. "
        "Я могу помнить последние сообщения диалога и отвечать на вопросы "
        "по загруженным TXT/PDF/DOCX-документам с рецептами, правилами замен "
        "и кухонными заметками.\n\n"
        "📄 Загрузите документы — рецепты, FAQ, правила.\n"
        "💬 Задавайте вопросы — учту историю диалога и ваши файлы.\n\n"
        "Команды:\n"
        "/help — инструкция\n"
        "/clear — очистить короткую память"
    )
    await message.answer(text)


async def cmd_help(message: Message) -> None:
    """Краткая инструкция."""
    text = (
        "<b>Kitchen Helper — как пользоваться</b>\n\n"
        "1. Загрузите кухонные документы (TXT / PDF / DOCX): рецепты, FAQ, "
        "заметки по заменам ингредиентов.\n"
        "2. Спросите, что приготовить из продуктов, как адаптировать рецепт "
        "без духовки или что означает правило из ваших файлов.\n"
        "3. Уточняйте короткими фразами («А если без духовки?») — учту контекст.\n"
        "4. Новый самостоятельный вопрос всегда получает ответ по своей теме.\n\n"
        "<b>Примеры</b>\n"
        "• Что приготовить из курицы, риса, моркови и лука?\n"
        "• А если без духовки? (уточнение)\n"
        "• Какие ограничения есть у Kitchen Helper? (новая тема)\n\n"
        "В ответах бот указывает источник: файл и фрагмент/страницу.\n\n"
        "<b>Команды</b>\n"
        "/start — о боте\n"
        "/clear — очистить короткую память\n"
        "/help — эта справка"
    )
    await message.answer(text)


async def cmd_clear(message: Message) -> None:
    """Очистить короткую память пользователя."""
    clear_history(_user_id(message))
    await message.answer("Короткая память очищена. Документы в долгой памяти сохранены.")


async def handle_document(message: Message) -> None:
    """Обработка загруженного документа."""
    if message.document is None:
        return

    user_id = _user_id(message)
    filename = message.document.file_name or "document"
    suffix = Path(filename).suffix.lower()

    if suffix not in SUPPORTED_EXTENSIONS:
        await message.answer(
            f"Формат {suffix} не поддерживается. Отправьте TXT, PDF или DOCX."
        )
        return

    upload_dir = _ensure_upload_dir(user_id)
    local_path = upload_dir / filename

    bot = message.bot
    file = await bot.get_file(message.document.file_id)
    await bot.download_file(file.file_path, destination=local_path)

    try:
        chunks = chunk_document(local_path, filename)
    except Exception as exc:
        logger.exception("Ошибка извлечения и разбиения документа")
        await message.answer(f"Не удалось обработать файл: {exc}")
        return

    if not chunks:
        await message.answer("Файл пустой или не содержит извлекаемого текста.")
        return

    count = vector_store.add_document_chunks(user_id, filename, chunks)
    fragment_word = "фрагмент" if count == 1 else "фрагментов"
    await message.answer(
        f"Документ <b>{filename}</b> добавлен в базу знаний.\n"
        f"Создано {fragment_word}: {count}. "
        f"Можно задавать вопросы по рецептам и правилам."
    )


async def handle_text_question(message: Message) -> None:
    """Ответ на текстовый вопрос: current_question имеет приоритет."""
    if not message.text:
        return

    user_id = _user_id(message)
    current_question = message.text.strip()

    previous_history = get_history(user_id)

    if is_memory_question(current_question):
        reply = answer_memory_question(current_question, previous_history)
        await message.answer(reply)
        add_message(user_id, "user", current_question)
        add_message(user_id, "assistant", reply)
        return

    is_follow_up = is_follow_up_question(current_question)
    retrieval_query = build_retrieval_query(
        current_question,
        previous_history,
        is_follow_up=is_follow_up,
    )

    has_docs = vector_store.has_documents(user_id)
    context_items: list[dict[str, Any]] = []
    if has_docs:
        context_items = vector_store.retrieve_context(user_id, retrieval_query)

    _log_retrieval_debug(
        current_question=current_question,
        is_follow_up=is_follow_up,
        retrieval_query=retrieval_query,
        context_items=context_items,
    )

    messages = build_messages(
        current_question=current_question,
        context_items=context_items,
        history=previous_history,
        include_history=is_follow_up and bool(previous_history),
        use_document_context=has_docs and bool(context_items),
    )

    await message.chat.do("typing")
    try:
        answer = get_chat_response(messages)
    except Exception as exc:
        logger.exception("Ошибка OpenAI API")
        await message.answer(f"Ошибка при генерации ответа: {exc}")
        return

    await message.answer(answer)
    add_message(user_id, "user", current_question)
    add_message(user_id, "assistant", answer)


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

    vector_store = VectorStore()

    bot = Bot(
        token=bot_token,
        default=DefaultBotProperties(parse_mode=ParseMode.HTML),
    )
    dp = Dispatcher()

    dp.message.register(cmd_start, CommandStart())
    dp.message.register(cmd_help, Command("help"))
    dp.message.register(cmd_clear, Command("clear"))
    dp.message.register(handle_document, F.document)
    dp.message.register(handle_text_question, F.text)

    logger.info("Kitchen Helper запущен")
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
