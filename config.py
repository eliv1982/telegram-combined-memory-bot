"""Загрузка настроек из переменных окружения."""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
UPLOADS_DIR = DATA_DIR / "uploads"
CHROMA_DIR = DATA_DIR / "chroma"

BOT_TOKEN = os.getenv("BOT_TOKEN", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
CHAT_MODEL = os.getenv("CHAT_MODEL", "gpt-4o-mini")
EMBED_MODEL = os.getenv("EMBED_MODEL", "text-embedding-3-small")

CHUNK_SIZE = 550
CHUNK_OVERLAP = 90
TOP_K_CHUNKS = 4
SHORT_MEMORY_MAXLEN = 10

SUPPORTED_EXTENSIONS = {".txt", ".pdf", ".docx"}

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
