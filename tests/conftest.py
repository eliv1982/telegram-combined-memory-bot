"""Общие фикстуры: временный Chroma с офлайн embeddings и поддельный Telegram."""

import asyncio
from collections.abc import Callable
from pathlib import Path

import pytest

import bot
from app.short_memory import reset_store
from app.vector_store import VectorStore
from evals.embedding import STUB_MAX_DISTANCE, LexicalEmbedding
from support import FakeTelegram


@pytest.fixture(scope="session")
def golden_outcomes():
    """Один прогон golden-набора на всю сессию: [(case, trace, failures)]."""
    from evals.harness import run_all

    return asyncio.run(run_all())


@pytest.fixture
def embedding() -> LexicalEmbedding:
    return LexicalEmbedding()


@pytest.fixture
def store(tmp_path: Path, embedding: LexicalEmbedding) -> VectorStore:
    """Настоящий Chroma во временной папке; ключ OpenAI не нужен, порог — у заглушки."""
    return VectorStore(
        persist_directory=tmp_path / "chroma",
        embedding_function=embedding,
        embed_model="stub-embed",
        max_distance=STUB_MAX_DISTANCE,
    )


@pytest.fixture
def make_telegram(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, store: VectorStore
) -> Callable[..., FakeTelegram]:
    """Фабрика: настоящий Dispatcher бота, подключённый к store и заглушке LLM.

    Временные файлы загрузок попадают в tmp_path/sandbox — так видно, что в папке
    ничего не остаётся и ничего не пишется за её пределы.
    """
    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    monkeypatch.setattr("tempfile.tempdir", str(sandbox))
    monkeypatch.setattr(bot, "vector_store", store)
    reset_store()

    def factory(allowed: frozenset[int] = frozenset()) -> FakeTelegram:
        telegram = FakeTelegram(bot.build_dispatcher(allowed))
        monkeypatch.setattr(bot, "get_chat_response", telegram.llm)
        return telegram

    return factory
