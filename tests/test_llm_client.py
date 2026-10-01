"""Внешние вызовы OpenAI: асинхронный чат и embeddings — с явными timeout и числом повторов."""

from pathlib import Path
from types import SimpleNamespace

import pytest

import app.llm_client as llm_client
import app.vector_store as vector_store
from app.vector_store import OpenAIEmbedder, VectorStore
from config import OPENAI_MAX_RETRIES, OPENAI_TIMEOUT_SECONDS
from evals.embedding import LexicalEmbedding


class FakeAsyncOpenAI:
    instances: list["FakeAsyncOpenAI"] = []

    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs
        self.requests: list[dict] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))
        FakeAsyncOpenAI.instances.append(self)

    async def _create(self, **kwargs):
        self.requests.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="  Ответ  "))])


class FakeOpenAI:
    """Синхронный клиент для embeddings: отдаёт данные в обратном порядке, как может API."""

    instances: list["FakeOpenAI"] = []

    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs
        self.requests: list[dict] = []
        self.embeddings = SimpleNamespace(create=self._create)
        FakeOpenAI.instances.append(self)

    def _create(self, *, model: str, input: list[str]):
        self.requests.append({"model": model, "input": input})
        vectors = LexicalEmbedding(dim=64)(input)
        data = [SimpleNamespace(index=i, embedding=vector) for i, vector in enumerate(vectors)]
        return SimpleNamespace(data=list(reversed(data)))


@pytest.fixture(autouse=True)
def _reset(monkeypatch: pytest.MonkeyPatch):
    FakeAsyncOpenAI.instances.clear()
    FakeOpenAI.instances.clear()
    llm_client.reset_client()
    yield
    llm_client.reset_client()


@pytest.mark.asyncio
async def test_chat_uses_the_async_client_with_explicit_timeout_and_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(llm_client, "AsyncOpenAI", FakeAsyncOpenAI)

    answer = await llm_client.get_chat_response([{"role": "user", "content": "привет"}])

    assert answer == "Ответ"  # обрезан по краям
    (client,) = FakeAsyncOpenAI.instances
    assert client.kwargs["timeout"] == OPENAI_TIMEOUT_SECONDS
    assert client.kwargs["max_retries"] == OPENAI_MAX_RETRIES
    assert client.kwargs["api_key"] == "test-key"
    assert client.requests[0]["messages"] == [{"role": "user", "content": "привет"}]


@pytest.mark.asyncio
async def test_chat_client_is_created_once(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(llm_client, "AsyncOpenAI", FakeAsyncOpenAI)

    await llm_client.get_chat_response([{"role": "user", "content": "1"}])
    await llm_client.get_chat_response([{"role": "user", "content": "2"}])

    assert len(FakeAsyncOpenAI.instances) == 1


def test_timeouts_are_finite_and_practical() -> None:
    assert 0 < OPENAI_TIMEOUT_SECONDS <= 60
    assert 0 <= OPENAI_MAX_RETRIES <= 2


def test_embedder_sets_timeout_and_retries_and_restores_input_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(vector_store, "OpenAI", FakeOpenAI)

    embedder = OpenAIEmbedder("test-key", "text-embedding-3-small")
    vectors = embedder(["канал связи", "бассейн открыт"])

    (client,) = FakeOpenAI.instances
    assert client.kwargs["timeout"] == OPENAI_TIMEOUT_SECONDS
    assert client.kwargs["max_retries"] == OPENAI_MAX_RETRIES
    assert client.requests == [{"model": "text-embedding-3-small", "input": ["канал связи", "бассейн открыт"]}]
    assert vectors == LexicalEmbedding(dim=64)(["канал связи", "бассейн открыт"])  # порядок восстановлен


def test_embedder_requires_an_api_key() -> None:
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        OpenAIEmbedder("", "text-embedding-3-small")


def test_embedder_works_inside_a_real_chroma_index(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(vector_store, "OpenAI", FakeOpenAI)
    store = VectorStore(
        persist_directory=tmp_path,
        embedding_function=OpenAIEmbedder("test-key", "stub-model"),
        embed_model="stub-model",
    )

    store.replace_document(1, "a.txt", [{"text": "Канал связи — Север-1.", "chunk_index": 0}])
    items = store.retrieve_context(1, "канал связи")

    assert [item["filename"] for item in items] == ["a.txt"]


def test_default_vector_store_builds_the_embedder_from_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "env-key")
    monkeypatch.setattr(vector_store, "OpenAI", FakeOpenAI)

    VectorStore(persist_directory=tmp_path)

    (client,) = FakeOpenAI.instances
    assert client.kwargs["api_key"] == "env-key"
