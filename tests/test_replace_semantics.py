"""Повторная загрузка заменяет документ целиком: без «хвоста» старой версии и без влияния на других.

Настоящий Chroma во временной папке, детерминированные офлайн embeddings.
"""

import logging
from pathlib import Path

import chromadb
import pytest
from chromadb.config import Settings

from app.vector_store import EMBED_MODEL_KEY, VectorStore
from evals.embedding import LexicalEmbedding
from support import FailingEmbedding


def _chunks(prefix: str, count: int) -> list[dict]:
    return [
        {"text": f"{prefix} фрагмент {i}", "chunk_index": i, "source_type": "txt"}
        for i in range(count)
    ]


def _texts(store: VectorStore, user_id: int, filename: str) -> set[str]:
    """Все тексты документа пользователя — только через публичный поиск."""
    items = store.retrieve_context(user_id, "любой запрос", top_k=100)
    return {item["text"] for item in items if item["filename"] == filename}


def test_shorter_reupload_leaves_no_stale_chunks(store: VectorStore) -> None:
    store.replace_document(1, "menu.txt", _chunks("старая версия", 5))

    count = store.replace_document(1, "menu.txt", _chunks("новая версия", 2))

    assert count == 2
    assert _texts(store, 1, "menu.txt") == {"новая версия фрагмент 0", "новая версия фрагмент 1"}


def test_longer_reupload_replaces_everything(store: VectorStore) -> None:
    store.replace_document(1, "menu.txt", _chunks("старая версия", 2))

    store.replace_document(1, "menu.txt", _chunks("новая версия", 5))

    assert _texts(store, 1, "menu.txt") == {f"новая версия фрагмент {i}" for i in range(5)}


def test_replacement_does_not_touch_other_users_with_same_filename(store: VectorStore) -> None:
    store.replace_document(1, "menu.txt", _chunks("пользователь 1", 5))
    store.replace_document(2, "menu.txt", _chunks("пользователь 2", 5))

    store.replace_document(1, "menu.txt", _chunks("пользователь 1, v2", 1))

    assert _texts(store, 1, "menu.txt") == {"пользователь 1, v2 фрагмент 0"}
    assert _texts(store, 2, "menu.txt") == {f"пользователь 2 фрагмент {i}" for i in range(5)}


def test_replacement_does_not_touch_other_files_of_the_same_user(store: VectorStore) -> None:
    store.replace_document(1, "a.txt", _chunks("файл A", 4))
    store.replace_document(1, "b.txt", _chunks("файл B", 4))

    store.replace_document(1, "a.txt", _chunks("файл A, v2", 1))

    assert _texts(store, 1, "a.txt") == {"файл A, v2 фрагмент 0"}
    assert _texts(store, 1, "b.txt") == {f"файл B фрагмент {i}" for i in range(4)}


def test_failed_embedding_keeps_the_previous_version(tmp_path: Path) -> None:
    secret = RuntimeError("provider says no")
    store = VectorStore(
        persist_directory=tmp_path,
        embedding_function=FailingEmbedding("СЛОМАТЬ", secret),
        embed_model="stub-embed",
    )
    store.replace_document(1, "menu.txt", _chunks("рабочая версия", 5))

    broken = _chunks("рабочая версия", 2)
    broken[1]["text"] = "СЛОМАТЬ на втором фрагменте"
    with pytest.raises(RuntimeError, match="provider says no"):
        store.replace_document(1, "menu.txt", broken)

    assert _texts(store, 1, "menu.txt") == {f"рабочая версия фрагмент {i}" for i in range(5)}


def test_empty_replacement_does_not_delete_the_previous_version(store: VectorStore) -> None:
    store.replace_document(1, "menu.txt", _chunks("версия", 3))

    assert store.replace_document(1, "menu.txt", []) == 0

    assert len(_texts(store, 1, "menu.txt")) == 3


def test_delete_document_is_scoped_to_user_and_filename(store: VectorStore) -> None:
    store.replace_document(1, "menu.txt", _chunks("1 menu", 3))
    store.replace_document(1, "other.txt", _chunks("1 other", 2))
    store.replace_document(2, "menu.txt", _chunks("2 menu", 4))

    assert store.delete_document(1, "menu.txt") == 3
    assert store.delete_document(1, "menu.txt") == 0  # повторное удаление безопасно

    assert _texts(store, 1, "menu.txt") == set()
    assert len(_texts(store, 1, "other.txt")) == 2
    assert len(_texts(store, 2, "menu.txt")) == 4


@pytest.mark.asyncio
async def test_reupload_through_the_bot_replaces_the_previous_version(
    make_telegram, store: VectorStore
) -> None:
    telegram = make_telegram()
    # Абзацы по 400 символов не склеиваются: 4 абзаца — 4 фрагмента, 1 абзац — 1 фрагмент.
    long_version = "\n\n".join(f"старый {n} " + "я" * 390 for n in range(4))
    short_version = "новый " + "я" * 390

    await telegram.send_document("menu.txt", long_version.encode(), user_id=1)
    await telegram.send_document("menu.txt", long_version.encode(), user_id=2)
    await telegram.send_document("menu.txt", short_version.encode(), user_id=1)

    assert [i["text"] for i in store.retrieve_context(1, "q", top_k=10)] == [short_version]
    assert len(store.retrieve_context(2, "q", top_k=10)) == 4


# --- совместимость индекса и модели embeddings ------------------------------------------


def test_index_remembers_the_embedding_model(tmp_path: Path) -> None:
    VectorStore(persist_directory=tmp_path, embedding_function=LexicalEmbedding(), embed_model="model-a")

    reopened = VectorStore(
        persist_directory=tmp_path, embedding_function=LexicalEmbedding(), embed_model="model-a"
    )

    assert reopened._collection.metadata[EMBED_MODEL_KEY] == "model-a"


def test_opening_an_index_built_with_another_model_fails_clearly(tmp_path: Path) -> None:
    first = VectorStore(
        persist_directory=tmp_path, embedding_function=LexicalEmbedding(), embed_model="model-a"
    )
    first.replace_document(1, "menu.txt", _chunks("версия", 2))

    with pytest.raises(RuntimeError) as error:
        VectorStore(
            persist_directory=tmp_path, embedding_function=LexicalEmbedding(), embed_model="model-b"
        )

    message = str(error.value)
    assert "model-a" in message and "model-b" in message and "EMBED_MODEL" in message
    assert "data/chroma" in message  # что делать


def _legacy_index(path: Path, *, with_documents: bool) -> None:
    """Индекс в том виде, как его создавала версия без проверки модели: без metadata."""
    # Те же Settings, что у VectorStore: Chroma не позволяет открыть один путь с разными.
    client = chromadb.PersistentClient(path=str(path), settings=Settings(anonymized_telemetry=False))
    collection = client.get_or_create_collection("user_documents", embedding_function=LexicalEmbedding())
    if with_documents:
        collection.upsert(
            ids=["1_old.txt_0"],
            documents=["старый документ"],
            metadatas=[{"user_id": 1, "filename": "old.txt", "chunk_index": 0}],
        )


def test_legacy_index_with_documents_still_opens_and_warns(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    _legacy_index(tmp_path, with_documents=True)

    with caplog.at_level(logging.WARNING, logger="app.vector_store"):
        store = VectorStore(
            persist_directory=tmp_path, embedding_function=LexicalEmbedding(), embed_model="model-a"
        )

    assert "модель неизвестна" in caplog.text
    assert store.has_documents(1)  # существующие данные не тронуты


def test_empty_legacy_index_is_stamped_with_the_current_model(tmp_path: Path) -> None:
    _legacy_index(tmp_path, with_documents=False)

    VectorStore(persist_directory=tmp_path, embedding_function=LexicalEmbedding(), embed_model="model-a")

    with pytest.raises(RuntimeError, match="model-a"):
        VectorStore(
            persist_directory=tmp_path, embedding_function=LexicalEmbedding(), embed_model="model-b"
        )
