"""Структура и пороги retrieve_context; изоляция пользователей на настоящем Chroma."""

from unittest.mock import MagicMock

from app.vector_store import VectorStore


def _store_with(distances: list[float]) -> VectorStore:
    store = VectorStore.__new__(VectorStore)
    store._collection = MagicMock()
    store._collection.query.return_value = {
        "documents": [[f"фрагмент {i}" for i in range(len(distances))]],
        "metadatas": [[{"filename": "a.txt", "chunk_index": i} for i in range(len(distances))]],
        "distances": [distances],
    }
    store.has_documents = MagicMock(return_value=True)  # type: ignore[method-assign]
    return store


def test_retrieve_context_returns_filename_and_chunk_index() -> None:
    store = VectorStore.__new__(VectorStore)
    store._collection = MagicMock()
    store._collection.query.return_value = {
        "documents": [["Текст фрагмента."]],
        "metadatas": [[{"filename": "field_operations.docx", "chunk_index": 3, "page_number": None}]],
        "distances": [[0.42]],
    }
    store.has_documents = MagicMock(return_value=True)  # type: ignore[method-assign]

    items = store.retrieve_context(user_id=1, query="состав группы", top_k=4)

    assert len(items) == 1
    assert items[0]["text"] == "Текст фрагмента."
    assert items[0]["filename"] == "field_operations.docx"
    assert items[0]["chunk_index"] == 3
    assert items[0]["page_number"] is None
    assert items[0]["distance"] == 0.42


def test_query_relevant_chunks_backward_compatible() -> None:
    store = VectorStore.__new__(VectorStore)
    store.retrieve_context = MagicMock(  # type: ignore[method-assign]
        return_value=[
            {"text": "фрагмент 1", "filename": "a.txt", "chunk_index": 0, "page_number": None, "distance": 0.1}
        ]
    )
    texts = store.query_relevant_chunks(1, "вопрос")
    assert texts == ["фрагмент 1"]


def test_without_a_threshold_all_nearest_chunks_come_back() -> None:
    items = _store_with([0.5, 1.9, 2.0]).retrieve_context(1, "q")

    assert [item["distance"] for item in items] == [0.5, 1.9, 2.0]


def test_chunks_beyond_the_threshold_are_dropped_and_the_result_can_be_empty() -> None:
    store = _store_with([0.5, 1.0, 1.9])

    assert [i["distance"] for i in store.retrieve_context(1, "q", max_distance=1.0)] == [0.5, 1.0]
    assert store.retrieve_context(1, "q", max_distance=0.1) == []


def test_chunk_without_a_distance_is_not_considered_relevant() -> None:
    store = VectorStore.__new__(VectorStore)
    store._collection = MagicMock()
    store._collection.query.return_value = {
        "documents": [["текст"]],
        "metadatas": [[{"filename": "a.txt", "chunk_index": 0}]],
        "distances": [[None]],
    }
    store.has_documents = MagicMock(return_value=True)  # type: ignore[method-assign]

    assert store.retrieve_context(1, "q", max_distance=1.0) == []


def test_top_k_is_passed_to_the_query_and_user_is_always_filtered() -> None:
    store = _store_with([0.1])

    store.retrieve_context(7, "q", top_k=3)

    kwargs = store._collection.query.call_args.kwargs
    assert kwargs["n_results"] == 3
    assert kwargs["where"] == {"user_id": 7}


def test_retrieval_is_scoped_to_the_user_on_a_real_index(store: VectorStore) -> None:
    store.replace_document(1, "a.txt", [{"text": "Канал связи Север-1.", "chunk_index": 0}])
    store.replace_document(2, "b.txt", [{"text": "Канал связи Север-1.", "chunk_index": 0}])

    mine = store.retrieve_context(1, "канал связи", top_k=10)
    nothing = store.retrieve_context(3, "канал связи", top_k=10)

    assert {item["filename"] for item in mine} == {"a.txt"}
    assert nothing == []
