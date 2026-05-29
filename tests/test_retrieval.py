"""Тесты структуры retrieve_context."""

from unittest.mock import MagicMock

from app.vector_store import VectorStore


def test_retrieve_context_returns_filename_and_chunk_index() -> None:
    store = VectorStore.__new__(VectorStore)
    store._collection = MagicMock()
    store._collection.query.return_value = {
        "documents": [["Текст фрагмента."]],
        "metadatas": [[{"filename": "kitchen_helper_faq_ru.docx", "chunk_index": 3, "page_number": None}]],
        "distances": [[0.42]],
    }

    store.has_documents = MagicMock(return_value=True)  # type: ignore[method-assign]

    items = store.retrieve_context(user_id=1, query="правило одной посуды", top_k=4)

    assert len(items) == 1
    assert items[0]["text"] == "Текст фрагмента."
    assert items[0]["filename"] == "kitchen_helper_faq_ru.docx"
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
