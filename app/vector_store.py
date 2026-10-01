"""Долгая память: embeddings и поиск по ChromaDB."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import chromadb
from chromadb.config import Settings
from chromadb.utils import embedding_functions

from config import CHROMA_DIR, TOP_K_CHUNKS, get_embed_model, get_openai_api_key

COLLECTION_NAME = "user_documents"


class RetrievedChunk(dict):
    """Результат поиска: text, filename, chunk_index, page_number, distance."""

    text: str
    filename: str
    chunk_index: int
    page_number: int | None
    distance: float | None


class VectorStore:
    """Обёртка над persistent ChromaDB для документов пользователей."""

    def __init__(self, persist_directory: Path | None = None) -> None:
        self._persist_directory = str(persist_directory or CHROMA_DIR)
        self._client = chromadb.PersistentClient(
            path=self._persist_directory,
            settings=Settings(anonymized_telemetry=False),
        )
        self._embedding_fn = embedding_functions.OpenAIEmbeddingFunction(
            api_key=get_openai_api_key(),
            model_name=get_embed_model(),
        )
        self._collection = self._client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=self._embedding_fn,
        )

    def add_document_chunks(
        self,
        user_id: int,
        filename: str,
        chunks: list[dict[str, Any]] | list[str],
    ) -> int:
        """Сохранить чанки документа в ChromaDB."""
        if not chunks:
            return 0

        documents: list[str] = []
        metadatas: list[dict[str, Any]] = []

        for i, chunk in enumerate(chunks):
            if isinstance(chunk, str):
                text = chunk
                meta = {
                    "user_id": user_id,
                    "filename": filename,
                    "chunk_index": i,
                    "source_type": Path(filename).suffix.lstrip("."),
                }
            else:
                text = chunk["text"]
                meta = {
                    "user_id": user_id,
                    "filename": filename,
                    "chunk_index": int(chunk.get("chunk_index", i)),
                    "source_type": str(chunk.get("source_type", Path(filename).suffix.lstrip("."))),
                }
                page = chunk.get("page_number")
                if page is not None:
                    meta["page_number"] = int(page)
                section = chunk.get("section_title")
                if section:
                    meta["section_title"] = str(section)[:200]

            documents.append(text)
            metadatas.append(meta)

        ids = [f"{user_id}_{filename}_{meta['chunk_index']}" for meta in metadatas]
        self._collection.upsert(ids=ids, documents=documents, metadatas=metadatas)
        return len(documents)

    def retrieve_context(
        self,
        user_id: int,
        query: str,
        top_k: int = TOP_K_CHUNKS,
    ) -> list[dict[str, Any]]:
        """Найти top_k релевантных фрагментов с метаданными и distance."""
        if not self.has_documents(user_id):
            return []

        result = self._collection.query(
            query_texts=[query],
            n_results=top_k,
            where={"user_id": user_id},
            include=["documents", "metadatas", "distances"],
        )

        documents = (result.get("documents") or [[]])[0]
        metadatas = (result.get("metadatas") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]

        items: list[dict[str, Any]] = []
        for doc, meta, dist in zip(documents, metadatas, distances):
            if not doc:
                continue
            page = meta.get("page_number")
            items.append(
                {
                    "text": doc,
                    "filename": meta.get("filename", ""),
                    "chunk_index": int(meta.get("chunk_index", 0)),
                    "page_number": int(page) if page is not None else None,
                    "section_title": meta.get("section_title"),
                    "distance": float(dist) if dist is not None else None,
                }
            )
        return items

    def query_relevant_chunks(self, user_id: int, query: str, top_k: int = TOP_K_CHUNKS) -> list[str]:
        """Совместимость: вернуть только тексты найденных фрагментов."""
        return [item["text"] for item in self.retrieve_context(user_id, query, top_k=top_k)]

    def has_documents(self, user_id: int) -> bool:
        """Проверить, есть ли у пользователя загруженные документы."""
        result = self._collection.get(where={"user_id": user_id}, limit=1)
        return bool(result.get("ids"))
