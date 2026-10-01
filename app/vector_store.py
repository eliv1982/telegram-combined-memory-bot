"""Долгая память: embeddings и поиск по ChromaDB."""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any

import chromadb
from chromadb.config import Settings
from openai import OpenAI

from config import (
    CHROMA_DIR,
    OPENAI_MAX_RETRIES,
    OPENAI_TIMEOUT_SECONDS,
    TOP_K_CHUNKS,
    get_embed_model,
    get_max_retrieval_distance,
    get_openai_api_key,
)

logger = logging.getLogger(__name__)

COLLECTION_NAME = "user_documents"
# Имя модели embeddings хранится в metadata коллекции: векторы разных моделей несовместимы.
EMBED_MODEL_KEY = "embed_model"


class OpenAIEmbedder:
    """Embeddings OpenAI с явными timeout и числом повторов.

    Готовая embedding-функция Chroma такие настройки не принимает, и зависший запрос
    держал бы рабочий поток бесконечно. Вызов блокирующий: бот выполняет его в потоке.
    """

    def __init__(self, api_key: str, model: str) -> None:
        if not api_key:
            raise ValueError("OPENAI_API_KEY не задан")
        self._client = OpenAI(
            api_key=api_key, timeout=OPENAI_TIMEOUT_SECONDS, max_retries=OPENAI_MAX_RETRIES
        )
        self._model = model

    def __call__(self, input: list[str]) -> list[list[float]]:
        response = self._client.embeddings.create(model=self._model, input=input)
        return [item.embedding for item in sorted(response.data, key=lambda item: item.index)]


class RetrievedChunk(dict):
    """Результат поиска: text, filename, chunk_index, page_number, distance."""

    text: str
    filename: str
    chunk_index: int
    page_number: int | None
    distance: float | None


class VectorStore:
    """Обёртка над persistent ChromaDB для документов пользователей.

    Методы блокирующие (диск, сеть за embeddings); бот вызывает их через asyncio.to_thread.
    Запись сериализована замком: две одновременные загрузки одного файла иначе могли бы
    перемешать фрагменты старой и новой версии.
    """

    def __init__(
        self,
        persist_directory: Path | None = None,
        *,
        embedding_function: Any | None = None,
        embed_model: str | None = None,
        max_distance: float | None = None,
    ) -> None:
        """embedding_function, embed_model и max_distance нужны тестам и оценке в evals/.

        По умолчанию — OpenAI и порог релевантности из конфига для настроенной модели.
        """
        self._persist_directory = str(persist_directory or CHROMA_DIR)
        self._embed_model = embed_model or get_embed_model()
        self._max_distance = max_distance
        self._write_lock = threading.Lock()
        self._client = chromadb.PersistentClient(
            path=self._persist_directory,
            settings=Settings(anonymized_telemetry=False),
        )
        self._embedding_fn = embedding_function or OpenAIEmbedder(
            get_openai_api_key(), self._embed_model
        )
        # metadata применяется только при создании коллекции; у существующей остаётся прежней.
        self._collection = self._client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=self._embedding_fn,
            metadata={EMBED_MODEL_KEY: self._embed_model},
        )
        self._check_embed_model()

    @property
    def max_distance(self) -> float:
        """Порог релевантности для модели embeddings этого индекса.

        Вычисляется при обращении, а не в конструкторе: индекс, который только пишут или
        читают без порога, модели с измеренным порогом не требует. Для модели без замера
        — ValueError (см. config.get_max_retrieval_distance).
        """
        if self._max_distance is not None:
            return self._max_distance
        return get_max_retrieval_distance(self._embed_model)

    def _check_embed_model(self) -> None:
        """Остановить старт, если индекс построен другой моделью embeddings.

        Миграции и переиндексации нет: смена EMBED_MODEL требует нового индекса.
        Индекс, созданный до появления этой проверки, модели не помнит — для него
        остаётся только ошибка размерности Chroma в логе при первом запросе.
        """
        recorded = (self._collection.metadata or {}).get(EMBED_MODEL_KEY)
        if recorded == self._embed_model:
            return
        if recorded is not None:
            raise RuntimeError(
                f"Индекс документов создан моделью embeddings {recorded!r}, а сейчас "
                f"EMBED_MODEL={self._embed_model!r}: векторы разных моделей несовместимы. "
                "Верните прежнюю модель либо удалите каталог индекса (data/chroma) "
                "и загрузите документы заново."
            )
        if self._collection.count() == 0:
            self._collection.modify(metadata={EMBED_MODEL_KEY: self._embed_model})
        else:
            logger.warning(
                "Индекс создан до проверки модели embeddings, его модель неизвестна. "
                "Если EMBED_MODEL менялась, пересоздайте индекс (data/chroma)."
            )

    def replace_document(
        self,
        user_id: int,
        filename: str,
        chunks: list[dict[str, Any]] | list[str],
    ) -> int:
        """Заменить документ пользователя новой версией целиком.

        Embeddings считаются до записи и вне замка (это сетевой вызов): если они упали,
        прежняя версия не тронута. Затем под замком новые чанки записываются первыми,
        и только потом удаляются оставшиеся от прежней версии (чанки с индексами, которых
        в новой версии нет). Затрагивается только пара (user_id, filename): чужие документы
        и другие файлы пользователя остаются. Пустой список чанков ничего не заменяет
        и возвращает 0.
        """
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
        embeddings = self._embedding_fn(documents)

        with self._write_lock:
            self._collection.upsert(
                ids=ids, documents=documents, embeddings=embeddings, metadatas=metadatas
            )
            stale_ids = set(self._document_ids(user_id, filename)) - set(ids)
            if stale_ids:
                self._collection.delete(ids=sorted(stale_ids))
        return len(documents)

    def delete_document(self, user_id: int, filename: str) -> int:
        """Удалить все чанки документа пользователя; вернуть число удалённых."""
        with self._write_lock:
            ids = self._document_ids(user_id, filename)
            if ids:
                self._collection.delete(ids=ids)
        return len(ids)

    def _document_ids(self, user_id: int, filename: str) -> list[str]:
        result = self._collection.get(
            where={"$and": [{"user_id": user_id}, {"filename": filename}]},
            include=[],
        )
        return list(result["ids"])

    def retrieve_context(
        self,
        user_id: int,
        query: str,
        top_k: int = TOP_K_CHUNKS,
        max_distance: float | None = None,
    ) -> list[dict[str, Any]]:
        """Найти до top_k ближайших фрагментов пользователя с метаданными и distance.

        max_distance — порог релевантности: более далёкие фрагменты отбрасываются, и
        результат может быть пустым. None — без порога (просто ближайшие соседи).
        """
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
            if max_distance is not None and (dist is None or dist > max_distance):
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
