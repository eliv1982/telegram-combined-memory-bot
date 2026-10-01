"""Помощники для тестов: офлайн embeddings и поддельный Telegram поверх настоящего Dispatcher."""

from __future__ import annotations

import asyncio
import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from aiogram import Bot, Dispatcher
from aiogram.client.session.base import BaseSession
from aiogram.types import File, Message

_AUTO = object()


class HashEmbedding:
    """Детерминированные офлайн embeddings; считает вызовы (в сеть не ходит)."""

    def __init__(self, dim: int = 8) -> None:
        self.dim = dim
        self.calls = 0

    def __call__(self, input: list[str]) -> list[list[float]]:
        self.calls += 1
        return [self._vector(text) for text in input]

    def _vector(self, text: str) -> list[float]:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        return [byte / 255 for byte in digest[: self.dim]]


class FailingEmbedding(HashEmbedding):
    """Падает на любом тексте с маркером — как провайдер, отклонивший запрос."""

    def __init__(self, marker: str, error: Exception, dim: int = 8) -> None:
        super().__init__(dim)
        self.marker = marker
        self.error = error

    def __call__(self, input: list[str]) -> list[list[float]]:
        if any(self.marker in text for text in input):
            raise self.error
        return super().__call__(input)


@dataclass
class Sent:
    chat_id: int
    text: str
    parse_mode: str | None


class FakeTelegramSession(BaseSession):
    """Вместо HTTP записывает исходящие вызовы и отдаёт заранее заданные файлы."""

    def __init__(self) -> None:
        super().__init__()
        self.sent: list[Sent] = []
        self.api_calls: list[str] = []
        self.files: dict[str, bytes] = {}
        self.failures: dict[str, Exception] = {}

    async def close(self) -> None:
        return None

    async def make_request(self, bot: Bot, method: Any, timeout: int | None = None) -> Any:
        api = method.__api_method__
        self.api_calls.append(api)
        if api in self.failures:
            raise self.failures[api]
        if api == "sendMessage":
            # Эффективный parse_mode: явный или из настроек бота по умолчанию.
            parse_mode = self.prepare_value(method.parse_mode, bot=bot, files={}, _dumps_json=False)
            self.sent.append(Sent(method.chat_id, method.text, parse_mode))
            return Message.model_validate(
                {
                    "message_id": len(self.sent),
                    "date": 1_700_000_000,
                    "chat": {"id": method.chat_id, "type": "private"},
                    "text": method.text,
                },
                context={"bot": bot},
            )
        if api == "sendChatAction":
            return True
        if api == "getFile":
            return File(file_id=method.file_id, file_unique_id=method.file_id, file_path=method.file_id)
        raise AssertionError(f"Неожиданный вызов Telegram API: {api}")

    async def stream_content(
        self,
        url: str,
        headers: dict[str, Any] | None = None,
        timeout: int = 30,
        chunk_size: int = 65536,
        raise_for_status: bool = True,
    ):
        self.api_calls.append("download")
        # Отдаём управление, чтобы одновременные загрузки реально перемежались.
        await asyncio.sleep(0)
        if "download" in self.failures:
            raise self.failures["download"]
        yield self.files[url.rsplit("/", 1)[-1]]


@dataclass
class LlmStub:
    """Подмена bot.get_chat_response: без сети, с записью вызовов."""

    answer: str = "Тестовый ответ"
    error: Exception | None = None
    calls: list[list[dict[str, str]]] = field(default_factory=list)

    def __call__(self, messages: list[dict[str, str]]) -> str:
        self.calls.append(messages)
        if self.error is not None:
            raise self.error
        return self.answer


class FakeTelegram:
    """Настоящий Dispatcher бота + Bot с поддельной сессией."""

    def __init__(self, dispatcher: Dispatcher) -> None:
        self.session = FakeTelegramSession()
        self.bot = Bot(token="123456:TEST-TOKEN", session=self.session)
        self.dispatcher = dispatcher
        self.download_destinations: list[Path] = []
        self.llm = LlmStub()
        self._update_id = 0
        self._file_id = 0

        original = self.bot.download_file

        async def spy(file_path: Any, destination: Any = None, **kwargs: Any) -> Any:
            self.download_destinations.append(Path(destination))
            return await original(file_path, destination=destination, **kwargs)

        self.bot.download_file = spy  # type: ignore[method-assign]

    @property
    def sent(self) -> list[Sent]:
        return self.session.sent

    @property
    def texts(self) -> list[str]:
        return [item.text for item in self.session.sent]

    async def send_text(self, text: str, *, user_id: int | None = 1, chat_type: str = "private") -> None:
        await self._feed(user_id, chat_type, {"text": text})

    async def send_document(
        self,
        filename: str | None,
        content: bytes,
        *,
        user_id: int | None = 1,
        chat_type: str = "private",
        file_size: Any = _AUTO,
    ) -> None:
        self._file_id += 1
        file_id = f"f{self._file_id}"
        self.session.files[file_id] = content
        document: dict[str, Any] = {"file_id": file_id, "file_unique_id": file_id}
        if filename is not None:
            document["file_name"] = filename
        size = len(content) if file_size is _AUTO else file_size
        if size is not None:
            document["file_size"] = size
        await self._feed(user_id, chat_type, {"document": document})

    async def _feed(self, user_id: int | None, chat_type: str, payload: dict[str, Any]) -> None:
        self._update_id += 1
        chat_id = user_id if (chat_type == "private" and user_id is not None) else -1001
        message: dict[str, Any] = {
            "message_id": self._update_id,
            "date": 1_700_000_000,
            "chat": {"id": chat_id, "type": chat_type},
            **payload,
        }
        if user_id is not None:
            message["from"] = {"id": user_id, "is_bot": False, "first_name": "Тест"}
        await self.dispatcher.feed_raw_update(
            self.bot, {"update_id": self._update_id, "message": message}
        )
