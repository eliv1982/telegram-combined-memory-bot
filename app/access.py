"""Необязательный список разрешённых пользователей (защита ключа OpenAI владельца)."""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from typing import Any

from aiogram import BaseMiddleware
from aiogram.types import Message

logger = logging.getLogger(__name__)

ACCESS_DENIED_TEXT = "Этот бот сейчас доступен только приглашённым пользователям."


class AllowlistMiddleware(BaseMiddleware):
    """Пропускает к обработчикам только сообщения пользователей из allowlist.

    Подключается как outer middleware: отказ происходит до фильтров и обработчиков,
    поэтому у чужого пользователя нет пути к парсингу, embeddings, поиску и LLM.
    """

    def __init__(self, allowed_user_ids: frozenset[int]) -> None:
        self._allowed_user_ids = allowed_user_ids

    async def __call__(
        self,
        handler: Callable[[Message, dict[str, Any]], Awaitable[Any]],
        event: Message,
        data: dict[str, Any],
    ) -> Any:
        user = event.from_user
        if user is not None and user.id in self._allowed_user_ids:
            return await handler(event, data)

        logger.warning(
            "Отказ в доступе: user_id=%s не в ALLOWED_USER_IDS", user.id if user else None
        )
        try:
            await event.answer(ACCESS_DENIED_TEXT)
        except Exception:
            logger.exception("Не удалось отправить сообщение об отказе в доступе")
        return None
