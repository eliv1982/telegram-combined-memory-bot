"""Короткая память: последние N сообщений диалога для каждого user_id."""

from collections import deque
from typing import Any

from config import SHORT_MEMORY_MAXLEN

HistoryMessage = dict[str, str]
_store: dict[int, deque[HistoryMessage]] = {}


def add_message(user_id: int, role: str, content: str) -> None:
    """Добавить сообщение в историю пользователя."""
    if user_id not in _store:
        _store[user_id] = deque(maxlen=SHORT_MEMORY_MAXLEN)
    _store[user_id].append({"role": role, "content": content})


def get_history(user_id: int) -> list[HistoryMessage]:
    """Вернуть копию истории диалога пользователя."""
    if user_id not in _store:
        return []
    return list(_store[user_id])


def clear_history(user_id: int) -> None:
    """Очистить историю диалога пользователя."""
    _store.pop(user_id, None)


def reset_store() -> None:
    """Сбросить хранилище (для тестов)."""
    _store.clear()
