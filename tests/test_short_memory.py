"""Тесты короткой памяти."""

from app.short_memory import add_message, clear_history, get_history, reset_store


def setup_function() -> None:
    reset_store()


def test_short_memory_keeps_at_most_10_messages() -> None:
    user_id = 42
    for i in range(15):
        add_message(user_id, "user", f"message-{i}")

    history = get_history(user_id)
    assert len(history) == 10
    assert history[0]["content"] == "message-5"
    assert history[-1]["content"] == "message-14"


def test_clear_history() -> None:
    user_id = 1
    add_message(user_id, "user", "hello")
    clear_history(user_id)
    assert get_history(user_id) == []
