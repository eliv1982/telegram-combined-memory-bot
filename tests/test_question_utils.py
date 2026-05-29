"""Тесты определения follow-up и retrieval query."""

from app.question_utils import (
    build_retrieval_query,
    is_follow_up_question,
)


def test_standalone_kitchen_helper_limits() -> None:
    assert is_follow_up_question("Какие ограничения есть у Kitchen Helper?") is False


def test_standalone_one_pot_rule() -> None:
    assert is_follow_up_question("Что означает правило одной посуды?") is False


def test_follow_up_without_oven() -> None:
    assert is_follow_up_question("А если без духовки?") is True


def test_follow_up_simpler() -> None:
    assert is_follow_up_question("а можно проще?") is True


def test_retrieval_query_standalone_equals_current() -> None:
    current = "Какие ограничения есть у Kitchen Helper?"
    history = [
        {"role": "user", "content": "Что означает правило одной посуды?"},
        {"role": "assistant", "content": "Правило одной посуды..."},
    ]
    query = build_retrieval_query(current, history, is_follow_up=False)
    assert query == current


def test_retrieval_query_follow_up_includes_last_user() -> None:
    current = "А если без духовки?"
    last = "Что приготовить из курицы, риса, моркови и лука?"
    history = [
        {"role": "user", "content": last},
        {"role": "assistant", "content": "Курица с рисом..."},
    ]
    query = build_retrieval_query(current, history, is_follow_up=True)
    assert query == f"{last}\n{current}"
