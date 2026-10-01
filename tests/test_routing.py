"""Маршрутизация: самостоятельный вопрос, уточнение, memory — и запрос для поиска."""

import pytest

from app.routing import Route, route_question

CHANNEL_Q = "Какой канал связи используется на станции?"
FIELD_Q = "Каков минимальный состав полевой группы?"


def _turn(question: str, answer: str = "Ответ.") -> list[dict[str, str]]:
    return [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]


# --- вопрос сам по себе -----------------------------------------------------------------


@pytest.mark.parametrize(
    "question",
    [
        "Что такое калибровка?",  # раньше: подстрока «так» в «такое» делала его уточнением
        "Как перезапустить спектрометр?",
        "Какой канал связи используется на станции?",
        "Какое правило действует ночью?",  # слова старой демо-темы больше ничего не решают
        "Какие ограничения есть у прибора?",
        "Что означают три коротких сигнала?",
        "Калибровка?",  # одно слово без оборота: тема названа, значит самостоятельный
        "А как перезапустить спектрометр?",  # «а» не делает длинный вопрос уточнением
        "А что такое калибровка?",
        "А где находится склад?",
        # Оборот «а если …» сам по себе не делает вопрос уточнением: предмет назван явно.
        "А если спектрометр не отвечает?",
        "А если радиостанция разрядилась?",
        "А если связь пропала?",
        "А что если пойдёт снег?",
        "и запасной канал?",  # «канал» назван — вопрос не требует прошлого
    ],
)
def test_question_that_names_its_own_topic_is_standalone(question: str) -> None:
    history = _turn(FIELD_Q)

    decision = route_question(question, history)

    assert decision.route is Route.STANDALONE
    assert decision.retrieval_query == question
    assert decision.context == ()


@pytest.mark.parametrize(
    ("question", "rule"),
    [
        ("А запасной?", "ellipsis"),
        ("А ночью?", "ellipsis"),
        ("А если он не отвечает?", "anaphora"),
        ("Сколько их должно быть?", "anaphora"),
        ("Как его перезапустить?", "anaphora"),
        ("Что это значит?", "anaphora"),
        ("А что насчёт ночи?", "ellipsis"),
        ("А если без духовки?", "ellipsis"),  # прежний пример тоже остаётся уточнением
        ("А если нет?", "ellipsis"),
        ("А если сломается?", "ellipsis"),  # предмета нет — без прошлого неясно, что сломалось
        ("А сколько стоит?", "ellipsis"),
        ("А почему?", "ellipsis"),
        ("Подробнее", "continuation"),
        ("Расскажи подробнее", "continuation"),
        ("Ещё раз", "continuation"),
    ],
)
def test_question_that_cannot_stand_alone_is_a_follow_up(question: str, rule: str) -> None:
    decision = route_question(question, _turn(CHANNEL_Q))

    assert decision.route is Route.FOLLOW_UP
    assert decision.reason.startswith(rule)


@pytest.mark.parametrize(
    ("fragment", "clause"),
    [
        ("А если сломается?", "А если спектрометр сломается?"),
        ("А если не отвечает?", "А если радиостанция не отвечает?"),
        ("А если ночью?", "А если наступит ночь?"),
    ],
)
def test_continuation_opener_alone_does_not_decide_the_route(fragment: str, clause: str) -> None:
    """Один и тот же оборот: без собственного предмета — уточнение, с предметом — новая тема."""
    history = _turn(CHANNEL_Q)

    assert route_question(fragment, history).route is Route.FOLLOW_UP
    assert route_question(clause, history).route is Route.STANDALONE


@pytest.mark.parametrize(
    "question", ["А если спектрометр не отвечает?", "А если радиостанция разрядилась?"]
)
def test_explicit_subject_after_an_opener_leaves_no_stale_context(question: str) -> None:
    history = _turn(CHANNEL_Q, "Радиоканал «Север-1».") + _turn("А запасной?", "Терминал «Мост-2».")

    decision = route_question(question, history)

    assert decision.route is Route.STANDALONE
    assert decision.retrieval_query == question  # ни «канала», ни «станции», ни «запасного»
    assert decision.context == ()  # LLM истории не получит


def test_a_switch_made_with_an_opener_becomes_the_new_topic_anchor() -> None:
    history = _turn(CHANNEL_Q) + _turn("А если спектрометр не отвечает?")

    decision = route_question("А запасной?", history)

    assert decision.route is Route.FOLLOW_UP
    assert decision.retrieval_query == "А если спектрометр не отвечает?\nА запасной?"
    assert CHANNEL_Q not in decision.retrieval_query


def test_follow_up_without_anything_to_follow_is_standalone() -> None:
    decision = route_question("А запасной?", [])

    assert decision.route is Route.STANDALONE
    assert decision.reason == "no-history"
    assert decision.retrieval_query == "А запасной?"


def test_matching_is_by_whole_words_not_substrings() -> None:
    # «он» внутри «основной», «их» внутри «запасных», «это» внутри «следует»: не местоимения.
    for question in (
        "Какой основной канал связи?",
        "Сколько запасных батарей входит в комплект?",
        "Какое правило следует соблюдать ночью?",
    ):
        assert route_question(question, _turn(CHANNEL_Q)).route is Route.STANDALONE, question


# --- что уходит в поиск -------------------------------------------------------------------


def test_standalone_query_ignores_history_entirely() -> None:
    history = _turn(FIELD_Q, "Минимум три человека.")

    decision = route_question("Как перезапустить спектрометр?", history)

    assert decision.retrieval_query == "Как перезапустить спектрометр?"
    assert "полев" not in decision.retrieval_query.lower()
    assert decision.context == ()


def test_follow_up_query_is_previous_question_plus_current_question_last() -> None:
    history = _turn(CHANNEL_Q, "Радиоканал «Север-1».")

    decision = route_question("А запасной?", history)

    assert decision.retrieval_query == f"{CHANNEL_Q}\nА запасной?"
    # Ответа ассистента в запросе нет: длинный ответ заглушил бы короткое «а запасной?».
    assert "Север-1" not in decision.retrieval_query
    assert decision.context == tuple(history)  # последний вопрос и ответ на него


def test_follow_up_chain_keeps_the_topic_anchor_with_at_most_three_lines() -> None:
    history = (
        _turn(CHANNEL_Q, "Радиоканал «Север-1».")
        + _turn("А запасной?", "Терминал «Мост-2».")
        + _turn("А ночью?", "Так же.")
    )

    decision = route_question("А если он не отвечает?", history)

    # Опорный вопрос темы + последний вопрос + текущий; «А запасной?» из середины цепочки не нужен.
    assert decision.retrieval_query.split("\n") == [CHANNEL_Q, "А ночью?", "А если он не отвечает?"]
    # LLM видит опорный вопрос и последний обмен — ответ на опорный вопрос не передаётся.
    assert [m["content"] for m in decision.context] == [CHANNEL_Q, "А ночью?", "Так же."]


def test_older_topics_do_not_leak_into_a_follow_up() -> None:
    history = _turn(FIELD_Q, "Три человека.") + _turn("Как перезапустить спектрометр?", "Держите кнопку.")

    decision = route_question("А если он не включается?", history)

    assert decision.route is Route.FOLLOW_UP
    assert FIELD_Q not in decision.retrieval_query
    assert decision.retrieval_query == "Как перезапустить спектрометр?\nА если он не включается?"


def test_topic_switch_after_a_chain_resets_the_context() -> None:
    history = _turn(CHANNEL_Q) + _turn("А запасной?")

    switch = route_question("Как перезапустить спектрометр?", history)
    assert switch.route is Route.STANDALONE and switch.retrieval_query == "Как перезапустить спектрометр?"

    # А уточнение после нового вопроса опирается уже на него.
    history += _turn("Как перезапустить спектрометр?")
    follow = route_question("А если он не включается?", history)
    assert follow.retrieval_query.split("\n")[0] == "Как перезапустить спектрометр?"
    assert CHANNEL_Q not in follow.retrieval_query


def test_query_context_is_bounded_even_with_a_long_history() -> None:
    history: list[dict[str, str]] = []
    for n in range(5):
        history += _turn(f"Вопрос про тему {n}?")
    history += _turn("А это?")  # цепочка уточнений на всю глубину

    decision = route_question("А если он не отвечает?", history)

    assert len(decision.retrieval_query.split("\n")) <= 3
    assert len(decision.context) <= 3


# --- memory ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "question",
    [
        "Какой был мой предыдущий вопрос?",
        "какой был предыдущий вопрос",
        "Что я спрашивал до этого?",
        "Что я спрашивала раньше?",
        "Перечисли мои вопросы",
        "Какие вопросы я задавала?",
        "О чём мы говорили?",
        "О чем мы говорили",
        "Что было в прошлом сообщении?",
    ],
)
def test_questions_about_the_dialog_route_to_memory(question: str) -> None:
    decision = route_question(question, _turn(CHANNEL_Q))

    assert decision.route is Route.MEMORY
    assert decision.retrieval_query == ""


@pytest.mark.parametrize(
    "question",
    ["Какой канал связи используется на станции?", "Какой вопрос задавал директор?", "Что такое вопрос?"],
)
def test_ordinary_questions_are_not_memory(question: str) -> None:
    assert route_question(question, _turn(CHANNEL_Q)).route is not Route.MEMORY
