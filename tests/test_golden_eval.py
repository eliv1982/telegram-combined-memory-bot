"""Golden-набор на корпусе «Аврора»: каждый сценарий — отдельный тест, плюс проверка, что оценка не пустая.

Оценка офлайн и детерминированная (заглушка embeddings, скриптованный LLM). Она проверяет то,
что приложение гарантирует само: маршрут, запрос поиска, найденные фрагменты, границу «нет
данных», источники, изоляцию и обход поиска для memory. Смысл ответа модели она не проверяет.
"""

import asyncio
from collections import Counter
from pathlib import Path

import pytest

import app.rag as rag
import app.routing as routing
from app.short_memory import add_message
from evals.harness import Harness, load_cases

CASES = load_cases()
REQUIRED_CATEGORIES = {
    "direct",
    "multi_chunk",
    "follow_up",
    "topic_switch",
    "memory",
    "unanswerable",
    "adversarial",
    "isolation",
}


@pytest.mark.parametrize("case_id", [case["id"] for case in CASES])
def test_golden_case(case_id: str, golden_outcomes) -> None:
    (case, trace, failures) = next(o for o in golden_outcomes if o[0]["id"] == case_id)

    assert failures == [], f"{case['turns']} -> {trace.reply.outcome.value}: {failures}"


def test_golden_set_is_not_trivially_small_or_lopsided() -> None:
    by_category = Counter(case["category"] for case in CASES)

    assert 20 <= len(CASES) <= 35
    assert set(by_category) == REQUIRED_CATEGORIES
    assert min(by_category.values()) >= 3
    assert len({case["id"] for case in CASES}) == len(CASES)


def test_golden_set_covers_the_conversation_aware_behaviours() -> None:
    expectations = [case["expect"] for case in CASES]

    assert any(e.get("route") == "follow_up" and e.get("context_needed") for e in expectations)
    assert any(e.get("route") == "standalone" and e.get("query_excludes") for e in expectations)
    assert any(e.get("outcome") == "memory" and e.get("embedding_called") is False for e in expectations)
    assert any(e.get("outcome") == "no_evidence" and e.get("retrieved") is False for e in expectations)
    assert any(e.get("outcome") == "no_documents" for e in expectations)
    assert any(len(e.get("sources_include", [])) >= 2 for e in expectations)  # несколько источников


# --- оценка ловит поломки: каждая «мутация» должна провалить свои сценарии -------------------


def _run(case_ids: set[str], workdir: Path) -> dict[str, list[str]]:
    async def go() -> dict[str, list[str]]:
        harness = Harness(workdir)
        results = {}
        for case in CASES:
            if case["id"] in case_ids:
                _, failures = await harness.run_case(case, workdir)
                results[case["id"]] = failures
        return results

    return asyncio.run(go())


def test_eval_catches_a_router_that_treats_everything_as_a_follow_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ids = {c["id"] for c in CASES if c["category"] == "topic_switch"}
    monkeypatch.setattr("app.routing._dependency", lambda question: "always")

    results = _run(ids, tmp_path)

    assert all(results[case_id] for case_id in ids), results  # просочившаяся тема видна везде


def test_eval_catches_a_router_that_trusts_a_continuation_opener_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_dependency = routing._dependency

    def opener_wins(question: str) -> str | None:
        return "opener" if routing._normalize(question).startswith("а если") else real_dependency(question)

    monkeypatch.setattr("app.routing._dependency", opener_wins)
    ids = {"switch-if-opener-names-its-own-subject", "switch-if-opener-radio-subject"}

    results = _run(ids, tmp_path)

    assert all(results[case_id] for case_id in ids), results  # просочилась тема предыдущего вопроса


def test_eval_catches_a_missing_relevance_threshold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ids = {"unanswerable-director-birthday", "unanswerable-wifi-password", "isolation-other-users-corpus-invisible"}
    monkeypatch.setattr("evals.harness.STUB_MAX_DISTANCE", 99.0)

    results = _run(ids, tmp_path)

    assert all(results[case_id] for case_id in ids), results


def test_eval_catches_a_memory_question_that_answers_itself(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def remember_everything(user_id: int, question: str, reply) -> None:
        add_message(user_id, "user", question.strip())
        add_message(user_id, "assistant", reply.answer or reply.text)

    monkeypatch.setattr("evals.harness.remember", remember_everything)

    results = _run({"memory-does-not-answer-itself", "memory-turn-is-not-follow-up-context"}, tmp_path)

    assert all(results.values()), results


def test_eval_catches_a_footer_that_is_not_built_from_retrieval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(rag, "format_sources_footer", lambda sources: "Источники:\n• ghost.pdf — фрагмент 1")

    results = _run({"direct-comm-channel"}, tmp_path)

    assert results["direct-comm-channel"]
