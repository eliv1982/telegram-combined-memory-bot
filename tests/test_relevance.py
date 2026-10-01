"""Порог релевантности офлайн-заглушки: подобран по golden-набору, а не «на глаз».

Расстояние — квадрат L2 между единичными векторами (0 — одно и то же, 2 — ортогональны и
дальше). Порог заглушки должен лежать строго между самым далёким нужным доказательством и
самым близким фрагментом, который отвечать не должен; зазор считается по golden-набору,
так что любое изменение корпуса, чанкинга или порога, съедающее зазор, ломает этот тест.

Это механика CI: числа заглушки ничего не говорят о настоящих embeddings. Порог для
настоящей модели измеряется вручную (evals/calibrate_live.py) и здесь не проверяется;
тесты ниже проверяют только контракт конфигурации: у какой модели какой порог.
"""

from pathlib import Path

import pytest

import config
from app.rag import Outcome, answer_question
from app.vector_store import VectorStore
from config import TOP_K_CHUNKS
from evals.embedding import STUB_MAX_DISTANCE, LexicalEmbedding
from evals.harness import calibration_margins

MIN_MARGIN = 0.05


def test_stub_threshold_sits_inside_the_gap_between_needed_and_unwanted_chunks(golden_outcomes) -> None:
    needed, unwanted = calibration_margins([(case, trace) for case, trace, _ in golden_outcomes])

    assert needed + MIN_MARGIN <= STUB_MAX_DISTANCE <= unwanted - MIN_MARGIN, (
        f"нужное доказательство до {needed:.3f}, лишний фрагмент от {unwanted:.3f}, "
        f"порог заглушки {STUB_MAX_DISTANCE}"
    )


def test_the_nearest_neighbours_are_not_returned_when_nothing_is_relevant(golden_outcomes) -> None:
    irrelevant = [
        trace
        for case, trace, _ in golden_outcomes
        if case["expect"].get("retrieved") is False and trace.ranked and case.get("user", 1) == 1
    ]

    assert irrelevant  # в наборе есть вопросы без ответа в корпусе
    for trace in irrelevant:
        assert trace.reply.chunks == ()  # раньше сюда всегда попадали top-k ближайших
        assert len(trace.ranked) > TOP_K_CHUNKS  # ближайшие были, но дальше порога
        assert trace.ranked[0]["distance"] > STUB_MAX_DISTANCE


def test_top_k_is_small_and_explicit() -> None:
    assert 1 <= TOP_K_CHUNKS <= 5


# --- контракт конфигурации: порог привязан к модели embeddings -------------------------------


def test_the_default_embed_model_has_a_measured_threshold(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("EMBED_MODEL", raising=False)

    model = config.get_embed_model()

    assert model in config.RETRIEVAL_DISTANCE_BY_EMBED_MODEL
    assert config.get_max_retrieval_distance() == config.RETRIEVAL_DISTANCE_BY_EMBED_MODEL[model]


def test_every_configured_threshold_is_a_real_filter() -> None:
    for model, threshold in config.RETRIEVAL_DISTANCE_BY_EMBED_MODEL.items():
        assert 0 < threshold < 2, model  # от 2 и выше проходят даже ортогональные векторы


def test_a_model_without_a_measured_threshold_is_an_error_not_a_borrowed_number() -> None:
    with pytest.raises(ValueError, match="no-such-model") as error:
        config.get_max_retrieval_distance("no-such-model")

    assert "calibrate_live" in str(error.value)  # сказано, как получить порог


def _store(path: Path, *, embed_model: str, max_distance: float | None = None) -> VectorStore:
    return VectorStore(
        persist_directory=path,
        embedding_function=LexicalEmbedding(),
        embed_model=embed_model,
        max_distance=max_distance,
    )


def test_the_store_takes_the_threshold_of_its_embedding_model(tmp_path: Path) -> None:
    model = next(iter(config.RETRIEVAL_DISTANCE_BY_EMBED_MODEL))

    store = _store(tmp_path, embed_model=model)

    assert store.max_distance == config.RETRIEVAL_DISTANCE_BY_EMBED_MODEL[model]


def test_an_explicit_threshold_overrides_the_table(tmp_path: Path) -> None:
    model = next(iter(config.RETRIEVAL_DISTANCE_BY_EMBED_MODEL))

    store = _store(tmp_path, embed_model=model, max_distance=STUB_MAX_DISTANCE)

    assert store.max_distance == STUB_MAX_DISTANCE


def test_an_unmeasured_model_needs_a_threshold_only_when_searching(tmp_path: Path) -> None:
    store = _store(tmp_path, embed_model="unmeasured-model")

    assert store.replace_document(1, "a.txt", [{"text": "Север-1 — основной канал связи."}]) == 1
    with pytest.raises(ValueError, match="unmeasured-model"):
        store.max_distance


@pytest.mark.asyncio
async def test_the_pipeline_filters_by_the_threshold_of_the_store(tmp_path: Path) -> None:
    async def llm(messages: list[dict[str, str]]) -> str:
        return "Ответ."

    outcomes = {}
    for max_distance in (0.0, 99.0):
        store = _store(tmp_path / str(max_distance), embed_model="stub", max_distance=max_distance)
        store.replace_document(1, "a.txt", [{"text": "Север-1 — основной канал связи станции."}])
        reply = await answer_question(
            "Какой канал нужен?", user_id=1, history=[], store=store, llm=llm
        )
        outcomes[max_distance] = reply.outcome

    assert outcomes == {0.0: Outcome.NO_EVIDENCE, 99.0: Outcome.ANSWERED}
