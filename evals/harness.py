"""Офлайн-оценка: корпус «Аврора» + заглушка embeddings + сценарии из golden_cases.json.

Каждый сценарий — последовательность вопросов одного пользователя через настоящий
`app.rag.answer_question` и настоящий Chroma; LLM подменён скриптованной заглушкой, поэтому
проверяется то, что приложение гарантирует само: маршрут, запрос поиска, найденные
фрагменты, граница «нет данных», источники, изоляция пользователей и обход поиска для
вопросов о диалоге. Что именно ответит модель, оценка не проверяет и не притворяется,
что проверяет.
"""

from __future__ import annotations

import json
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.citations import format_sources_footer, sources_from_chunks
from app.document_loader import chunk_document
from app.rag import NO_DOCUMENTS_TEXT, NO_EVIDENCE_TEXT, Outcome, Reply, answer_question, remember
from app.routing import Route
from app.short_memory import get_history, reset_store
from app.vector_store import VectorStore
from config import NO_ANSWER_MARKER
from evals.embedding import STUB_MAX_DISTANCE, LexicalEmbedding

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DIR = ROOT / "sample_docs"
CASES_PATH = Path(__file__).with_name("golden_cases.json")

AURORA_USER = 1
DEFAULT_LLM_ANSWER = "Ответ по найденным фрагментам."


def load_cases() -> list[dict[str, Any]]:
    return json.loads(CASES_PATH.read_text(encoding="utf-8"))


def _fold(text: str) -> str:
    return " ".join(text.lower().replace("ё", "е").split())


class ScriptedLlm:
    """Подмена LLM: без сети, с записью промптов. Ответ задаёт сценарий."""

    def __init__(self) -> None:
        self.calls: list[list[dict[str, str]]] = []
        self.next_answer: str | None = None

    async def __call__(self, messages: list[dict[str, str]]) -> str:
        self.calls.append(messages)
        answer, self.next_answer = self.next_answer, None
        return answer if answer is not None else DEFAULT_LLM_ANSWER


@dataclass
class Trace:
    """Что произошло на одном ходу."""

    question: str
    reply: Reply
    prompts: list[list[dict[str, str]]]
    embedding_calls: int
    # Все фрагменты пользователя по расстоянию до запроса, без порога (для калибровки).
    ranked: list[dict[str, Any]] = field(default_factory=list)


class Harness:
    """Конвейер на корпусе «Аврора»; по умолчанию — офлайн-заглушка embeddings и её порог.

    embedding и max_distance подменяет только ручной замер evals/calibrate_live.py;
    CI и golden-набор всегда работают на заглушке.
    """

    def __init__(
        self,
        workdir: Path,
        *,
        embedding: Any | None = None,
        embed_model: str = "lexical-stub",
        max_distance: float | None = None,
    ) -> None:
        self.documents = {
            path.name: chunk_document(path, path.name) for path in sorted(SAMPLE_DIR.iterdir())
        }
        corpus = [c["text"] for chunks in self.documents.values() for c in chunks]
        self.embedding = embedding or LexicalEmbedding(corpus=corpus)
        self.store = VectorStore(
            persist_directory=workdir / "chroma",
            embedding_function=self.embedding,
            embed_model=embed_model,
            max_distance=STUB_MAX_DISTANCE if max_distance is None else max_distance,
        )
        self.llm = ScriptedLlm()
        self.chunk_counts = {AURORA_USER: 0}
        for name, chunks in self.documents.items():
            self.store.replace_document(AURORA_USER, name, chunks)
            self.chunk_counts[AURORA_USER] += len(chunks)

    def _index_inline(self, user_id: int, name: str, text: str, workdir: Path) -> None:
        path = workdir / name
        path.write_text(text, encoding="utf-8")
        chunks = chunk_document(path, name)
        self.store.replace_document(user_id, name, chunks)
        self.chunk_counts[user_id] = self.chunk_counts.get(user_id, 0) + len(chunks)

    async def ask(self, user_id: int, question: str, llm_answer: str | None = None) -> Trace:
        embedding_before = self.embedding.calls
        calls_before = len(self.llm.calls)
        self.llm.next_answer = llm_answer
        reply = await answer_question(
            question, user_id=user_id, history=get_history(user_id), store=self.store, llm=self.llm
        )
        remember(user_id, question, reply)
        trace = Trace(question, reply, self.llm.calls[calls_before:], self.embedding.calls - embedding_before)
        count = self.chunk_counts.get(user_id, 0)
        if reply.outcome is not Outcome.MEMORY and reply.decision.retrieval_query and count:
            trace.ranked = self.store.retrieve_context(
                user_id, reply.decision.retrieval_query, top_k=count
            )
        return trace

    async def run_case(self, case: dict[str, Any], workdir: Path) -> tuple[Trace, list[str]]:
        """Выполнить сценарий; вернуть трассу последнего хода и список нарушений."""
        user_id = int(case.get("user", AURORA_USER))
        reset_store()
        extra_files = []
        for owner, files in case.get("documents", {}).items():
            for name, text in files.items():
                self._index_inline(int(owner), name, text, workdir)
                extra_files.append((int(owner), name))
        try:
            *earlier, last = case["turns"]
            for question in earlier:
                await self.ask(user_id, question)
            trace = await self.ask(user_id, last, case.get("llm_answer"))
            failures = check_trace(case, trace, self._own_filenames(user_id), self.store)
        finally:
            for owner, name in extra_files:
                self.store.delete_document(owner, name)
            self.chunk_counts = {AURORA_USER: self.chunk_counts[AURORA_USER]}
            reset_store()
        return trace, failures

    def _own_filenames(self, user_id: int) -> set[str]:
        count = self.chunk_counts.get(user_id, 0)
        if not count:
            return set()
        return {c["filename"] for c in self.store.retrieve_context(user_id, "x", top_k=count)}


def check_trace(
    case: dict[str, Any], trace: Trace, own_filenames: set[str], store: VectorStore
) -> list[str]:
    """Общие инварианты конвейера плюс ожидания сценария."""
    failures: list[str] = []
    expect = case["expect"]
    reply, decision = trace.reply, trace.reply.decision
    question = trace.question.strip()
    chunks = list(reply.chunks)
    prompt_text = "\n".join(m["content"] for prompt in trace.prompts for m in prompt)

    def need(condition: bool, message: str) -> None:
        if not condition:
            failures.append(message)

    # --- инварианты: выполняются для любого сценария --------------------------------------
    need(all(c["filename"] in own_filenames for c in chunks), "фрагмент чужого пользователя")
    if reply.outcome is Outcome.MEMORY:
        need(not trace.prompts and trace.embedding_calls == 0, "memory-вопрос дошёл до поиска или LLM")
        need(decision.route is Route.MEMORY, "memory-ответ при маршруте не memory")
    if reply.outcome in (Outcome.NO_DOCUMENTS, Outcome.NO_EVIDENCE) and not chunks:
        need(not trace.prompts, "LLM вызван без найденных фрагментов")
    if decision.route is Route.STANDALONE:
        need(decision.retrieval_query == question, "запрос самостоятельного вопроса не равен вопросу")
        need("Conversation history:" not in prompt_text, "история в промпте самостоятельного вопроса")
    if decision.route is Route.FOLLOW_UP:
        lines = decision.retrieval_query.split("\n")
        need(lines[-1] == question and len(lines) <= 3, "запрос уточнения: не более 3 строк, вопрос последним")
    if reply.outcome is Outcome.ANSWERED:
        footer = format_sources_footer(sources_from_chunks(chunks))
        need(reply.text.endswith(footer) and footer.startswith("Источники:"), "подпись источников не из поиска")
        need(len(set(reply.sources)) == len(reply.sources), "повторы в источниках")
        need(NO_ANSWER_MARKER not in reply.text, "маркер NO_ANSWER попал к пользователю")
    if reply.outcome is Outcome.NO_EVIDENCE:
        need(reply.text == NO_EVIDENCE_TEXT, "ответ «нет данных» с лишним текстом или источниками")
    if reply.outcome is Outcome.NO_DOCUMENTS:
        need(reply.text == NO_DOCUMENTS_TEXT, "неверный текст «документов нет»")

    # --- ожидания сценария ---------------------------------------------------------------
    if "route" in expect:
        need(decision.route.value == expect["route"], f"маршрут {decision.route.value}, ожидался {expect['route']}")
    if "reason_prefix" in expect:
        need(decision.reason.startswith(expect["reason_prefix"]), f"правило {decision.reason!r}")
    if "outcome" in expect:
        need(reply.outcome.value == expect["outcome"], f"исход {reply.outcome.value}, ожидался {expect['outcome']}")
    if "retrieved" in expect:
        need(bool(chunks) == expect["retrieved"], f"найдено фрагментов: {len(chunks)}")
    for phrase in expect.get("query_contains", []):
        need(_fold(phrase) in _fold(decision.retrieval_query), f"в запросе нет {phrase!r}")
    for phrase in expect.get("query_excludes", []):
        need(_fold(phrase) not in _fold(decision.retrieval_query), f"в запросе лишнее {phrase!r}")
    if "top_source" in expect:
        need(bool(chunks) and chunks[0]["filename"] == expect["top_source"], "лучший источник не тот")
    found = {c["filename"] for c in chunks}
    for name in expect.get("sources_include", []):
        need(name in found, f"нет источника {name}")
    for name in expect.get("sources_exclude", []):
        need(name not in found, f"лишний источник {name}")
    if "sources_exactly" in expect:
        need(found == set(expect["sources_exactly"]), f"источники {sorted(found)}")
    retrieved_text = _fold("\n".join(c["text"] for c in chunks))
    for phrase in expect.get("evidence", []):
        need(_fold(phrase) in retrieved_text, f"в найденном нет доказательства {phrase!r}")
    if "llm_called" in expect:
        need(bool(trace.prompts) == expect["llm_called"], f"вызовов LLM: {len(trace.prompts)}")
    if "embedding_called" in expect:
        need((trace.embedding_calls > 0) == expect["embedding_called"], "обращение к embeddings")
    if "history_in_prompt" in expect:
        need(("Conversation history:" in prompt_text) == expect["history_in_prompt"], "история в промпте")
    for phrase in expect.get("prompt_excludes", []):
        need(_fold(phrase) not in _fold(prompt_text), f"в промпте лишнее {phrase!r}")
    for phrase in expect.get("reply_contains", []):
        need(phrase in reply.text, f"в ответе нет {phrase!r}")
    for phrase in expect.get("reply_excludes", []):
        need(phrase not in reply.text, f"в ответе лишнее {phrase!r}")
    top_text = _fold(chunks[0]["text"]) if chunks else ""
    for phrase in expect.get("top_chunk_evidence", []):
        need(_fold(phrase) in top_text, f"в лучшем фрагменте нет {phrase!r}")
    if expect.get("context_needed"):
        # Без контекста самый близкий фрагмент не содержит нужного доказательства:
        # иначе история в этом сценарии была бы лишней.
        bare = store.retrieve_context(
            int(case.get("user", AURORA_USER)), question, top_k=1, max_distance=store.max_distance
        )
        bare_top = _fold(bare[0]["text"]) if bare else ""
        need(
            not all(_fold(p) in bare_top for p in expect["evidence"]),
            "первый фрагмент содержит доказательство и без контекста",
        )
    return failures


def nearest_distance(trace: Trace, phrase: str) -> float | None:
    """Расстояние до ближайшего фрагмента, содержащего фразу (без порога)."""
    candidates = [c["distance"] for c in trace.ranked if _fold(phrase) in _fold(c["text"])]
    return min(candidates) if candidates else None


def calibration_margins(results: list[tuple[dict[str, Any], Trace]]) -> tuple[float, float]:
    """(самое далёкое нужное доказательство, самый близкий лишний фрагмент) по сценариям.

    Порог релевантности обязан лежать строго между этими двумя числами.
    """
    needed: list[float] = []
    unwanted: list[float] = []
    for case, trace in results:
        expect = case["expect"]
        if expect.get("outcome") == "answered":
            for phrase in expect.get("evidence", []):
                distance = nearest_distance(trace, phrase)
                if distance is not None:
                    needed.append(distance)
        elif expect.get("retrieved") is False and expect.get("outcome") == "no_evidence" and trace.ranked:
            unwanted.append(min(c["distance"] for c in trace.ranked))
    return max(needed), min(unwanted)


async def run_all(workdir: Path | None = None) -> list[tuple[dict[str, Any], Trace, list[str]]]:
    outcomes = []
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        base = workdir or Path(tmp)
        harness = Harness(base)
        for case in load_cases():
            trace, failures = await harness.run_case(case, base)
            outcomes.append((case, trace, failures))
    return outcomes
