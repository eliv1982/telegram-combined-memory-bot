"""Маршрутизация вопроса: memory, уточнение или самостоятельный вопрос.

Идея проекта: история диалога влияет на поиск по документам только тогда, когда вопрос сам
по себе непонятен («А запасной?»). Самостоятельный вопрос ищется только по своему тексту, и
тема предыдущего вопроса в него не просачивается.

Роутер детерминированный и ограниченный — три правила, все по целым словам (не по
подстрокам), по умолчанию вопрос самостоятельный: ложное «уточнение» тащит в поиск чужую
тему, а ложный «самостоятельный» стоит лишь повторной формулировки.

Уточнением вопрос считается, только если без прошлого он неполон:

1. анафора — местоимение, указывающее назад: «а если он не отвечает?», «сколько их должно быть?»;
2. эллипсис — «а»/«и» и обрывок, в котором не больше одного значимого слова (предлоги,
   частицы, союзы и вопросительные слова не в счёт): «а запасной?», «а ночью?»,
   «а если без духовки?», «а что насчёт ночи?»;
3. слово продолжения в короткой реплике (до трёх слов): «подробнее», «ещё», «тогда».

Оборот «а если …» сам уточнением не делает. «А если спектрометр не отвечает?» называет свой
предмет и своё сказуемое — это новая тема, и вопрос предыдущей темы в поиск не попадает.
Критерий «два значимых слова» — приближение без словаря и модели; он не привязан к
предметной области.

Известный предел: обрывок с двумя значимыми словами и без местоимения («а если запасной не
отвечает?») читается как самостоятельный вопрос — цена ошибки одна повторная формулировка.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum

HistoryMessage = dict[str, str]

# Местоимения и указательные слова, которые ссылаются на сказанное раньше.
# «такой/такое» сюда не входят: «Что такое калибровка?» — самостоятельный вопрос.
ANAPHORA = frozenset(
    {
        "он", "она", "оно", "они", "его", "ее", "их", "ему", "ей", "им", "ими", "нем", "ней", "них",
        "этот", "эта", "это", "эти", "этого", "этой", "этом", "этих", "этому", "этим", "этими",
    }
)  # fmt: skip

# Служебные слова не называют предмет вопроса: предлоги, частицы, союзы, вопросительные и
# связующие слова («если», «вдруг», «насчёт»). Остальное — значимые слова.
FUNCTION_WORDS = frozenset(
    {
        "в", "во", "на", "с", "со", "к", "ко", "по", "о", "об", "обо", "от", "до", "за", "из", "у",
        "без", "для", "при", "про", "над", "под", "перед", "через", "между", "около", "после",
        "вместо", "кроме", "насчет",
        "не", "ни", "ли", "бы", "же", "то", "уже", "еще", "опять", "снова", "тоже", "также",
        "только", "просто", "вот", "ну",
        "и", "а", "но", "или", "чтобы", "если", "вдруг",
        "что", "как", "где", "куда", "откуда", "когда", "почему", "зачем", "сколько", "кто", "чей",
        "какой", "какая", "какое", "какие", "какого", "каком", "каких", "какую", "каким",
    }
)  # fmt: skip

ELLIPSIS_OPENERS = frozenset({"а", "и"})
ELLIPSIS_MAX_CONTENT_WORDS = 1

CONTINUATION_WORDS = frozenset(
    {"подробнее", "еще", "тогда", "теперь", "проще", "короче", "дальше", "повтори", "продолжи", "поясни"}
)
SHORT_QUESTION_MAX_WORDS = 3

_TOKEN_RE = re.compile(r"[a-zа-я0-9]+(?:-[a-zа-я0-9]+)*")


class Route(str, Enum):
    MEMORY = "memory"
    FOLLOW_UP = "follow_up"
    STANDALONE = "standalone"


@dataclass(frozen=True)
class RoutingDecision:
    route: Route
    reason: str  # короткая метка правила — для логов и проверок
    retrieval_query: str  # что отправляется в поиск; для MEMORY пусто
    context: tuple[HistoryMessage, ...] = ()  # реплики истории, которые можно показать LLM


def _normalize(text: str) -> str:
    return " ".join(text.lower().replace("ё", "е").split())


def _tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(_normalize(text))


# --- memory-вопросы -------------------------------------------------------------------


class MemoryIntent(str, Enum):
    LIST_QUESTIONS = "list_questions"
    LAST_MESSAGE = "last_message"
    RECAP = "recap"
    PREVIOUS_QUESTION = "previous_question"


# Порядок важен: «перечисли мои вопросы» не должно попасть в «предыдущий вопрос».
_MEMORY_PATTERNS: tuple[tuple[MemoryIntent, re.Pattern[str]], ...] = (
    (
        MemoryIntent.LIST_QUESTIONS,
        re.compile(r"перечисли (все )?мои вопросы|какие вопросы я (задавал|спрашивал)[аи]?"),
    ),
    (
        MemoryIntent.LAST_MESSAGE,
        re.compile(r"что было в (прошлом|предыдущем|последнем) сообщении"),
    ),
    (MemoryIntent.RECAP, re.compile(r"о чем мы (говорили|разговаривали)")),
    (
        MemoryIntent.PREVIOUS_QUESTION,
        re.compile(
            r"какой (был )?(мой )?(предыдущий|прошлый|последний) вопрос"
            r"|что я (спрашивал|задавал)[аи]? (до этого|раньше|ранее|перед этим)"
        ),
    ),
)


def classify_memory(question: str) -> MemoryIntent | None:
    """Вопрос о самом диалоге («какой был мой предыдущий вопрос?») — не о документах."""
    normalized = _normalize(question).rstrip("?.! ")
    for intent, pattern in _MEMORY_PATTERNS:
        if pattern.search(normalized):
            return intent
    return None


def is_memory_question(question: str) -> bool:
    return classify_memory(question) is not None


def _user_messages(history: list[HistoryMessage]) -> list[str]:
    return [
        str(m.get("content", "")).strip()
        for m in history
        if m.get("role") == "user" and str(m.get("content", "")).strip()
    ]


def answer_memory_question(question: str, history: list[HistoryMessage]) -> str:
    """Ответить на вопрос об истории диалога без RAG и OpenAI.

    history — состояние до текущего вопроса. Сами memory-вопросы в историю не попадают
    (см. rag.remember), поэтому «предыдущий вопрос» никогда не оказывается самим собой.
    """
    intent = classify_memory(question) or MemoryIntent.PREVIOUS_QUESTION
    user_messages = _user_messages(history)

    if intent is MemoryIntent.LIST_QUESTIONS:
        if not user_messages:
            return "Пока не вижу предыдущих вопросов в текущем диалоге."
        lines = "\n".join(f"{index}. «{text}»" for index, text in enumerate(user_messages, start=1))
        return f"Ваши вопросы в этом диалоге:\n{lines}"

    if intent is MemoryIntent.LAST_MESSAGE:
        if not history:
            return "Пока не вижу предыдущих сообщений в текущем диалоге."
        last = history[-1]
        role_label = "Пользователь" if last.get("role") == "user" else "Ассистент"
        return f"Предыдущее сообщение ({role_label}): «{str(last.get('content', '')).strip()}»"

    if intent is MemoryIntent.RECAP:
        if not history:
            return "Пока не вижу предыдущих сообщений в текущем диалоге."
        parts: list[str] = []
        for message in history[-6:]:
            role_label = "Вы" if message.get("role") == "user" else "Бот"
            content = str(message.get("content", "")).strip()
            if content:
                short = content if len(content) <= 120 else content[:117] + "..."
                parts.append(f"• {role_label}: «{short}»")
        return "Кратко по последним сообщениям:\n" + "\n".join(parts)

    if not user_messages:
        return "Пока не вижу предыдущих вопросов в текущем диалоге."
    return f"Предыдущий вопрос был: «{user_messages[-1]}»."


# --- уточнение или самостоятельный вопрос ----------------------------------------------


def _dependency(question: str) -> str | None:
    """Метка правила, по которому вопрос не понятен без контекста; None — самостоятельный."""
    words = _tokens(question)
    if not words:
        return None

    for word in words:
        if word in ANAPHORA:
            return f"anaphora:{word}"

    # Оборот «а если …» сам по себе ничего не решает: решает, остался ли после него предмет.
    if words[0] in ELLIPSIS_OPENERS:
        content = [word for word in words[1:] if word not in FUNCTION_WORDS]
        if len(content) <= ELLIPSIS_MAX_CONTENT_WORDS:
            return "ellipsis"

    if len(words) <= SHORT_QUESTION_MAX_WORDS:
        for word in words:
            if word in CONTINUATION_WORDS:
                return f"continuation:{word}"
    return None


def _resolve_context(history: list[HistoryMessage]) -> tuple[list[str], tuple[HistoryMessage, ...]]:
    """Минимум прошлого, нужный для уточнения: опорный вопрос темы и последний вопрос.

    Опорный — ближайший самостоятельный вопрос назад по цепочке уточнений
    («канал связи?» → «а запасной?» → «а ночью?»). Для LLM к ним добавляется ответ на
    последний вопрос. Ответы на более ранние вопросы и остальная история не берутся.
    """
    user_indexes = [
        i for i, m in enumerate(history) if m.get("role") == "user" and str(m.get("content", "")).strip()
    ]
    last = len(user_indexes) - 1
    anchor = last
    while anchor > 0 and _dependency(str(history[user_indexes[anchor]]["content"])) is not None:
        anchor -= 1

    last_exchange = history[user_indexes[last] : user_indexes[last] + 2]
    if anchor == last:
        return [str(history[user_indexes[last]]["content"]).strip()], tuple(last_exchange)

    questions = [str(history[user_indexes[i]]["content"]).strip() for i in (anchor, last)]
    return questions, (history[user_indexes[anchor]], *last_exchange)


def route_question(question: str, history: list[HistoryMessage]) -> RoutingDecision:
    """Решить, как обрабатывать вопрос, и построить запрос для поиска.

    history — состояние до текущего вопроса. Для самостоятельного вопроса запрос равен
    самому вопросу и контекста нет. Для уточнения запрос — опорный вопрос, последний
    вопрос и текущий вопрос последней строкой; ответов ассистента в нём нет, чтобы длинный
    прошлый ответ не заглушил короткое «а запасной?».
    """
    current = question.strip()
    if is_memory_question(current):
        return RoutingDecision(Route.MEMORY, "memory", "")

    reason = _dependency(current)
    if reason is None:
        return RoutingDecision(Route.STANDALONE, "standalone", current)
    if not _user_messages(history):
        return RoutingDecision(Route.STANDALONE, "no-history", current)

    questions, context = _resolve_context(history)
    return RoutingDecision(
        Route.FOLLOW_UP,
        reason,
        "\n".join([*questions, current]),
        context,
    )
