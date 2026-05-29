"""Эвристики для текущего, уточняющего и memory-вопроса."""

from __future__ import annotations

FOLLOW_UP_PREFIXES: tuple[str, ...] = (
    "а если",
    "а можно",
    "а как",
    "а что если",
    "тогда",
    "теперь",
    "еще",
    "ещё",
    "продолжи",
    "подробнее",
    "сделай",
    "переформулируй",
    "а без",
    "а с",
)

STANDALONE_KEYWORDS: tuple[str, ...] = (
    "kitchen helper",
    "правило",
    "ограничения",
    "форматы",
    "документы",
    "замена",
    "ингредиенты",
    "безопасность",
    "остатки",
    "одной посуды",
    "рецепт",
    "база знаний",
)

PRONOMINAL_MARKERS: tuple[str, ...] = (
    "это",
    "так",
    "такой вариант",
    "из этого",
    "для этого",
)

MEMORY_QUESTION_PHRASES: tuple[str, ...] = (
    "какой был мой предыдущий вопрос",
    "какой был предыдущий вопрос",
    "что я спрашивал до этого",
    "что я спрашивала до этого",
    "что я спрашивала раньше",
    "что я спрашивал раньше",
    "перечисли мои вопросы",
    "какие вопросы я задавала",
    "какие вопросы я задавал",
    "о чем мы говорили",
    "о чём мы говорили",
    "что было в прошлом сообщении",
)

LIST_USER_QUESTIONS_PHRASES: tuple[str, ...] = (
    "перечисли мои вопросы",
    "какие вопросы я задавала",
    "какие вопросы я задавал",
)

PREVIOUS_USER_QUESTION_PHRASES: tuple[str, ...] = (
    "какой был мой предыдущий вопрос",
    "какой был предыдущий вопрос",
    "что я спрашивал до этого",
    "что я спрашивала до этого",
    "что я спрашивала раньше",
    "что я спрашивал раньше",
)


def _normalize_question(question: str) -> str:
    """Нормализовать вопрос: регистр, пробелы, завершающая пунктуация."""
    cleaned = " ".join(question.strip().lower().split())
    return cleaned.rstrip("?.!")


def is_memory_question(question: str) -> bool:
    """Вопрос о короткой памяти диалога, а не о загруженных документах."""
    q = _normalize_question(question)
    if not q:
        return False
    return any(phrase in q for phrase in MEMORY_QUESTION_PHRASES)


def _user_messages_from_history(history: list[dict[str, str]]) -> list[str]:
    return [
        str(message.get("content", "")).strip()
        for message in history
        if message.get("role") == "user" and str(message.get("content", "")).strip()
    ]


def answer_memory_question(question: str, history: list[dict[str, str]]) -> str:
    """
    Ответить на вопрос о истории диалога без RAG и OpenAI.

    history — состояние до текущего вопроса (current_question ещё не добавлен).
    """
    q = _normalize_question(question)
    user_messages = _user_messages_from_history(history)

    if any(phrase in q for phrase in LIST_USER_QUESTIONS_PHRASES):
        if not user_messages:
            return "Пока не вижу предыдущих вопросов в текущем диалоге."
        lines = "\n".join(f"{index}. «{text}»" for index, text in enumerate(user_messages, start=1))
        return f"Ваши вопросы в этом диалоге:\n{lines}"

    if "что было в прошлом сообщении" in q:
        if not history:
            return "Пока не вижу предыдущих сообщений в текущем диалоге."
        last = history[-1]
        role_label = "Пользователь" if last.get("role") == "user" else "Ассистент"
        content = str(last.get("content", "")).strip()
        return f"Предыдущее сообщение ({role_label}): «{content}»"

    if "о чем мы говорили" in q or "о чём мы говорили" in q:
        if not history:
            return "Пока не вижу предыдущих сообщений в текущем диалоге."
        parts: list[str] = []
        for message in history[-6:]:
            role_label = "Вы" if message.get("role") == "user" else "Kitchen Helper"
            content = str(message.get("content", "")).strip()
            if content:
                short = content if len(content) <= 120 else content[:117] + "..."
                parts.append(f"• {role_label}: «{short}»")
        return "Кратко по последним сообщениям:\n" + "\n".join(parts)

    if any(phrase in q for phrase in PREVIOUS_USER_QUESTION_PHRASES):
        if not user_messages:
            return "Пока не вижу предыдущих вопросов в текущем диалоге."
        return f"Предыдущий вопрос был: «{user_messages[-1]}»."

    if not user_messages:
        return "Пока не вижу предыдущих вопросов в текущем диалоге."
    return f"Предыдущий вопрос был: «{user_messages[-1]}»."


def is_follow_up_question(question: str) -> bool:
    """
    True — уточняющий вопрос (нужна история и контекстный retrieval).
    False — самодостаточный вопрос (приоритет только у current_question).
    """
    if is_memory_question(question):
        return False

    q = question.strip().lower()
    if not q:
        return False

    for keyword in STANDALONE_KEYWORDS:
        if keyword in q:
            return False

    for prefix in FOLLOW_UP_PREFIXES:
        if q.startswith(prefix):
            return True

    for marker in PRONOMINAL_MARKERS:
        if marker in q:
            return True

    return False


def get_last_user_question(history: list[dict[str, str]]) -> str | None:
    """Последний вопрос пользователя из истории (без текущего)."""
    for message in reversed(history):
        if message.get("role") == "user":
            return message.get("content")
    return None


def build_retrieval_query(
    current_question: str,
    history: list[dict[str, str]],
    *,
    is_follow_up: bool | None = None,
) -> str:
    """
    Запрос для семантического поиска в ChromaDB.

  Всегда строится от current_question; для follow-up добавляется прошлый вопрос.
    """
    if is_follow_up is None:
        is_follow_up = is_follow_up_question(current_question)

    if not is_follow_up:
        return current_question.strip()

    last_user = get_last_user_question(history)
    if last_user:
        return f"{last_user.strip()}\n{current_question.strip()}"
    return current_question.strip()
