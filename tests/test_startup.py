"""Тесты инициализации: импорт без побочных эффектов, старт в main(), телеметрия Chroma."""

import json
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import bot
from app.vector_store import VectorStore

ROOT = Path(__file__).resolve().parents[1]

# Значения, которые лежат в .env тестовой копии проекта. Если импорт прочитает этот файл,
# они появятся в окружении, и проверка ниже упадёт.
DOTENV_VALUES = {
    "BOT_TOKEN": "dotenv-bot-token",
    "OPENAI_API_KEY": "dotenv-openai-key",
    "CHAT_MODEL": "dotenv-chat-model",
    "EMBED_MODEL": "dotenv-embed-model",
}

# Выполняется в чистом интерпретаторе: уже импортированные модули не маскируют
# побочные эффекты. В рабочей папке лежит настоящий .env с известными значениями;
# импорт не должен ни открыть этот файл, ни изменить окружение, ни создать клиент
# Chroma / embedding-функцию, ни подключиться к сети. В конце load_env() должен
# этот .env прочитать — иначе проверки выше были бы пустыми.
_IMPORT_PROBE = textwrap.dedent(
    """
    import json
    import os
    import socket
    import sys
    from pathlib import Path

    import chromadb
    import dotenv
    from chromadb.utils import embedding_functions

    expected = json.loads(sys.argv[1])
    armed = False


    def forbidden(name):
        def _raise(*args, **kwargs):
            raise AssertionError(f"{name} вызван при импорте")

        return _raise


    def audit(event, args):
        if armed and event == "open" and os.path.basename(str(args[0])) == ".env":
            raise AssertionError(f".env прочитан при импорте: {args[0]!r}")


    def snapshot(root):
        if not root.exists():
            return None
        return sorted(
            (str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in root.rglob("*")
        )


    sys.addaudithook(audit)
    chromadb.PersistentClient = forbidden("chromadb.PersistentClient")
    embedding_functions.OpenAIEmbeddingFunction = forbidden("OpenAIEmbeddingFunction")
    socket.socket.connect = forbidden("socket.socket.connect")
    socket.create_connection = forbidden("socket.create_connection")

    assert not set(expected) & set(os.environ), "тест требует окружения без этих переменных"
    assert (Path.cwd() / ".env").is_file(), "в тестовой копии должен лежать .env"

    armed = True
    import config
    import bot
    import app.document_loader
    import app.llm_client
    import app.citations
    import app.rag
    import app.routing
    import app.short_memory
    import app.vector_store
    armed = False

    assert config.BASE_DIR == Path.cwd().resolve(), "импортирована не тестовая копия"
    leaked = sorted(set(expected) & set(os.environ))
    assert not leaked, f"импорт записал в окружение значения из .env: {leaked}"
    assert config.get_bot_token() == "" and config.get_openai_api_key() == ""
    assert bot.vector_store is None, "VectorStore не должен создаваться при импорте"
    assert snapshot(config.DATA_DIR) is None, "импорт создал data/"

    config.load_env()
    assert {key: os.environ.get(key) for key in expected} == expected
    assert config.get_bot_token() == expected["BOT_TOKEN"]
    assert config.get_openai_api_key() == expected["OPENAI_API_KEY"]
    assert config.get_chat_model() == expected["CHAT_MODEL"]
    assert config.get_embed_model() == expected["EMBED_MODEL"]
    print("IMPORT_OK")
    """
)


def _make_project_copy(tmp_path: Path) -> Path:
    project = tmp_path / "project"
    project.mkdir()
    for name in ("bot.py", "config.py"):
        shutil.copy2(ROOT / name, project / name)
    shutil.copytree(ROOT / "app", project / "app", ignore=shutil.ignore_patterns("__pycache__"))
    dotenv_lines = [f"{key}={value}\n" for key, value in DOTENV_VALUES.items()]
    (project / ".env").write_text("".join(dotenv_lines), encoding="utf-8")
    return project


def _run_import_probe(project: Path) -> subprocess.CompletedProcess[str]:
    env = {key: value for key, value in os.environ.items() if key not in DOTENV_VALUES}
    env.update(
        PYTHONPATH=str(project),
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONIOENCODING="utf-8",
    )
    return subprocess.run(
        [sys.executable, "-c", _IMPORT_PROBE, json.dumps(DOTENV_VALUES)],
        cwd=project,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
    )


def test_importing_application_modules_has_no_runtime_side_effects(tmp_path: Path) -> None:
    result = _run_import_probe(_make_project_copy(tmp_path))

    assert result.returncode == 0, result.stderr
    assert "IMPORT_OK" in result.stdout


def test_bot_vector_store_is_not_created_at_import() -> None:
    assert bot.vector_store is None


def _set_secrets(monkeypatch: pytest.MonkeyPatch, token: str, api_key: str) -> None:
    for name, value in (("BOT_TOKEN", token), ("OPENAI_API_KEY", api_key)):
        if value:
            monkeypatch.setenv(name, value)
        else:
            monkeypatch.delenv(name, raising=False)
    # Модель embeddings по умолчанию: main() проверяет, что для неё измерен порог релевантности.
    monkeypatch.delenv("EMBED_MODEL", raising=False)


@pytest.mark.asyncio
async def test_main_creates_vector_store_at_startup(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_secrets(monkeypatch, "123:test-token", "test-key")
    monkeypatch.setattr(bot, "vector_store", None)

    dispatcher = MagicMock()
    dispatcher.start_polling = AsyncMock(return_value=None)

    with (
        patch("bot.load_env"),
        patch("bot.VectorStore") as vector_store_cls,
        patch("bot.Bot"),
        patch("bot.Dispatcher", return_value=dispatcher),
    ):
        await bot.main()

    vector_store_cls.assert_called_once_with()
    assert bot.vector_store is vector_store_cls.return_value
    dispatcher.start_polling.assert_awaited_once()


@pytest.mark.asyncio
async def test_main_loads_dotenv_before_resolving_secrets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_secrets(monkeypatch, "", "")
    monkeypatch.setattr(bot, "vector_store", None)

    def fake_load_env() -> None:
        monkeypatch.setenv("BOT_TOKEN", "123:token-from-dotenv")
        monkeypatch.setenv("OPENAI_API_KEY", "key-from-dotenv")

    dispatcher = MagicMock()
    dispatcher.start_polling = AsyncMock(return_value=None)

    with (
        patch("bot.load_env", side_effect=fake_load_env) as load_env,
        patch("bot.VectorStore"),
        patch("bot.Bot") as bot_cls,
        patch("bot.Dispatcher", return_value=dispatcher),
    ):
        await bot.main()

    load_env.assert_called_once_with()
    assert bot_cls.call_args.kwargs["token"] == "123:token-from-dotenv"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("token", "api_key", "missing"),
    [("", "test-key", "BOT_TOKEN"), ("123:test-token", "", "OPENAI_API_KEY")],
)
async def test_main_fails_before_creating_vector_store_when_secret_missing(
    monkeypatch: pytest.MonkeyPatch, token: str, api_key: str, missing: str
) -> None:
    _set_secrets(monkeypatch, token, api_key)
    monkeypatch.setattr(bot, "vector_store", None)

    with (
        patch("bot.load_env"),
        patch("bot.VectorStore") as vector_store_cls,
        patch("bot.Bot") as bot_cls,
    ):
        with pytest.raises(RuntimeError, match=missing):
            await bot.main()

    vector_store_cls.assert_not_called()
    bot_cls.assert_not_called()
    assert bot.vector_store is None


@pytest.mark.asyncio
async def test_main_fails_before_creating_anything_when_embed_model_has_no_measured_threshold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_secrets(monkeypatch, "123:test-token", "test-key")
    monkeypatch.setenv("EMBED_MODEL", "some-unmeasured-embed-model")
    monkeypatch.setattr(bot, "vector_store", None)

    with (
        patch("bot.load_env"),
        patch("bot.VectorStore") as vector_store_cls,
        patch("bot.Bot") as bot_cls,
    ):
        with pytest.raises(ValueError, match="some-unmeasured-embed-model"):
            await bot.main()

    vector_store_cls.assert_not_called()
    bot_cls.assert_not_called()
    assert bot.vector_store is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("env_value", "expected"), [(None, frozenset()), ("42,7", frozenset({42, 7}))]
)
async def test_main_passes_the_allowlist_to_the_dispatcher(
    monkeypatch: pytest.MonkeyPatch, env_value: str | None, expected: frozenset[int]
) -> None:
    _set_secrets(monkeypatch, "123:test-token", "test-key")
    monkeypatch.setattr(bot, "vector_store", None)
    if env_value is None:
        monkeypatch.delenv("ALLOWED_USER_IDS", raising=False)
    else:
        monkeypatch.setenv("ALLOWED_USER_IDS", env_value)

    dispatcher = MagicMock()
    dispatcher.start_polling = AsyncMock(return_value=None)

    with (
        patch("bot.load_env"),
        patch("bot.VectorStore"),
        patch("bot.Bot"),
        patch("bot.build_dispatcher", return_value=dispatcher) as build_dispatcher,
    ):
        await bot.main()

    build_dispatcher.assert_called_once_with(expected)


@pytest.mark.asyncio
async def test_main_fails_before_creating_anything_when_allowlist_is_malformed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_secrets(monkeypatch, "123:test-token", "test-key")
    monkeypatch.setenv("ALLOWED_USER_IDS", "42,not-a-number")
    monkeypatch.setattr(bot, "vector_store", None)

    with (
        patch("bot.load_env"),
        patch("bot.VectorStore") as vector_store_cls,
        patch("bot.Bot") as bot_cls,
    ):
        with pytest.raises(ValueError, match="ALLOWED_USER_IDS"):
            await bot.main()

    vector_store_cls.assert_not_called()
    bot_cls.assert_not_called()
    assert bot.vector_store is None


@pytest.mark.asyncio
async def test_main_creates_the_bot_without_a_global_parse_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_secrets(monkeypatch, "123:test-token", "test-key")
    monkeypatch.delenv("ALLOWED_USER_IDS", raising=False)
    monkeypatch.setattr(bot, "vector_store", None)

    dispatcher = MagicMock()
    dispatcher.start_polling = AsyncMock(return_value=None)

    with (
        patch("bot.load_env"),
        patch("bot.VectorStore"),
        patch("bot.Bot") as bot_cls,
        patch("bot.Dispatcher", return_value=dispatcher),
    ):
        await bot.main()

    default = bot_cls.call_args.kwargs.get("default")
    assert default is None or default.parse_mode is None


def test_vector_store_disables_chroma_telemetry(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Реальный PersistentClient во временной папке; ключ фиктивный, сеть не используется
    # (embedding-функция создаётся, но не вызывается).
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    store = VectorStore(persist_directory=tmp_path)

    assert store._client.get_settings().anonymized_telemetry is False
    assert (tmp_path / "chroma.sqlite3").exists()
