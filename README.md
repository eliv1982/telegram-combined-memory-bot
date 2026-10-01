# Kitchen Helper Memory Bot

**Kitchen Helper** — рабочий Telegram cooking assistant с **комбинированной памятью** для домашней кухни: рецепты, замены ингредиентов, FAQ и кухонные правила из ваших файлов.

Репозиторий: `telegram-combined-memory-bot`.

## Возможности

| Компонент | Описание |
|-----------|----------|
| **Short memory** | Последние 10 сообщений диалога (user/assistant) — уточнения, связность, вопросы о прошлом сообщении |
| **Long memory** | Загруженные **TXT / DOCX / PDF** → извлечение текста → смысловые фрагменты → **ChromaDB** + **OpenAI embeddings** → ответы по документам |

Ответы по документам **source-aware**: в промпте каждый фрагмент помечен файлом и номером фрагмента (для PDF — страница); в конце ответа бот указывает источник, например:

`Источник: kitchen_helper_faq_ru.docx, фрагмент 2`

## Short memory

- Хранение в процессе: `dict[user_id → deque]`, до **10** сообщений.
- `/start` и `/help` в историю **не** пишутся.
- `/clear` — очистка диалога; индекс документов в ChromaDB сохраняется.
- Вопросы вроде **«Какой был мой предыдущий вопрос?»** обрабатываются **до RAG** — только из short memory, без «в документах не найдено».

## Long memory

1. Пользователь отправляет TXT, DOCX или PDF в личном чате с ботом.
2. Файл скачивается во временную папку, разбирается и сразу удаляется: исходники не хранятся. Лимиты (размер, страницы, объём текста, число фрагментов) заданы в `config.py`.
3. Текст извлекается и режется на **смысловые фрагменты** (`app/document_loader.py`):
   - **TXT** — заголовки и абзацы;
   - **DOCX** — параграфы и таблицы по порядку; FAQ — блок «вопрос + ответ»;
   - **PDF** — по страницам и секциям.
4. Embeddings (OpenAI) → persistent **ChromaDB** (`data/chroma/`), metadata: `user_id`, `filename`, `chunk_index`, `page_number`, `section_title`, `source_type`.
5. На вопрос — `retrieve_context()` (top_k релевантных фрагментов).

Количество фрагментов зависит от объёма и структуры файла, а не фиксировано.

Повторная загрузка файла с тем же именем целиком заменяет прежнюю версию этого пользователя; документы других пользователей не затрагиваются.

## Логика ответа

| Тип вопроса | Поведение |
|-------------|-----------|
| По документам | RAG + источник в ответе |
| Уточнение («А если без духовки?») | Short memory + контекстный retrieval |
| Новый самостоятельный вопрос | Приоритет **текущего** вопроса, без подмены прошлой темы |
| О диалоге («Какой был мой предыдущий вопрос?») | Только short memory |

## Sample documents

| Файл | Назначение |
|------|------------|
| `sample_docs/kitchen_helper_knowledge_base_ru.txt` | База знаний, рецепты, замены |
| `sample_docs/kitchen_helper_faq_ru.docx` | FAQ, ограничения, правило одной посуды |
| `sample_docs/kitchen_helper_recipe_rules_ru.pdf` | Правила рецептов |

```bash
pip install -r requirements-dev.txt
python scripts/generate_sample_docs.py
```

## Screenshots

| # | Файл | Что показано |
|---|------|----------------|
| 1 | [screenshots/01_upload_all_documents.png](screenshots/01_upload_all_documents.png) | Загрузка TXT, DOCX, PDF |
| 2 | [screenshots/02_limitations_answer_with_source.png](screenshots/02_limitations_answer_with_source.png) | Ответ про ограничения Kitchen Helper с источником |
| 3 | [screenshots/03_one_pot_rule_with_source.png](screenshots/03_one_pot_rule_with_source.png) | Правило одной посуды с источником |
| 4 | [screenshots/04_recipe_question.png](screenshots/04_recipe_question.png) | Вопрос по рецепту из продуктов |
| 5 | [screenshots/05_follow_up_with_oven.png](screenshots/05_follow_up_with_oven.png) | Уточнение про духовку в контексте диалога |
| 6 | [screenshots/06_previous_question_memory.png](screenshots/06_previous_question_memory.png) | Short memory: «Какой был мой предыдущий вопрос?» |

## Test scenario

Проверка в Telegram (файлы из `sample_docs/`):

1. **Загрузка документов** — отправить `kitchen_helper_knowledge_base_ru.txt`, `kitchen_helper_faq_ru.docx`, `kitchen_helper_recipe_rules_ru.pdf`. Убедиться, что бот подтверждает индексацию (несколько фрагментов на FAQ).
2. **Ограничения** — «Какие ограничения есть у Kitchen Helper?» Ответ по FAQ/базе; в конце — источник (файл + фрагмент).
3. **Правило одной посуды** — «Что означает правило одной посуды?» Ответ с источником из DOCX.
4. **Рецепт** — «Что приготовить из курицы, риса, моркови и лука?» Ответ по базе знаний с источником.
5. **Follow-up** — «А есть вариант с запеканием в духовке?» Учитывается предыдущий рецепт из short memory.
6. **Short memory** — «Какой был мой предыдущий вопрос?» Ответ с формулировкой предыдущего user-вопроса; **без** RAG и без «в загруженных документах не найдено».

### Optional: technical smoke test

При необходимости можно проверить retrieval по коду версии в `kitchen_helper_knowledge_base_ru.txt` (`KH-RU-1.0`). Это не основной пользовательский сценарий.

## Setup

Требуется **Python 3.11+** (CI запускается на 3.11).

```bash
cp .env.example .env
# BOT_TOKEN, OPENAI_API_KEY

python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux / macOS

pip install -r requirements.txt
python bot.py
```

| Переменная | По умолчанию |
|------------|----------------|
| `CHAT_MODEL` | `gpt-4o-mini` |
| `EMBED_MODEL` | `text-embedding-3-small` |
| `ALLOWED_USER_IDS` | пусто — бот открыт всем; иначе Telegram user id через запятую (`123456789,987654321`), остальным бот отказывает |

Индекс запоминает модель embeddings. Смена `EMBED_MODEL` при существующем индексе останавливает запуск: векторы разных моделей несовместимы, миграции нет — удалите `data/chroma` и загрузите документы заново. (Индекс, созданный до этой проверки, модель не помнит: для него будет только предупреждение в логе.)

Порог релевантности поиска зависит от модели embeddings и измерен для `text-embedding-3-small` (`RETRIEVAL_DISTANCE_BY_EMBED_MODEL` в `config.py`). Для другой модели порога нет, и бот не запустится, пока его не измерят: `python -m evals.calibrate_live` (только embeddings, нужен ключ владельца; в CI и тестах не запускается) и внести результат в `config.py`.

## Tests

```bash
pip install -r requirements-dev.txt
pytest -v
```

Ключи OpenAI и Telegram для тестов не нужны. `requirements.txt` — зависимости бота, `requirements-dev.txt` — тесты и `scripts/generate_sample_docs.py`.

## Project structure

```
telegram-combined-memory-bot/
├── bot.py
├── config.py
├── app/
│   ├── short_memory.py
│   ├── document_loader.py
│   ├── vector_store.py
│   ├── llm_client.py
│   └── question_utils.py
├── sample_docs/
├── screenshots/
├── scripts/generate_sample_docs.py
└── tests/
```

`data/uploads/`, `data/chroma/`, `.env`, `.venv` — в `.gitignore`.
