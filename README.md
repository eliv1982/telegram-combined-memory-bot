# Telegram Conversation-Aware RAG Bot

A Telegram bot that answers questions about the documents a user uploads (TXT, PDF, DOCX) and decides, deterministically, **when the previous turn may influence retrieval**.

It is a small portfolio case study of one specific failure of chat-over-documents: a follow-up such as *"And the backup one?"* needs the previous question to be searchable, but the same history, applied blindly, drags an old topic into an unrelated new question and poisons retrieval. The repository is not a production service and is not presented as one. The bot's messages and the router are in Russian; the demo corpus is Russian too.

The repository keeps its original name, `telegram-combined-memory-bot`.

## What it demonstrates

- **Telegram document Q&A**: upload a file, ask questions, get an answer grounded in that file.
- **Per-user document isolation**: every retrieval query is filtered by `user_id`; one user's documents are never searched for another.
- **Short conversational memory**: the last 10 messages per user, used only where it helps.
- **Deterministic routing**: a rule-based router classifies each message as a *standalone* question, a *follow-up*, or a question *about the dialogue*. No model call is involved in routing.
- **Stale-context prevention**: a standalone question is searched by its own text only; the previous topic cannot leak into it.
- **Relevance / no-evidence handling**: fragments beyond a calibrated distance are dropped, and if nothing remains the LLM is not called at all. A `NO_ANSWER` contract is the second boundary.
- **Programmatic citations**: the source footer is built by the application from retrieval metadata, never by the model.
- **Safe document ingestion**: temporary files, size and page limits, strict decoding, sanitized file names, replace-on-reupload.
- **Offline deterministic evaluation**: 33 scenarios run through the same pipeline code as the bot, with no network and no API keys.

## What "combined memory" means

Two different things are combined, and only one of them is memory in the everyday sense:

| | What it is | Lifetime |
|---|---|---|
| **Short memory** | The last 10 messages (user and assistant) of the current conversation, kept in a process-local dict per user. | **Volatile.** Lost on restart, cleared by `/clear`. Never written to disk. |
| **Document index** | Extracted text chunks and their embeddings from the user's uploads, stored in a local ChromaDB. | **Durable** until the index directory is deleted. It is a retrieval index over user-provided files, not something learned from conversation. |

Conversation history is **not** persisted. The bot's own messages say "long-term memory" for the document index; this README says "document index" to avoid suggesting that conversations are remembered across restarts.

"Combined" refers to the routing decision: the system decides, per message, whether conversation context should modify retrieval over the document index.

## How a question is answered

```mermaid
flowchart TD
    A[Telegram update] --> B[Access and private-chat checks]
    B --> C{Router}
    C -- about the dialogue --> M[Answer from short memory<br/>no retrieval, no LLM]
    C -- standalone --> Q1[Query = the question]
    C -- follow-up --> Q2[Query = anchor question<br/>+ last question + current]
    Q1 --> R[Chroma retrieval<br/>top 4, this user only]
    Q2 --> R
    R --> F{Relevance filter<br/>distance threshold}
    F -- nothing left --> N[No-evidence reply<br/>LLM not called]
    F -- fragments --> P[Grounded prompt]
    P --> L[LLM]
    L -- NO_ANSWER --> N
    L -- answer --> S[Answer + citation footer<br/>built from retrieval metadata]
    S --> U[Short-memory update]
    N --> U
```

1. **Access.** An optional allowlist (`ALLOWED_USER_IDS`) rejects other users. Anything that reads or changes a user's state (documents, questions, `/clear`) works only in a private chat, because state is keyed by user, not by chat.
2. **Routing** ([app/routing.py](app/routing.py)). Whole-token rules, standalone by default: a false "follow-up" pulls a foreign topic into the search, while a false "standalone" costs the user one rephrase. A message is a follow-up only if it is incomplete without the past: an anaphoric pronoun (*"а если он не отвечает?"*), an ellipsis (*"а запасной?"*, *"а ночью?"*), or a continuation word in a reply of up to three words (*"подробнее"*). "А если спектрометр не отвечает?" names its own subject, so it is standalone.
3. **Query construction.** Standalone: the question itself. Follow-up: the anchor question of the topic, the last question and the current one, at most three lines and no assistant text, so a long previous answer cannot drown out a short follow-up.
4. **Retrieval and relevance gate** ([app/vector_store.py](app/vector_store.py), [app/rag.py](app/rag.py)). Top 4 chunks for this user, then chunks farther than the model-specific threshold are dropped. No documents: the bot asks for an upload. No relevant chunks: a fixed "no answer in your documents" reply, without calling the LLM.
5. **Grounded prompt** ([app/llm_client.py](app/llm_client.py)). The model is told to answer only from the fragments, to reply exactly `NO_ANSWER` if they do not contain the answer, and not to name sources. A follow-up gets the minimum history needed to resolve it; a standalone question gets none.
6. **Citations** ([app/citations.py](app/citations.py)). Any "Sources:" lines the model writes are stripped, and the footer is generated from the metadata of the retrieved chunks (file, PDF page, fragment number).
7. **Memory update.** The turn is recorded in short memory, except questions about the dialogue itself, so *"what was my previous question?"* can never answer itself.

## Example: routing on the demo corpus

Real output of the router (`route_question`) for one conversation. It does not depend on embeddings or on the LLM.

| # | Message | Route | What is searched |
|---|---------|-------|------------------|
| 1 | Какой канал связи используется на станции? | standalone | the question itself |
| 2 | А запасной? | follow-up (ellipsis) | `Какой канал связи используется на станции?` ⏎ `А запасной?` |
| 3 | Как перезапустить спектрометр? | standalone | the question itself; nothing from the comms topic |
| 4 | А если спектрометр не отвечает? | standalone | the question itself |
| 5 | Какой был мой предыдущий вопрос? | memory | nothing: no retrieval, no LLM |

Footer format of an answered question (illustrative):

```
Источники:
• station_handbook.pdf — стр. 1, фрагмент 2
• equipment_guide.txt — фрагмент 1
```

The footer lists every retrieved fragment that was passed to the model, not only the ones the answer used (see [Limitations](#limitations)).

## Aurora Research Station: the demo corpus

[sample_docs/](sample_docs/) contains a **fictional, synthetic** corpus about an invented polar station, "Aurora". It exists so that evaluation is deterministic and inspectable (16 chunks in total, small enough to check by eye). It is not a real station knowledge base, and every file says so inside the text.

| File | Content |
|------|---------|
| `station_handbook.pdf` | 2 pages: station zones, communication channels (main and backup), visitors, quiet hours, assembly point |
| `field_operations.docx` | Field-group regulation: group size, check-out and return, night trips, an equipment table, when to abort, loss of radio contact |
| `equipment_guide.txt` | A spectrometer and a radio: restart, operating limits, calibration, batteries |

The documents overlap on purpose: "backup" means a channel in one file, a battery in another and a rechargeable cell in the third, which makes follow-ups and topic switches non-trivial. The files are produced by [scripts/generate_sample_docs.py](scripts/generate_sample_docs.py); a test checks that the committed files match the generator output.

## Evaluation

```bash
python -m evals.run_golden        # add -v for per-case query and nearest chunks
```

The golden eval runs 33 scenarios in 8 categories (direct, multi-chunk, follow-up, topic switch, memory, unanswerable, adversarial, isolation) through the **real** `app.rag.answer_question` and a real ChromaDB in a temporary directory. Only two things are substituted: embeddings (a deterministic lexical TF-IDF stub, no network) and the LLM (a scripted stub that records prompts). The same scenarios also run under pytest, together with tests that deliberately break the router, drop the relevance threshold, let memory answer itself, or fake the footer, and require the eval to fail.

**What it proves**

- routing behavior: which route and which rule fired;
- retrieval-query construction, including that a standalone question carries no trace of the previous topic;
- retrieval and source mechanics: the expected evidence chunk is retrieved, from the expected file;
- no-evidence plumbing: the LLM is not called without relevant fragments, and `NO_ANSWER` never reaches the user;
- citation invariants: the footer comes from retrieval, with no duplicates and no invented files;
- user isolation: another user's chunks are never returned;
- memory bypass: dialogue questions trigger no embedding or LLM call and are not recorded as history.

**What it does not prove**

- the semantic quality of a live LLM's answers (the LLM is scripted);
- perfect retrieval recall: the stub is lexical and, in the live calibration run, at least one golden scenario's evidence chunk ranked outside the top 4 with the real embedding model, so it passes offline only because the stub finds it;
- the quality of OpenAI embeddings in general;
- generalization beyond a 16-chunk synthetic corpus.

In short, the eval checks the pipeline's mechanics and guarantees, not retrieval quality and not answer quality.

## Live threshold calibration

The relevance threshold depends on the embedding model, so it is measured, not guessed.

- Default embedding model: `text-embedding-3-small`. Calibrated threshold: **1.40** (Chroma distance, the squared L2 between unit vectors: 0 identical, 2 orthogonal). It lives in `RETRIEVAL_DISTANCE_BY_EMBED_MODEL` in [config.py](config.py).
- Measured on the Aurora corpus on 2026-10-01 with 45 questions that have an answer, 14 unrelated questions and 13 same-domain questions with no answer in the corpus. The evidence chunk of an answerable question was within the top 4 at a distance of up to 1.30; the nearest unrelated question was at 1.42; same-domain unsupported questions spread from 0.74 to 1.49, i.e. **inside** the range of relevant ones.
- Consequences: distance alone cannot separate "same topic, no answer" from "answerable", so the threshold is a **coarse filter for plainly unrelated queries, not a factuality guarantee**, and the margin to the unrelated questions is thin. `NO_ANSWER` remains the second evidence boundary, and it is a prompt-level contract that a model can still get wrong.
- The calibration is specific to this model and this corpus. A model without a measured threshold makes `bot.py` refuse to start rather than run with a number from a different vector space.
- [evals/calibrate_live.py](evals/calibrate_live.py) is **manual**. It needs `OPENAI_API_KEY`, makes embedding calls only (no chat calls), prints the distance distributions and picks nothing for you. It is not run in CI or by pytest.

```bash
python -m evals.calibrate_live
```

## Setup

Python 3.11+ is required (CI runs 3.11).

```bash
git clone https://github.com/eliv1982/telegram-combined-memory-bot.git
cd telegram-combined-memory-bot

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt  # runtime only

cp .env.example .env             # Windows: copy .env.example .env
# edit .env: set BOT_TOKEN and OPENAI_API_KEY

python bot.py
```

| Variable | Required | Default / meaning |
|----------|----------|-------------------|
| `BOT_TOKEN` | yes | Telegram bot token from @BotFather |
| `OPENAI_API_KEY` | yes | Used for embeddings and chat |
| `CHAT_MODEL` | no | `gpt-4o-mini` |
| `EMBED_MODEL` | no | `text-embedding-3-small` (the only model with a measured threshold) |
| `ALLOWED_USER_IDS` | no | Comma-separated Telegram user ids, e.g. `123456789,987654321`. Empty means the bot is open to everyone and **every request is billed to your OpenAI key**. A malformed value stops startup instead of silently opening the bot. |

The index records the embedding model it was built with. Changing `EMBED_MODEL` on an existing index stops startup, because vectors from different models are incompatible and there is no migration: delete `data/chroma/` and upload again.

To try it, send the three files from [sample_docs/](sample_docs/) to the bot and ask, for example, *"Какой канал связи используется на станции?"* and then *"А запасной?"*.

### Tests and checks

```bash
pip install -r requirements-dev.txt   # runtime + pytest + fpdf2 (sample-document generator)
pytest                                # offline; needs no keys, network or Telegram
python -m evals.run_golden            # offline golden eval
python scripts/generate_sample_docs.py [dir]   # regenerate the corpus (needs a TTF font with Cyrillic)
python -m evals.calibrate_live        # manual, needs OPENAI_API_KEY, not part of CI
```

CI ([.github/workflows/ci.yml](.github/workflows/ci.yml)) runs `pytest`, then the golden eval as a separate step, then checks that the run left no runtime data behind. It needs no secrets.

## Security and data handling

- **Who can use it.** State-bearing interactions (uploading, asking, `/clear`) work only in a private chat. An optional allowlist rejects other users before any handler runs.
- **Uploads.** The original file is downloaded to a temporary directory under a fixed name, parsed in a worker thread and **deleted right after parsing**; raw originals are never stored. Limits (in [config.py](config.py)): 5 MB per file, 100 PDF pages, 150 000 extracted characters, 300 chunks, and a cap on unpacked DOCX size. The client's file name is sanitized, kept as metadata and never used as a path.
- **What is stored.** ChromaDB persists the extracted chunks, their embeddings and metadata (`user_id`, file name, chunk index, page, section) in `data/chroma/`, unencrypted and git-ignored.
- **Replace on re-upload.** Uploading a file with the same name replaces that user's previous logical document: new chunks are written first, leftovers of the old version are removed afterwards, and other files and other users are untouched.
- **What leaves your machine.** Document chunks and questions are sent to OpenAI for embeddings and chat. Server logs (INFO) include the routing decision, the retrieval query (which is user question text) and the file names and distances of retrieved chunks, but not document text.
- **Errors.** Expected validation errors are shown as written. Any other failure (OpenAI, Chroma, disk, bugs) produces one generic message for the user; details and traceback go only to the server log.
- **Current deletion limitation.** There is **no `/forget` command and no way to delete a document or one's data through the bot**. `VectorStore.delete_document` exists in code but is not exposed. To wipe everything, the operator deletes `data/chroma/`.

## Limitations

- **Russian-oriented router.** The anaphora, function-word and continuation lists are Russian. Other languages mostly fall back to "standalone", so follow-ups in them are not resolved.
- **Heuristic routing.** It is a bounded rule set, not language understanding. A known miss: a fragment with two content words and no pronoun (*"а если запасной не отвечает?"*) reads as standalone. The cost is one rephrase, by design.
- **Short memory is in-process.** It is lost on restart, has no time-to-live, and works for a single bot process.
- **Small synthetic corpus.** Everything above was measured on 3 fictional documents and 16 chunks.
- **Retrieval recall is not guaranteed.** The top-4 limit is fixed, and some evidence chunks can rank beyond it with real embeddings.
- **The relevance gate is coarse** and the live calibration is specific to the configured embedding model and corpus (see above).
- **Grounding is prompt-level.** `NO_ANSWER` is a contract with the model, not a verification of its answer. The offline eval never calls a live LLM, so answer quality is unmeasured.
- **Citations are retrieval-level, not claim-level.** The footer lists every fragment shown to the model (up to 4), not only the ones the answer relied on.
- **No document management.** No `/docs`, no `/forget`, no per-document delete.
- **No rate limiting.** With an empty allowlist anyone can spend your OpenAI key.
- **Not production-ready.** Single-process long polling, no deployment recipe, no monitoring.

## Possible follow-ups (not implemented)

- `/docs` and `/forget` commands.
- Persisted conversational memory with a time-to-live.
- Narrower citations based on fragment ids selected by the model.
- Retrieval recall work: larger top-k or query condensation, evaluated against the live embedding model.
- Optional Docker packaging.
- Rate limiting, if the bot is ever opened beyond an allowlist.

## Project layout

```
bot.py                     Telegram handlers, dispatcher wiring, startup checks
config.py                  limits, prompts, per-model relevance thresholds
app/
  access.py                optional user-id allowlist middleware
  routing.py               memory / follow-up / standalone router and query construction
  rag.py                   answer_question: the single pipeline used by the bot and the evals
  vector_store.py          ChromaDB wrapper: replace_document, retrieve_context
  document_loader.py       TXT / DOCX / PDF to chunks, with limits
  citations.py             source footer built from retrieval metadata
  llm_client.py            prompt assembly and the async OpenAI call
  short_memory.py          in-process per-user history
  uploads.py               safe display names for uploaded files
  errors.py                UserFacingError
evals/
  golden_cases.json        the 33 scenarios
  harness.py, embedding.py, run_golden.py    offline eval and its stub embeddings
  calibrate_live.py        manual live threshold measurement
sample_docs/               the Aurora demo corpus (generated)
scripts/generate_sample_docs.py
tests/
```

`data/` (the ChromaDB index), `.env` and `.venv` are git-ignored.
