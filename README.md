# NLP Chatbot

A retrieval-augmented generation (RAG) chatbot that answers students' questions about the
MSc Natural Language Processing programme at Trier University, using only official university
sources (web pages, PDFs and curated Q&A entries).

## Architecture

```
Browser (React UI)
   |
   v
FastAPI app (this repository, Docker container, CPU only)
   |-- embedding model  BAAI/bge-m3                              (in the app, CPU)
   |-- reranker         cross-encoder/ms-marco-MiniLM-L-6-v2     (in the app, CPU)
   |
   |-- ChromaDB server  shared knowledge base (chunks + bge-m3 vectors)
   |-- vLLM server      language model (Qwen2.5 instruct), OpenAI-compatible API
```

- **Frontend**: React + Vite in `rag-chat-ui/`, built into `static/` and served by FastAPI at `/`.
- **Backend**: FastAPI (`main.py`, `src/`), served by Uvicorn.
- **Language model**: runs on the vLLM server and is called over its OpenAI-compatible API
  (`src/llm/model_provider.py`). No language model runs in this app.
- **Embedding model and reranker**: run in the app, on CPU by default (`CHATBOT_DEVICE`).
- **Vector store**: the shared ChromaDB server (`chromadb.HttpClient`). There is no local store,
  and the same collection is used by every environment (development and server).
- **Retrieval**: LlamaIndex.

The app needs both servers: their settings are required and have no defaults (see Configuration).

## How a question is answered

1. **Retrieval** (`src/retrieval/retrieval.py`): hybrid search over a candidate pool
   (`CHATBOT_RERANK_CANDIDATE_POOL_SIZE`): vector search with bge-m3 plus keyword search, fused with
   relative scores (weights 0.8 / 0.2). The CrossEncoder reranks the candidates down to `k`, then
   a category filter and a distance threshold (`CHATBOT_MAX_RETRIEVAL_DISTANCE`) drop chunks that
   are not about the question. If nothing is left, the model is not called.
2. **Multi-part messages** (`src/retrieval/multipart.py`): a message with several questions
   (numbered items, or sentences ending in "?") is split. Every question gets its own retrieval
   and its own model call, and the final layout is built in code: *General information* (only
   facts from the sources about the user's situation), *Regarding ...* group headings, numbered
   items each with their own source links, and *Next steps*.
3. **Generation**: the prompt (`src/prompts/prompts.py`) asks the model to answer only from the
   context, copying facts verbatim, or to reply `NOT_ANSWERED`.
4. **Grounding check**: every sentence of the answer is checked against its context and dropped if
   it states a number, ordinal or month that is not in the context, if less than half of its
   content words are in the context, if it is a question, or if it starts with "Yes"/"No" without
   such a verdict in the context. If nothing is left, the answer says the sources don't cover the
   question and gives the Admissions Office e-mail.
5. **Answer guards**: deterministic fixes after generation (invented fees, ECTS conversions,
   semester abbreviations, no URLs in the answer text).
6. **Source links** (`src/api/routes/ask.py`): every page the answer is drawn from is cited (at
   most 3). A curated Q&A entry is cited by the link written in its own text, or not at all.

Special cases:
- **GPA conversion** questions are answered by a deterministic formula
  (`src/services/gpa_conversion.py`), without retrieval.
- **"How can I apply (for) NLP?"**: when the programme name follows "apply", the question is
  answered like the general "How can I apply?", and the programme page is added as an extra link.

Nothing is stored about users: there is no chat history and no cookie.

## Knowledge base

The knowledge base is the shared ChromaDB collection (`CHATBOT_COLLECTION_NAME`).

- `data_sources.yaml` lists the seed pages. The crawler follows their links (also links written
  in the text) up to `CHATBOT_CRAWL_MAX_DEPTH` hops and `CHATBOT_CRAWL_MAX_PAGES` pages, within
  `CHATBOT_CRAWL_ALLOWED_DOMAINS`. An entry with `stop_at: "<heading>"` is cut at that
  heading: the heading and everything after it are not ingested and their links are not
  followed (e.g. `stop_at: "Publications"` on a professor's page). If the page has no such
  heading, it is left out and a warning is logged.
- Web pages are chunked by section, PDFs with pdfplumber (text layer only, no OCR), the exam
  regulations by § and module.
- Curated Q&A entries are added separately with `scripts/ingest_manual_qa.py`, and a single new
  page with `scripts/add_source.py`.

Once at startup, `ensure_ingested()` (`src/ingestion/ingestion.py`) checks the collection. Only
an **empty** collection is built automatically. If the chunking strategy changed or the categories
no longer match `data_sources.yaml`, it only logs a warning: the collection is shared, and a
rebuild deletes everything, including the curated Q&A entries and the separately added chunks.
Rebuild by hand when needed (`run_ingestion()`, then `scripts/ingest_manual_qa.py` again).

Every write sets two metadata fields on each chunk, both Unix time in seconds (UTC):
`created_at` (first time the chunk id was stored, kept when it is written again) and `updated_at`
(last write). They can be used in filters, e.g. `collection.get(where={"updated_at": {"$gt": 1764500000}})`.
Chunks written before this was added, or by other scripts, have no timestamps. Deletions made by
the ingestion code and scripts are appended to `logs/chroma_deletions.jsonl` (time, machine,
user, reason, ids) on the machine that made them (`src/vectordb/write_log.py`).

## Requirements

- Python 3.12 or newer (the Docker image uses 3.12)
- Node.js 22 for building the frontend
- Network access to the ChromaDB server and the vLLM server

## Setup (development)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Create `.env` in the project root (it is in `.gitignore`, never commit it):

```
CHATBOT_CHROMA_HOST=<host>
CHATBOT_CHROMA_PORT=<port>
CHATBOT_CHROMA_SSL=false
CHATBOT_LLM_API_BASE=http://<host>:<port>/v1
CHATBOT_LLM_API_KEY=<key>
CHATBOT_LLM_API_MODEL=<model id, as GET <api base>/models lists it>
```

Build the frontend into `static/`:

```bash
cd rag-chat-ui && npm install && npm run build && cd ..
```

Run:

```bash
./start.sh --reload
```

The script checks that the frontend has been built and supports `HOST` and `PORT` environment
variables. Open `http://127.0.0.1:8000/`. The API docs (Swagger UI) are at
`http://127.0.0.1:8000/docs`.

## Running with Docker

By default the Docker setup is meant for a server without a GPU: the image installs the CPU-only
build of torch, and `docker-compose.yml` sets `CHATBOT_DEVICE=cpu`. For a GPU, see below.

1. Put the `.env` described above next to `docker-compose.yml`.
2. Build and start:

   ```bash
   docker compose up -d --build
   docker compose logs -f
   ```

- The frontend is built inside the image, so no `npm` is needed on the server.
- The app listens on port 8000, or on `CHATBOT_PORT` from `.env` (e.g. `CHATBOT_PORT=8080` on a
  server where ChromaDB already uses port 8000).
- Logs and the downloaded models are kept in `./var`, so they survive rebuilding the image.
- `OMP_NUM_THREADS` / `MKL_NUM_THREADS` in `docker-compose.yml` should match the number of CPU
  cores of the server.
- After a code change: `git pull` and `docker compose up -d --build`. After a change of `.env`
  only: `docker compose up -d`.

### On the GPU server

`docker-compose.gpu.yml` runs the query embedding and the reranking on the GPU: it builds the image
with the CUDA build of torch, gives the container the GPU and 2 CPU cores, and sets
`CHATBOT_DEVICE=cuda`. bge-m3 is then loaded in float16 (about 1.1 GB). vLLM on the same GPU has to
leave room for it (`--gpu-memory-utilization 0.75` on the 11 GB 2080 Ti), since Docker cannot limit
the GPU memory of a container.

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build
```

ChromaDB's own copy of bge-m3 is only used for ingestion and stays on the CPU
(`CHATBOT_CHROMA_EMBEDDING_DEVICE=cpu`).

## Configuration

All settings are environment variables prefixed with `CHATBOT_` (or lines in `.env`), defined in
`src/config.py`. An environment variable overrides `.env`, which overrides the default.

| Variable | Default | Description |
|---|---|---|
| `CHATBOT_LLM_API_BASE` | required | vLLM server, e.g. `http://<host>:<port>/v1` |
| `CHATBOT_LLM_API_KEY` | required | API key of the vLLM server |
| `CHATBOT_LLM_API_MODEL` | required | Model id, as `GET <api base>/models` lists it |
| `CHATBOT_CHROMA_HOST` | required | Host of the shared ChromaDB server |
| `CHATBOT_CHROMA_PORT` | required | Port of the shared ChromaDB server |
| `CHATBOT_CHROMA_SSL` | required | `true` / `false`: HTTPS to the ChromaDB server |
| `CHATBOT_CHROMA_API_KEY` | none | Bearer token for the ChromaDB server, if it needs one |
| `CHATBOT_COLLECTION_NAME` | `chroma_db` | ChromaDB collection |
| `CHATBOT_DEVICE` | `cpu` | Device of the embedding model and the reranker: `cpu`, `auto` (least busy CUDA GPU, then MPS, then CPU), or a torch device such as `cuda:1` or `mps` |
| `CHATBOT_CHROMA_EMBEDDING_DEVICE` | `cpu` | Device of the bge-m3 copy used for ingestion (loaded only when documents are embedded) |
| `CHATBOT_DEFAULT_K` | `4` | Chunks per question after reranking |
| `CHATBOT_RERANKER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | CrossEncoder used for reranking |
| `CHATBOT_RERANK_CANDIDATE_POOL_SIZE` | `25` | Candidates from hybrid search that are reranked; fewer is faster on CPU |
| `CHATBOT_RERANKER_MAX_LENGTH` | model default (512) | Max tokens per (question, chunk) pair in the reranker; lower is faster on CPU |
| `CHATBOT_MAX_RETRIEVAL_DISTANCE` | `0.45` | Max vector distance of a chunk that is kept |
| `CHATBOT_MULTIPART_K_PER_SUBQUESTION` | `3` | Chunks per question of a multi-part message |
| `CHATBOT_MULTIPART_MAX_SUBQUESTIONS` | `10` | Questions of a multi-part message that get their own retrieval |
| `CHATBOT_MAX_NEW_TOKENS` | `512` | Max tokens generated per model call |
| `CHATBOT_REPETITION_PENALTY` | `1.05` | Repetition penalty of the language model |
| `CHATBOT_GENERATION_TIMEOUT_S` | `90.0` | Timeout of a request to the vLLM server, in seconds |
| `CHATBOT_PROGRAMME_PAGE_URL` | NLP master's page | Extra link for "apply for NLP" questions |
| `CHATBOT_DATA_SOURCES_FILE` | `./data_sources.yaml` | Seed pages for crawling |
| `CHATBOT_CRAWL_MAX_DEPTH` | `2` | Link hops followed from each seed page |
| `CHATBOT_CRAWL_MAX_PAGES` | `200` | Max pages visited per crawl |
| `CHATBOT_CRAWL_ALLOWED_DOMAINS` | `["uni-trier.de"]` | Domains links may point to |
| `CHATBOT_CRAWL_EXCLUDED_URLS` | 3 paths of unrelated departments | URL parts that are not crawled |
| `CHATBOT_LOG_DIR` | `./logs` | Log files (rotated daily) |
| `CHATBOT_LOG_LEVEL` | `INFO` | Log level |
| `CHATBOT_LOG_BACKUP_DAYS` | `60` | Days of log files kept |
| `CHATBOT_RATE_LIMIT_PER_MINUTE` | `20` | Questions per minute from one browser (IP address + the web UI's `X-Client-ID`); `0` turns the limit off |
| `CHATBOT_RATE_LIMIT_PER_IP_PER_MINUTE` | `300` | Questions per minute from one IP address in total (people sharing one, e.g. in a seminar); `0` turns it off |
| `CHATBOT_CHECK_SOURCE_LINKS` | `true` | Check links that are only written in a source's text before they are shown as a chip; a page that does not exist (404/410) is not shown |
| `CHATBOT_LINK_CHECK_TIMEOUT_S` | `2.0` | Timeout of one link check, in seconds; a link that cannot be checked is kept |
| `CHATBOT_LINK_CHECK_CACHE_HOURS` | `24.0` | How long the result of a link check is reused |
| `CHATBOT_CACHE_DIR` | `./.cache` | Downloaded models (Hugging Face cache) |

## API

Every response has an `X-Request-ID` header (see Logging).

### `GET /health`

```json
{ "status": "ok" }
```

### `GET /api/suggested-questions`

The example questions shown on the empty chat page.

### `POST /api/ask`

| Field | Type | Required | Description |
|---|---|---|---|
| `query` | string | yes | The question, 1 to 1500 characters (`MAX_QUERY_CHARS` in `src/api/schemas.py`) |
| `k` | int | no | Chunks after reranking, `1 <= k <= 20`, default `CHATBOT_DEFAULT_K` |

```bash
curl -X POST http://127.0.0.1:8000/api/ask \
  -H "Content-Type: application/json" \
  -d '{"query": "What English proficiency proof is required?"}'
```

Response fields:
- `answer`: the answer shown to the user.
- `cited_sources`: every page the answer is drawn from (`title`, `url`, `category`), most relevant first.
- `primary_source` / `source`: the first of them, or `null`.
- `sources`: all retrieved chunks with their rerank score (`distance`).
- `prompt`: the prompt(s) sent to the model.
- `categories_used`, `question`.

Errors: `400` if the collection is empty, `422` for an invalid request, `429` if one browser sends
more than `CHATBOT_RATE_LIMIT_PER_MINUTE` questions within a minute (or one IP address more than
`CHATBOT_RATE_LIMIT_PER_IP_PER_MINUTE`). The web UI sends a random id kept in the browser as
`X-Client-ID`, so people who share one IP address each get their own limit.

## Logging and tracing

Every request gets a short id (or keeps a safe incoming `X-Request-ID`), which is written into
every log line of that request and returned in the `X-Request-ID` response header. The same id is
sent to the vLLM server.

Each question is logged step by step (`src/utils/pipeline_log.py`). Every step starts with a line
of dashes and its number, says what its numbers mean, and lists one chunk per line:

```
----------------------------------------------------------------------------------------------------
[5] RERANK (cross-encoder cross-encoder/ms-marco-MiniLM-L-6-v2) - 25 candidate(s), best 4 kept, 0.18s
    question: 'how can i apply?'
    score = how well the chunk answers the question, read together with it: higher = better (KEPT = goes to step 6)
KEPT   1. score   6.83 | /en/studies/application-admission/... | Application: ...
```

| Step | What it shows | Number |
|---|---|---|
| 1 REWRITE | the question before and after the rewrite, for the model and for the search | - |
| 2 VECTOR SEARCH | the 25 closest chunks (bge-m3) | cosine distance, lower = closer |
| 3 KEYWORD SEARCH | the keywords and the chunks that contain them | number of keyword matches |
| 4 FUSION | both lists together: the candidates for the reranker | 0.8 x vector + 0.2 x keyword |
| 5 RERANK | all candidates in the cross-encoder's order, the best 4 kept | relevance, higher = better |
| 6 FILTER | relevance (rerank score or distance), then category: the chunks the model gets | KEPT / REL / CAT |
| 7 PROMPT | the full prompt | - |
| 8 ANSWER | the model's answer, the sentences the grounding check dropped, the final answer | - |

Before the steps, `Client: ip=... client_id=...` names who asked (the web UI's `X-Client-ID`;
`none` without one), and a question over the rate limit is logged as `Too many questions (429)`
with the same ip and client id. `grep <client_id>` shows every question of one browser.

Every line of a step starts with the request id, so one request can be read completely, also
when the lines of many requests are mixed under load. The HTTP calls to ChromaDB and vLLM are not
logged line by line (only failures):

```bash
grep a3f9c2d1 logs/app_$(date +%F).log                       # one request, all steps (today)
grep a3f9c2d1 var/logs/app_*.log                             # the same in Docker, any day
docker compose logs -f --tail 0 chatbot                      # live, on the server
```

Each day has its own file, `logs/app_<YYYY-MM-DD>.log` (`var/logs/` in Docker); files older than
`log_backup_days` (60) are deleted. Hugging Face Hub requests made while the models load (their
404s only mean an optional model file does not exist) are not logged.

## Tests

```bash
python -m pytest
```

The tests do not contact the ChromaDB or vLLM server.

## Running the test questions

`loadtest/run_questions.py` sends every question of a CSV file to a running chatbot and saves each
answer next to its question. It only needs the Python standard library.

1. Start the app (see Setup or Running with Docker), or use the server URL. All questions come
   from one IP address without a client id, so start the app with `CHATBOT_RATE_LIMIT_PER_MINUTE=0`
   and `CHATBOT_RATE_LIMIT_PER_IP_PER_MINUTE=0` for the test (otherwise everything after the
   20th question in a minute gets `429`).
2. Run the script from the project root:

```bash
# local app, one question at a time
python loadtest/run_questions.py

# server, 10 questions at a time
python loadtest/run_questions.py --url http://<server-ip>:8000 --concurrency 10

# also record vLLM's GPU use while the questions run
python loadtest/run_questions.py --url http://<server-ip>:8000 --concurrency 10 \
    --metrics-url http://<server-ip>:8010/metrics
```

| Option | Default | Meaning |
|---|---|---|
| `--url` | `http://127.0.0.1:8000` | chatbot to ask |
| `--input` | `loadtest/load_test_questions_300.csv` | CSV with a `query` column (and optionally `id`) |
| `--output` | `loadtest/answers/answers_<date>_<time>.csv` | where the answers are saved |
| `--concurrency` | `1` | questions sent at the same time |
| `--timeout` | `180` | seconds to wait for one answer |
| `--metrics-url` | none | vLLM `/metrics`; saves `<output>_gpu.csv` (requests running/waiting, KV cache use) |

The output CSV has the columns `id, query, answer, sources, status, seconds, request_id`, in the
order of the input, and the script prints a summary of the response times at the end. To see how
an answer was produced, look up its request id in that day's log: `grep <request_id> logs/app_<date>.log`
(local) or `grep <request_id> var/logs/app_<date>.log` (Docker).

## Useful scripts

All in `scripts/`; the read-only ones never write to ChromaDB.

| Script | What it does |
|---|---|
| `ask_walkthrough.py` | Runs `/api/ask` step by step in IPython with the real functions (hits, prompts, model replies, dropped sentences) |
| `diagnose_retrieval.py` | Read-only: what retrieval finds for a question |
| `diagnose_multipart_question.py` | Read-only: retrieval for every question of a multi-part message |
| `compare_retrieval.py` | Read-only: compares retrieval between two collections |
| `audit_chunks.py` | Read-only: checks every stored chunk for broken text |
| `ingest_manual_qa.py` | Adds the curated Q&A entries from `eval_data/curated_manual_qa.yaml` (not in git) to the collection |
| `add_source.py` | Adds one page from `data_sources.yaml` without a full rebuild (dry run unless `--apply`) |

## Project structure

```
main.py                 FastAPI app, startup (models, warm-up), request-id middleware
src/api/                routes (/api/ask, ...) and schemas
src/retrieval/          hybrid retrieval, reranking, multi-part pipeline, answer guards
src/prompts/            prompts for the language model
src/llm/                vLLM client and device selection
src/embeddings/         bge-m3 setup
src/vectordb/           ChromaDB client
src/ingestion/          crawling, chunking of web pages and PDFs, ingestion
src/services/           GPA conversion
src/utils/              logging, request ids
rag-chat-ui/            React frontend (built into static/)
data_sources.yaml       seed pages
Dockerfile, docker-compose.yml
```
