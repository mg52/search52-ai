# search52-ai

A small in-memory search service that uses an LLM to label documents.

- **Index** (`POST /documents`) — a document is `{"id", "content"}`, both required.
  The `content` is sent to the LLM with one prompt (`internal/ai/prompts.go`) that
  asks for about `AVG_LLM_LABEL_FOR_INDEX` labels on average (a hint, not a limit), broad categories first and then the specific and
  detailed ones, each a simple English word. With `LLM_SEND_EXISTING_LABELS=true` the prompt also lists the labels
  the index already has so the LLM reuses them. Labels are normalized: lowercase; spaces, `_` and `-` count as word
  separators, labels with more than `LLM_MAX_LABEL_WORDS` words are ignored (a
  multi-word label is stored with single hyphens, e.g. `noise-cancelling`), and
  plural endings are dropped for display (`waffles` → `waffle`, `batteries` → `battery`).
  Matching does not rely on that guess: labels are compared by a stem key that
  brings a singular and its plural together (`movie`/`movies`, `watch`/`watches`,
  `battery`/`batteries`, `glass`/`glasses` all match). Irregular plurals (`mice`,
  `knives`) still do not. The service keeps `id → labels`, `label key → ids` and
  `id → document` in memory.
- **Search** (`POST /search`) — the query goes through the same prompt and
  normalization, and every document sharing a label with it is returned as the
  stored `id` + `content` + `score`, best first. Rare labels count more: each
  query label is worth its IDF, `ln(1 + (N - n + 0.5) / (n + 0.5))`, where `N`
  is the number of documents in the index and `n` the number with that label
  (the BM25 form), and a document's score is the sum of the IDFs of the query
  labels it has. A label on almost every document (`clothing` in a clothes shop)
  is worth almost nothing, so it cannot carry a result. With 5 documents and a
  query labelled `audio, earphone, speaker` where `audio` is on d1, d2, d3,
  `earphone` on d2 and `speaker` on d2, d3, d4: `audio` and `speaker` weigh
  0.539, `earphone` 1.386, so d2 = 2.464, d3 = 1.078, d1 = d4 = 0.539. Ties are
  ordered by id. Scores are shown with
  4 significant digits; sorting uses the exact values. Results scoring under `MIN_RELATIVE_SCORE` of the best one are dropped (the
  best result always stays) and at most `MAX_RESULTS` are returned.

The LLM output is parsed leniently, so the different ways models write a list
all give the same labels:

- commas, semicolons, `|`, newlines and ` and ` separate labels;
- a `<think>...</think>` block before the answer is skipped;
- numbering (`1. kitchen`, `2) kettle`), prefixes up to a colon (`Labels: ...`),
  JSON arrays and objects (`["a", "b"]`, `{"labels": [...]}`), bullets, quotes,
  markdown (`**a**`, `#a`), code fences, case and duplicates are cleaned up;
- as a last resort, a reply with none of these separators is read as space
  separated words (`kitchen kettle electric`).

If a reply is cut off by `LLM_MAX_TOKENS`, everything after its last separator
(or last space) is dropped, since the last label may be half written.

When an `Add` is still waiting for the LLM and the same id is deleted or indexed
again, the newer operation wins and the waiting one returns `409 Conflict`, so a
deleted document never comes back.

Nothing is persisted: restarting the service empties the index.

## Run

Needs an OpenAI-compatible chat endpoint (OpenAI, Ollama, ...).

```bash
LLM_BASE_URL=http://localhost:11434/v1 \
LLM_API_KEY=ollama \
LLM_MODEL=qwen3 \
go run ./cmd/server
```

All settings are environment variables. Only the first two are required.

**Server and LLM endpoint**

| Variable | Default | Description |
|---|---|---|
| `LLM_BASE_URL` | required | Base URL of the OpenAI-compatible chat endpoint, e.g. `http://localhost:11434/v1` for Ollama. A trailing `/` is ignored. |
| `LLM_MODEL` | required | Chat model name, e.g. `qwen3.5:9b`. |
| `LLM_API_KEY` | none | Sent as a bearer token. Leave it out for unauthenticated endpoints (Ollama accepts any value). |
| `PORT` | `8080` | HTTP port the server listens on. |
| `MAX_BODY_BYTES` | `1048576` | Largest request body accepted (1 MiB). Bigger bodies get `413`. |
| `MAX_BATCH_DOCUMENTS` | `100` | Most documents in one `/documents/batch` request (`413` above it). The batch is labelled one LLM call at a time, so this also limits how long one request runs. |
| `SHUTDOWN_TIMEOUT` | `30s` | On SIGINT/SIGTERM the server stops taking connections and waits this long for running requests before exiting. |
| `LLM_TIMEOUT` | `10m` | Time limit for one LLM call attempt, as a Go duration (`90s`, `10m`). Local reasoning models can be slow, so keep it generous. |
| `LLM_MAX_ATTEMPTS` | `3` | How many times an LLM call is tried in total. Only transient failures (network errors, 5xx, 408, 429) are retried, with exponential backoff (1s, 2s, 4s..., at most 1 minute). A `Retry-After` header is honoured; if it asks for more than 1 minute the call fails without retrying. `1` turns retries off. |
| `LLM_TEMPERATURE` | `0` | Sampling temperature, 0 to 2. `0` keeps the labels as repeatable as the model allows, so the same text gets the same labels. It is always sent, `0` included. |
| `LLM_MAX_TOKENS` | `300` | Most tokens one LLM reply may have, sent as `max_tokens`. A label list is short (about 3 tokens per label), so this is a safety net that stops a model that never ends the list from running for minutes. If a reply is cut off, everything after its last separator (the possibly half written label) is dropped. Keep it well above `AVG_LLM_LABEL_FOR_INDEX` x 6. |
| `LLM_REASONING_EFFORT` | `none` | Value of the `reasoning_effort` request field. `none` turns off chain-of-thought on reasoning models (Qwen3/3.5 via Ollama, OpenAI o-series), which only adds latency for labelling. Set it to an empty string to leave the field out if your endpoint rejects it. |

**Labelling** (what the LLM is asked for, and what is kept)

| Variable | Default | Description |
|---|---|---|
| `AVG_LLM_LABEL_FOR_INDEX` | `8` | How many labels the prompt tells the LLM to give, on average, for a document being indexed: fewer for a short or simple text, more for a detailed one. It is a hint, not a limit: every label the LLM returns is stored (`LLM_MAX_TOKENS` stops a runaway list). |
| `AVG_LLM_LABEL_FOR_SEARCH` | `4` | The same for a search query. Queries are short, and every extra query label can pull in unrelated documents, so keep it low. |
| `LLM_SEND_EXISTING_LABELS` | `false` | `true` or `false`. When `true`, every labelling call (documents and search queries) uses a second prompt: the normal one plus every label the index already has, most used first, with an instruction to reuse them instead of inventing synonyms. This makes the vocabulary more consistent, but the prompt carries every label, so it grows with the index and each call gets slower and costlier. `false` sends the normal prompt only. |
| `LLM_MAX_LABEL_WORDS` | `1` | Most words in one label. With `1` the LLM is asked for single words and any longer label is ignored. Words are split on spaces, `_` and `-`. The prompt follows this setting. |

**Search ranking** (applied at query time, so changing them needs no re-indexing)

| Variable | Default | Description |
|---|---|---|
| `MIN_RELATIVE_SCORE` | `0.4` | Results scoring less than this fraction of the best result are dropped (0 to 1; `0.4` means under 40% of the top score). The best result always stays. `0` keeps every match. |
| `MAX_RESULTS` | `100` | Most documents one search returns, best first. |

Real-LLM check: `integration_test/sample_documents.json` holds a 24-document
corpus (POST it to `/documents/batch` as is) and `integration_test/queries.json`
the queries run against it.

Docker: `docker build -t search52-ai .`, then `docker run -p 8080:8080 -e LLM_BASE_URL=... -e LLM_MODEL=... search52-ai`.

## API

| Method | Path                | Description                                              |
|--------|---------------------|----------------------------------------------------------|
| POST   | `/documents`        | Index one document (`id` and `content` required; same `id` replaces) |
| POST   | `/documents/batch`  | Index many documents (`{"documents": [...]}`, at most `MAX_BATCH_DOCUMENTS`) |
| GET    | `/documents/{id}`   | One document with its labels (`404` if missing)          |
| GET    | `/documents`        | Documents with their labels, by id: `?offset=0&limit=100` (limit 1 to 1000); also returns `total` |
| DELETE | `/documents/{id}`   | Remove a document                                        |
| POST   | `/search`           | Search by `{"q": "..."}`                                 |
| GET    | `/health`           | Liveness                                                 |

```bash
curl -X POST localhost:8080/documents -d '{"id": "audio-02", "content": "Bose QuietComfort earbuds with adjustable noise cancelling and a secure in-ear fit for workouts."}'
# {"id":"audio-02","content":"...","labels":["audio","sound","earphones","noise-cancelling"]}

curl -X POST localhost:8080/search -d '{"q": "noise cancelling earbuds"}'
# {"labels":["earphones","noise-cancelling",...],"documents":[{"id":"audio-02","content":"...","score":6.94}]}

curl 'localhost:8080/documents?offset=0&limit=10'
# {"total":1,"offset":0,"limit":10,"documents":[{"id":"audio-02","content":"...","labels":[...]}]}
```

Errors are `{"error": "..."}`:

| Status | When |
|--------|------|
| `400` | Invalid JSON, or a missing or blank `id`, `content` or `q` (whitespace only counts as blank). A batch gets `400` only when every document was invalid. |
| `404` | `GET` or `DELETE` of an unknown id. |
| `409` | The document was deleted or indexed again while this request was waiting for the LLM; the newer request won. |
| `413` | Body over `MAX_BODY_BYTES`, or a batch over `MAX_BATCH_DOCUMENTS`. |
| `502` | The LLM call failed or returned no usable labels. A batch gets it when nothing was indexed because of LLM failures (partial success is `201` with the failures in `errors`). The LLM's own error body is only logged, never sent to the client. |

The server sets read timeouts (10s for headers, 1 minute for the whole
request) and an idle timeout (2 minutes). There is no write timeout, because a
request waits for LLM calls, which `LLM_TIMEOUT` x `LLM_MAX_ATTEMPTS` already
limits per document.
