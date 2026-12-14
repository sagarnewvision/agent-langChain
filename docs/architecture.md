# Agent and Framework Guide

This guide describes the current implementation: how requests move through the
agent, when its tools are selected, how documents are indexed, and how to run
and evaluate the API.

## 1. Architecture at a glance

```text
                         +----------------------+
Client --HTTP----------> | FastAPI               |
                         | /api/v1/chat          |
                         | /api/v1/ingest        |
                         | /api/v1/health        |
                         +----------+-----------+
                                    |
                         +----------v-----------+
                         | LangChain agent       |
                         | LangGraph checkpoint  |
                         +----+-----------+-----+
                              |           |
                       chat model     selected tool
                              |           |
              +---------------+-----------+---------------+
              |               |           |               |
       Ollama or OpenAI   Knowledge RAG  Wikipedia      Weather
                              |           |               |
                       query embedding  Wikipedia API  Open-Meteo
                              |
                         ChromaDB
```

The chat model is selected by `LLM_PROVIDER`. The agent receives the user's
question and the three registered tools. The model decides whether a tool is
needed, which tool to call, and what arguments to supply. A tool call is not
guaranteed for every request; selection is guided by the system prompt and the
model's judgment.

OpenTelemetry spans add a separate execution boundary for observability:
FastAPI requests, `agent.invoke`, and `rag.retrieve` are traced by name. The
agent span records conversation and model identifiers, the input and output,
an extracted plan (AI message content plus tool decisions), tool calls and
results, and retrieved company passages. The RAG span records the retrieval
query, requested/result counts, and documents when content capture is enabled.
With no OTLP collector endpoint configured, spans are also written locally to
`data/telemetry/spans.jsonl` by default.

There are two related but separate flows:

1. **Ingestion** reads local files, chunks their text, embeds each chunk, and
   stores the vectors and metadata in ChromaDB.
2. **Chat** invokes the agent. If it calls `knowledge_search`, the query is
   embedded with the configured embedding model and matched against ChromaDB.
   The model then writes the final response using the tool result.

## 2. Important modules

| Module | Responsibility |
| --- | --- |
| `app/main.py` | Creates the FastAPI app, configures logging, and registers the API router. |
| `app/config.py` | Loads `.env`, provider settings, document paths, and retrieval/chunk settings. |
| `app/llm.py` | Creates the chat and embedding clients for Ollama or an OpenAI-compatible endpoint. |
| `app/agent/agent_builder.py` | Registers the tools, creates the LangChain agent and in-memory checkpointer, and returns the answer and execution trace. |
| `app/agent/prompts.py` | Instructions for choosing tools and answering company-policy questions from documents. |
| `app/tools/knowledge_tool.py` | Retrieves company-document passages from ChromaDB. |
| `app/tools/wikipedia_tool.py` | Searches Wikipedia for general public information. |
| `app/tools/weather_tool.py` | Geocodes a city and retrieves current weather from Open-Meteo. |
| `app/ingestion/document_loader.py` | Loads PDF, DOCX, TXT, MD, JSON, and CSV files as LangChain documents. |
| `app/ingestion/chunking.py` | Splits documents into overlapping character-based chunks. |
| `app/ingestion/pipeline.py` | Embeds chunks, updates ChromaDB, and writes ingestion outputs. |
| `app/rag/vector_store.py` | Creates the cached ChromaDB and embedding clients. |
| `app/api/routes.py` | Implements health, ingestion, and chat endpoints. |
| `app/api/schemas.py` | Validates request and response data. |

## 3. Tools: when they are called

The system prompt routes requests by intent. These are selection guidelines,
not deterministic rules; verify actual calls in the response's `tool_calls`.

### `knowledge_search(query, top_k=RETRIEVAL_K)`

Use for questions about internal company documents: policies, leave, benefits,
working hours, the employee FAQ, and the handbook.

- `query`: search phrase generated from the user's question.
- `top_k`: number of passages to retrieve, from 1 to 10; defaults to
  `RETRIEVAL_K` (4 in the sample configuration).
- Returns JSON passages with content, source, page, chunk ID, and Chroma
  distance.
- Company-policy answers should be grounded in these passages. If the
  documents do not provide an answer, the agent should say so rather than
  inventing a policy.
- Chroma distance is a distance measure, not a probability; smaller is
  generally closer.

### `wikipedia_search(query, result_count=3)`

Use for general public factual questions, not company-specific policy.

- `query`: Wikipedia search terms.
- `result_count`: number of search results, from 1 to 10; defaults to 3.
- Returns Wikipedia titles and snippets. It does not retrieve full articles.

### `weather_search(city, temperature_unit="celsius")`

Use for current weather requests.

- `city`: location name used for geocoding.
- `temperature_unit`: `celsius` or `fahrenheit`; defaults to Celsius.
- Calls Open-Meteo geocoding followed by its current-weather endpoint.
- The current implementation uses the first geocoding result. Ambiguous city
  names may therefore resolve to the wrong location.

### Examples of intended routing

| User request | Expected tool behavior |
| --- | --- |
| “How many annual-leave days do full-time employees receive?” | `knowledge_search`; answer from the leave policy. |
| “Who was Ada Lovelace?” | `wikipedia_search`. |
| “What is the current weather in Oslo in Fahrenheit?” | `weather_search` with `city="Oslo"` and `temperature_unit="fahrenheit"`. |
| “Compare our work hours with the definition of a four-day workweek.” | Use knowledge search for company hours and Wikipedia for the general concept. |
| “What is the next company holiday date?” | Search company documents, then state the date is unavailable if no date is listed. |

The agent may make multiple calls when a task requires them. It should avoid
unnecessary calls and should not claim a tool was used unless it appears in the
trace.

## 4. Ingestion and retrieval lifecycle

### Ingest

From the project root:

```powershell
.\venv\Scripts\python.exe -m scripts.ingest
```

The pipeline:

1. Recursively discovers supported files below `RAW_DATA_DIR`.
2. Extracts text and source metadata. PDFs retain page numbers; other formats
   are represented as a single page.
3. Splits text into overlapping chunks using `CHUNK_SIZE` and
   `CHUNK_OVERLAP` (character counts, not token counts).
4. Removes existing Chroma records with the same source filename and adds the
   newly embedded chunks.
5. Writes an ingestion summary to `data/ingestion_logs/latest_ingestion.json`,
   logs to `data/ingestion_logs/agent_evaluation.log`, and an inspectable
   chunk copy to `data/processed/chunks.json`.

The command reports discovered files, successfully ingested files, added
chunks, and errors. Check `errors` before relying on the index.

### Query

When `knowledge_search` runs, its `query` is embedded using the same configured
embedding model used during ingestion. Chroma returns the nearest passages and
metadata. The agent uses those results to form the final answer.

**Keep the embedding model and vector index consistent.** Changing from a
768-dimensional embedding model to `text-embedding-3-large` (3072 dimensions),
or changing to another embedding space, requires a fresh collection or
persistence directory followed by re-ingestion. For example, set both:

```dotenv
CHROMA_PERSIST_DIR=data/vector_db/chroma_azure_3072
CHROMA_COLLECTION=company_knowledge_azure_3072
```

Do not delete the old index just to change models; a new path and collection
preserve it. Document text is sent to the configured embedding provider during
ingestion, so confirm the documents are approved for that processing.

## 5. Providers and configuration

Copy the sample file if you do not already have a project `.env`:

```powershell
if (!(Test-Path .env)) { Copy-Item .env.example .env }
notepad .env
```

The sample selects `LLM_PROVIDER=openai`. Configure a valid API key locally.
The checked-in template leaves `OPENAI_API_KEY` empty. Never commit `.env` or
paste credentials into chat, tickets, or logs. If a key has been exposed,
revoke or rotate it at the provider.

### Configuration variables

| Variable | Purpose | Sample/default |
| --- | --- | --- |
| `LLM_PROVIDER` | Selects `ollama` or `openai`. | Sample: `openai`; code default: `ollama`. |
| `OLLAMA_BASE_URL` | Ollama server URL. | `http://localhost:11434` |
| `OLLAMA_CHAT_MODEL` | Ollama chat model. | `qwen3.5:4b` |
| `OLLAMA_EMBEDDING_MODEL` | Ollama embedding model. | `nomic-embed-text:latest` |
| `OPENAI_BASE_URL` | OpenAI-compatible API base URL. | Azure AI Foundry sample endpoint in `.env.example`. |
| `OPENAI_API_KEY` | Credential for the OpenAI-compatible endpoint. | Set privately in `.env`. |
| `AZURE_OPENAI_API_KEY` | Alternate key variable accepted by the app. | Optional fallback if `OPENAI_API_KEY` is absent. |
| `OPENAI_CHAT_MODEL` | Chat deployment/model name. | `gpt-6-luna` |
| `OPENAI_EMBEDDING_MODEL` | Embedding deployment/model name. | `text-embedding-3-large` |
| `RAW_DATA_DIR` | Input document directory. | `data/raw` |
| `PROCESSED_DATA_DIR` | Inspectable processed output directory. | `data/processed` |
| `CHROMA_PERSIST_DIR` | Persistent Chroma database directory. | `data/vector_db/chroma_db` |
| `CHROMA_COLLECTION` | Chroma collection name. | `company_knowledge` |
| `CHUNK_SIZE`, `CHUNK_OVERLAP` | Character chunking settings. | `1000`, `150` |
| `RETRIEVAL_K` | Default number of RAG passages. | `4` |
| `RUN_LLM_TESTS` | Enables the live agent integration test. | `false` |

The project loads `.env` with `python-dotenv`. By default, an already-set
process/Windows environment variable takes precedence over `.env`. This often
explains why a stale API key is used. To clear a stale user-level key in
PowerShell (then open a new terminal and restart the API):

```powershell
Remove-Item Env:OPENAI_API_KEY -ErrorAction SilentlyContinue
[Environment]::SetEnvironmentVariable("OPENAI_API_KEY", $null, "User")
```

The app reads configuration at process startup. Restart the API after changing
`.env`.

## 6. Run the application

Install dependencies into the virtual environment:

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

Check the configured chat and embeddings connection. This makes live provider
requests:

```powershell
.\venv\Scripts\python.exe -m scripts.check_llm_provider
```

After configuring a fresh Chroma location if needed, ingest documents, then
start the API:

```powershell
.\venv\Scripts\python.exe -m scripts.ingest
.\venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Open `http://127.0.0.1:8000/docs` for Swagger UI.

### Useful command reference

Run these commands from the project root in PowerShell:

```powershell
# Install/update project dependencies
.\venv\Scripts\python.exe -m pip install -r requirements.txt

# Test the configured chat and embedding provider
.\venv\Scripts\python.exe -m scripts.check_llm_provider

# Ingest or refresh documents in the configured Chroma collection
.\venv\Scripts\python.exe -m scripts.ingest

# Start the API (stop it with Ctrl+C)
.\venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload

# Run unit tests
.\venv\Scripts\python.exe -m pytest -v

# Run the baseline evaluation and write reports/baseline_evaluation.json
.\venv\Scripts\python.exe -m evaluation.run_baseline
```

Check whether the API process is responding:

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8000/api/v1/health"
```

Send a chat request directly from PowerShell:

```powershell
$body = @{
    question = "What are the company's standard working hours?"
    session_id = "docs-demo"
} | ConvertTo-Json

Invoke-RestMethod `
    -Method Post `
    -Uri "http://127.0.0.1:8000/api/v1/chat" `
    -ContentType "application/json" `
    -Body $body
```

Use the same `session_id` for follow-up questions. The Swagger UI at
`http://127.0.0.1:8000/docs` can also submit these requests interactively.

### API endpoints

| Method and route | Purpose |
| --- | --- |
| `GET /api/v1/health` | Basic process health check; does not verify provider credentials. |
| `POST /api/v1/ingest` | Ingest files from `RAW_DATA_DIR`. |
| `POST /api/v1/chat` | Run an agent question. |

Chat request:

```json
{
  "question": "How many annual-leave days do full-time employees receive?",
  "session_id": "employee-demo"
}
```

The question must be 1–10,000 characters; `session_id` defaults to `"default"`.
Use the same ID for turns in the same conversation and a different ID for a
separate conversation.

The response contains the answer and an execution trace:

```json
{
  "session_id": "employee-demo",
  "question": "How many annual-leave days do full-time employees receive?",
  "answer": "The leave policy provides 15 days per year for full-time employees.",
  "tool_calls": [
    {
      "name": "knowledge_search",
      "args": {
        "query": "annual leave full-time employees days per year",
        "top_k": 4
      }
    }
  ],
  "tool_results": [
    {
      "name": "knowledge_search",
      "content": "[{\"content\":\"...\", \"source\":\"leave_policy.docx\", \"page\":1}]"
    }
  ]
}
```

Actual wording, calls, and arguments depend on the model. The LangGraph
checkpointer is in memory: conversation history is lost when the API process
restarts, and separate API workers do not share this state.

## 7. Evaluation and tests

Run the unit tests:

```powershell
.\venv\Scripts\python.exe -m pytest -v
```

The baseline evaluation runner reads
`datasets/rag_evaluation/test_cases.json` and writes
`reports/baseline_evaluation.json`:

```powershell
.\venv\Scripts\python.exe -m evaluation.run_baseline
```

This is a basic execution-trace runner, **not** a complete RAG or tool-metrics
suite. Its current `PASS` status means the answer is non-empty; it also records
tool calls and whether an expected source string appeared in tool output. It
does not score semantic correctness, faithfulness, retrieval precision/recall,
argument quality, plan adherence, or step efficiency. The separate
`datasets/agent_evaluation/tool_cases.json` contains tool-routing examples but
is not consumed by this runner.

For a fuller evaluation, maintain gold facts/passages and per-question
requirements, then score:

- answer correctness and coverage;
- retrieval hit/precision/recall and answer faithfulness;
- expected tool selection and argument correctness;
- tool execution success;
- task checklist completion and format constraints;
- unnecessary/repeated calls and latency.

The trace supports tool-call scoring. The agent does not expose a separate
explicit plan trace, so plan adherence must be measured against the prompt's
requested steps and the observed calls/results.

## 8. Troubleshooting

### Chat or embedding returns 401

Verify the endpoint and key belong to the same resource, deployment names are
correct, and the key is active. Check for an inherited stale environment key;
the application does not print the key, and you should not print it for
debugging. Restart the API after fixing the environment.

### Chroma reports a dimension mismatch

For example, “collection expecting embedding with dimension of 768, got 3072”
means the collection was created using another embedding dimension. Configure a
new `CHROMA_PERSIST_DIR` and `CHROMA_COLLECTION`, then re-ingest.

### The API returns HTTP 500

Inspect the JSON `detail` when available and
`data/ingestion_logs/agent_evaluation.log`. A plain 500 may also indicate an
API response-schema validation error. Check that the server uses the updated
code and restart it after changes.

### No relevant company answer

Confirm ingestion completed without errors, the expected source file is under
`RAW_DATA_DIR`, and the API uses the same Chroma path, collection, and embedding
model as ingestion. The health endpoint alone does not test RAG or credentials.

## 9. Data and operational notes

- Wikipedia and Open-Meteo tools require network access.
- Azure/OpenAI embeddings send document text to that configured service.
- The weather tool chooses the first geocoding result for ambiguous city names.
- Ingestion identifies replacement documents by source filename; use unique
  filenames for distinct documents.
- Logs and evaluation reports can contain user questions and retrieved
  passages. Protect them as appropriate for your data.
