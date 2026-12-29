# Oracle Sales and CPQ RAG Assistant

A local Retrieval-Augmented Generation (RAG) prototype for the 74-page *Integrating Oracle Sales with Oracle CPQ* guide. It retrieves relevant passages with vector and keyword search, then asks a language model to answer using those passages.

## How it works

```text
Oracle Sales and CPQ PDF
        │
        ▼
ingest.py: extract page-aware text chunks and images
        │  exact SHA-256 image deduplication
        ▼
diagram_ingest.py: use OpenAI Vision to turn selected diagrams into text
        │
        ▼
retriever.py: index chunks in ChromaDB and build a BM25 keyword index
        │  vector results + keyword results → Reciprocal Rank Fusion
        ▼
generator.py: answer from retrieved chunks with structured output
        │
        ▼
evaluate.py: run the included evaluation questions and write a report
```

## Main components

- **Ingestion:** `ingest.py` extracts text into page-aware chunks, saves images, and removes byte-identical images. It updates image links in the chunks to point to the retained file.
- **Diagram descriptions:** `diagram_ingest.py` skips small images, asks an OpenAI vision model to identify useful diagrams, and adds their descriptions as searchable text chunks. The images themselves are not embedded or sent to the answer model.
- **Hybrid retrieval:** `retriever.py` combines ChromaDB vector search with BM25 keyword search. Its tokenizer preserves underscores in Oracle names such as `ORA_MOO_REVN_RECONCILE_FROM_SO`. Reciprocal Rank Fusion (RRF) combines the two ranked lists. ChromaDB data is stored locally in `data/chroma_db/`.
- **Answer generation:** `generator.py` asks the chat model for a Pydantic-structured answer with an `is_answerable` flag and citations. After generation, it checks that each cited chunk ID and page number appear in the retrieved top-K results. It removes citations that fail those checks and returns a refusal if no citations remain. It does not check whether the quoted text appears in the chunk or independently verify every answer claim.
- **Evaluation:** `evaluate.py` runs the cases in `data/eval_dataset.json` and writes `data/eval_report.json`.
  The dataset uses `should_be_answerable` as the expected label; generated answers use `is_answerable`.

## Evaluation snapshot

The checked-in report records one run of the included 22-case dataset: 14 answerable questions and 8 unanswerable questions.

| Metric | Recorded result | How it is measured |
| :--- | :---: | :--- |
| Retrieval Hit Rate @ 5 | 92.9% | The expected page appeared in the top 5 retrieved chunks for 13 of 14 answerable questions. |
| Answer Faithfulness | 78.6% | For 11 of 14 answerable questions, the generated answer was answerable and an LLM judge marked it as supported by retrieved context. |
| Refusal Accuracy | 100.0% | All 8 unanswerable questions returned `is_answerable=false` and no citations. |

These are results from a small evaluation set, not a guarantee of performance on other questions. Faithfulness is scored by an LLM judge, not by a formal proof that every answer claim is correct. The dataset's `should_be_answerable` value is the expected label; it does not force the generator to answer. An answerable case can still receive a refusal if the retrieved chunks do not contain enough relevant information or the citation check removes its citations.

## Requirements

- Python 3.14 (matching the version in `.python-version`)
- [`uv`](https://docs.astral.sh/uv/)
- An OpenAI API key for diagram processing. `diagram_ingest.py` uses OpenAI Vision even when `USE_OLLAMA=true`.

## Quickstart

From the project root, install the locked dependencies:

```bash
uv sync
```

Create `.env` from the example file if you do not already have one. If `.env` exists, edit it instead of replacing it. Add your OpenAI API key:

```powershell
if (-not (Test-Path .env)) { Copy-Item .envExample .env }
```

Then run the pipeline in order:

```bash
uv run python src/cpq_rag_assistant/ingest.py
uv run python src/cpq_rag_assistant/diagram_ingest.py
uv run python src/cpq_rag_assistant/retriever.py
uv run python src/cpq_rag_assistant/generator.py
uv run python src/cpq_rag_assistant/evaluate.py
```

`retriever.py` builds the vector index and runs a sample retrieval query. `generator.py` runs two built-in example questions. `evaluate.py` runs the fixed evaluation dataset.

## Configuration

The default uses OpenAI embeddings (`text-embedding-3-small`) and chat/vision model `gpt-4o-mini`. You can set `OPENAI_CHAT_MODEL` in `.env` to choose another compatible OpenAI chat model.

For retrieval, answer generation, and evaluation, `USE_OLLAMA=true` selects an Ollama-compatible local endpoint. Diagram processing still requires OpenAI.

See `.envExample` for the supported variables and defaults.
