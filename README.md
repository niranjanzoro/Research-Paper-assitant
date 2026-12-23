# Research Paper Assistant

The active application lives in [`research_assistant/`](research_assistant/README.md) — a Streamlit research paper assistant powered by the official Groq Python SDK, PyMuPDF, `sentence-transformers` (`BAAI/bge-small-en-v1.5`), ChromaDB, and BM25 hybrid retrieval.

> **Legacy note:** [`paper_analyzer/`](paper_analyzer/) is preserved untouched as the legacy version.

## Features (`research_assistant/`)
1. **PDF Ingestion & Security:** Page-numbered PyMuPDF extraction with table extraction (`find_tables`), header/footer filtering, magic-byte/encryption/size (`25 MB`)/page (`40 pages`) validation, and `<document_data>` delimiter neutralization.
2. **Structured Summary:** Section-by-section summarization (`openai/gpt-oss-20b`) combined into Problem, Method, Data, Results, and Limitations (`openai/gpt-oss-120b`) with page citations and SHA-256 + model + prompt caching.
3. **Grounded Q&A (RAG):** Hybrid ChromaDB + BM25 Reciprocal Rank Fusion retrieval, streaming answers with `[filename, p. X]` citations, supporting passages, and automated number/label verification.
4. **Side-by-Side Comparison (2–5 Papers):** Evidence table with default and custom columns, per-paper retrieval, conflict detection, and supporting passages.
5. **Literature Review & Research Gaps:** Thematic synthesis built from the checked evidence table and retrieved passages, with scoped research gap suggestions.
6. **Related Paper Search (arXiv):** Official arXiv API search with 3-second rate-limit compliance, local caching, and LLM-suggested editable queries.
7. **Export:** Markdown, BibTeX (with arXiv metadata lookup and missing-field warnings), and UTF-8 CSV with formula-injection protection.

## Setup & Run

```bash
cd research_assistant
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Add your GROQ_API_KEY to research_assistant/.env
streamlit run app.py
```

## Run Tests

```bash
cd research_assistant
python -m pytest -q
```

See [`research_assistant/README.md`](research_assistant/README.md) for full details and known limitations.
