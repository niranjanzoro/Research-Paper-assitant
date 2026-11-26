# Research Paper Analyzer

A reliable, evidence-grounded Research Paper Analyzer built with Python 3.11+, Streamlit, PyMuPDF, Pydantic v2, SQLite, and OpenAI-compatible free-tier LLM APIs.

Every factual claim resolves to a verified physical-page source quote or is explicitly labeled as `unsupported`, `not_stated`, `assessment`, or `AI-inferred`.

## Architecture

```
  PDF Upload / arXiv URL
           │
           ▼
    ┌──────────────┐     ┌──────────────────┐
    │ security.py  │────▶│    ingest.py     │  (PyMuPDF blocks, margin-only
    │ (SSRF, magic │     │  + registry.py   │   header/footer removal, refs
    │  bytes, scan)│     │ (SourceRegistry) │   preserved separately, warnings)
    └──────────────┘     └────────┬─────────┘
                                  │
                                  ▼
    ┌──────────────┐     ┌──────────────────┐     ┌──────────────────┐
    │  llm_gate.py │◀───▶│  llm_client.py   │◀───▶│   budget.py      │
    │ (Semaphore=2 │     │ (retries, repair │     │ (SQLite BEGIN    │
    │  slot-free   │     │  fallback, redact│     │  IMMEDIATE txns) │
    │  backoff)    │     └────────┬─────────┘     └──────────────────┘
    └──────────────┘              │
                                  ▼
    ┌──────────────┐     ┌──────────────────┐     ┌──────────────────┐
    │   cache.py   │◀───▶│   pipeline.py    │────▶│    verify.py     │
    │ (upstream    │     │ (Map->Reduce->   │     │ (5 statuses +    │
    │  cascade)    │     │  Analyses)       │     │  ambiguity flag) │
    └──────────────┘     └────────┬─────────┘     └──────────────────┘
                                  │
           ┌──────────────────────┼──────────────────────┐
           ▼                      ▼                      ▼
    ┌──────────────┐     ┌──────────────────┐     ┌──────────────────┐
    │    qa.py     │     │   reports.py     │     │     app.py       │
    │ (BM25 + Q&A) │     │ (MD/JSON/PDF/    │     │ (Streamlit UI)   │
    │              │     │  DOCX exports)   │     │                  │
    └──────────────┘     └──────────────────┘     └──────────────────┘
```

## Setup & Installation

```bash
python -m pip install -r requirements.txt
cp .env.example .env
# Edit .env and add your API key (Gemini, Groq, or OpenRouter)
```

Run the Streamlit app:
```bash
python -m streamlit run paper_analyzer/app.py
```

Run offline tests (all LLM calls mocked, zero network):
```bash
python -m pytest -q
```

Run offline evaluation & threshold/regression gates:
```bash
python -m paper_analyzer.evaluation.run_eval --mode stored
```

## Provider Switching (Free-Tier Presets)

Configure `PRIMARY_*` (and optional `FALLBACK_*`) in `.env`. The app **never** switches to an unconfigured provider.

- **Gemini (OpenAI-compatible endpoint)**:
  - `PRIMARY_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/`
  - `PRIMARY_MODEL=gemini-2.0-flash`
- **Groq**:
  - `PRIMARY_BASE_URL=https://api.groq.com/openai/v1`
  - `PRIMARY_MODEL=llama-3.3-70b-versatile`
- **OpenRouter (free models)**:
  - `PRIMARY_BASE_URL=https://openrouter.ai/api/v1`
  - `PRIMARY_MODEL=meta-llama/llama-3.3-70b-instruct:free`

## Storage Locations & Data Retention

All runtime data is stored under `DATA_DIR` (default `data/`, gitignored):
- `data/uploads/`: UUID-named validated PDFs.
- `data/cache/`: Disk cache JSON files + `cache_index.db` (7-day TTL, 500 MB cap, oldest-first eviction).
- `data/reports/`: Generated report files.
- `data/tmp/`: Temporary files (cleaned after `RETENTION_TMP_TTL_SECONDS`, default 1 hour).
- `data/app.db`: SQLite database for documents, projects, jobs, chunks, results, metadata edits, and budget ledger.

Deleting a paper removes its PDF, DB rows, registry entry, cached analyses (via dependency cascade), and related reports.

## Local vs. Hosted Deployment

- **Default (`DEPLOYMENT_MODE=local`)**: Single-user local mode. **NOT production-ready for public multi-user hosting.**
- **Hosted (`DEPLOYMENT_MODE=hosted`)**: Requires HTTPS termination, real upstream authentication (OIDC or reverse-proxy header), per-user storage/DB isolation, shared rate limiting, secrets management, encrypted backups, log hygiene, and malware scanning. A Streamlit session UUID is **not** an authentication boundary.

## Rate-Limit Tips

- Keep `LLM_MAX_CONCURRENCY=2` on free tiers to avoid 429 bursts.
- Use `BUDGET_MAX_REQUESTS_PER_JOB` and `BUDGET_MAX_REQUESTS_PER_DAY` to cap spend; jobs pause safely (`paused_budget`) and can be resumed later.
- Retry backoffs release the concurrency slot so other chunks/sessions are not starved.

## Security Notes

- PDFs are checked for `%PDF-` magic bytes, encryption, size (`25 MB`), and page count (`40` pages). Embedded scripts/attachments are never executed.
- arXiv URLs enforce `https`, allowed hosts (`arxiv.org`, `export.arxiv.org`), strict ID regexes, DNS resolution blocking private/loopback/link-local IPs, and manual redirect validation (max 3 hops).
- Extracted text is wrapped in `<document_data>` with delimiter neutralization and prompt-injection pattern scanning.
- API keys are redacted from logs, exceptions, and UI messages.

## Known Limitations

- **Tables & Figures**: Complex multi-span tables and visual diagrams may only be partially extracted; flagged with `incomplete_extraction` warnings.
- **Equations**: Garbled math glyphs are flagged and never interpreted beyond noting poor extraction.
- **Multi-column Layouts**: Reading order heuristics may misorder dense multi-column pages; flagged with `multicolumn_risk`.
- **Evaluation Thresholds**: `paper_analyzer/evaluation/thresholds.json` is calibrated on a small synthetic dataset and is not generalizable across all academic domains.
