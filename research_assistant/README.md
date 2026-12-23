# Research Paper Assistant

A Groq-powered Research Paper Assistant built with Python 3.11+, Streamlit, PyMuPDF, `sentence-transformers` (`BAAI/bge-small-en-v1.5`), ChromaDB, and BM25 hybrid retrieval.

## Setup (Fresh Virtual Environment)

1. Navigate to `research_assistant/` and create a virtual environment:

```bash
cd research_assistant
python -m venv .venv
```

2. Activate the virtual environment:
- **Windows (PowerShell):** `.\.venv\Scripts\Activate.ps1`
- **Windows (CMD):** `.venv\Scripts\activate.bat`
- **macOS / Linux:** `source .venv/bin/activate`

3. Install dependencies:

```bash
python -m pip install -r requirements.txt
```

4. Create `.env` from `.env.example` and add your `GROQ_API_KEY`:
- **Windows:** `copy .env.example .env`
- **macOS / Linux:** `cp .env.example .env`

Then open `.env` and set:
```env
GROQ_API_KEY=gsk_your_actual_key_here
```

> **Privacy Note:** Extracted paper text is sent to the Groq API (`openai/gpt-oss-120b` and `openai/gpt-oss-20b`) for summarization, Q&A, comparison, and literature review.

## Run

```bash
cd research_assistant
streamlit run app.py
```

## Test

```bash
cd research_assistant
python -m pytest -q
```

## Known Limitations
- **PDF Size & Page Limits:** Uploads are capped at **40 pages** and **25 MB** per PDF (`max_pdf_pages = 40`, `max_pdf_size_mb = 25` in `config.py`). Larger documents are rejected during validation.
- **Scanned / Image-Only PDFs:** PDFs without an extractable text layer are rejected (no built-in OCR yet).
- **Complex Tables & Multi-Column Layouts:** Borderless or dense multi-column tables may occasionally have imperfect cell alignment; flagged with extraction warnings.
- **Automated Citation & Conflict Checks:** Automated checks verify that cited pages were retrieved and that numbers/labels appear on the cited page, **but can miss errors in meaning or context**. Heuristic conflict detection may flag non-contradictory appendix or ablation numbers as *"possible conflicts, may be incomplete"*.
- **Groq Rate Limits:** On Groq's free/on-demand tier, `openai/gpt-oss-120b` has an 8,000 TPM limit; large papers are batched and paced, which increases runtime on multi-section summaries.
- **arXiv API:** Enforces a 3-second minimum delay between live requests per arXiv API terms.
