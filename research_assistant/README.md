# Research Paper Assistant

A clean, Groq-powered Research Paper Assistant built with Python 3.11+, Streamlit, PyMuPDF, sentence-transformers, and ChromaDB.

## Setup

```bash
cd research_assistant
python -m pip install -r requirements.txt
cp .env.example .env
# Edit .env and set GROQ_API_KEY
```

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
