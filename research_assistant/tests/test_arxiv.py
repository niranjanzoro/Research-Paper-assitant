"""Tests for Feature 6: official arXiv API search, AND/quote query builder, sorting, pacing, and caching."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import requests

from config import AppConfig
from errors import AppError
from features import arxiv_search
from features.arxiv_search import (
    build_arxiv_search_query,
    parse_arxiv_atom_xml,
    search_arxiv,
    suggest_arxiv_query,
)
from ingestion.models import PageRecord, PaperRecord
from llm import GroqClient

_SAMPLE_ATOM = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/2106.09685v2</id>
    <published>2021-06-17T17:00:00Z</published>
    <title>LoRA: Low-Rank Adaptation of Large Language Models</title>
    <summary>We propose Low-Rank Adaptation (LoRA), freezing pretrained weights.</summary>
    <author><name>Edward J. Hu</name></author>
    <author><name>Yelong Shen</name></author>
    <link href="http://arxiv.org/abs/2106.09685v2" rel="alternate" type="text/html"/>
    <link title="pdf" href="http://arxiv.org/pdf/2106.09685v2" rel="related" type="application/pdf"/>
  </entry>
</feed>
"""

_EMPTY_ATOM = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom"></feed>
"""


def test_build_arxiv_search_query_requires_terms_and_quotes() -> None:
    q1 = build_arxiv_search_query("low rank adaptation of large language models")
    assert q1 == "all:low AND all:rank AND all:adaptation AND all:large AND all:language AND all:models"

    q2 = build_arxiv_search_query('"low rank adaptation" transformers')
    assert q2 == 'all:"low rank adaptation" AND all:transformers'


def test_parse_arxiv_atom_xml() -> None:
    papers = parse_arxiv_atom_xml(_SAMPLE_ATOM)
    assert len(papers) == 1
    p = papers[0]
    assert p.arxiv_id == "2106.09685v2"
    assert p.title == "LoRA: Low-Rank Adaptation of Large Language Models"
    assert p.authors == ["Edward J. Hu", "Yelong Shen"]
    assert p.year == "2021"
    assert "Low-Rank Adaptation" in p.abstract
    assert p.pdf_url == "http://arxiv.org/pdf/2106.09685v2"


def test_search_arxiv_caches_paces_and_returns_exact_url(tmp_path: Path) -> None:
    arxiv_search._LAST_REQUEST_TS = 0.0
    calls = {"n": 0}
    sleeps: list[float] = []

    def _fake_get(url, params=None, headers=None, timeout=15.0):
        calls["n"] += 1
        assert "ResearchPaperAssistant" in headers["User-Agent"]
        assert params["sortBy"] == "submittedDate"
        return SimpleNamespace(status_code=200, text=_SAMPLE_ATOM)

    res1 = search_arxiv(
        "low rank adaptation",
        max_results=10,
        sort_by="newest",
        cache_dir=tmp_path,
        use_cache=True,
        min_interval_seconds=3.0,
        http_get=_fake_get,
        sleep_fn=sleeps.append,
    )
    assert len(res1.papers) == 1
    assert "sortBy=submittedDate" in res1.query_url
    assert "all%3Alow+AND+all%3Arank+AND+all%3Aadaptation" in res1.query_url
    assert calls["n"] == 1

    # Second call with same query hits disk cache -> 0 extra HTTP requests
    res2 = search_arxiv(
        "low rank adaptation",
        max_results=10,
        sort_by="newest",
        cache_dir=tmp_path,
        use_cache=True,
        min_interval_seconds=3.0,
        http_get=_fake_get,
        sleep_fn=sleeps.append,
    )
    assert res2.from_cache is True
    assert calls["n"] == 1

    # New query immediately after triggers >= 3s rate-limit pacing
    search_arxiv(
        "transformer attention",
        max_results=10,
        sort_by="newest",
        cache_dir=tmp_path,
        use_cache=True,
        min_interval_seconds=3.0,
        http_get=_fake_get,
        sleep_fn=sleeps.append,
    )
    assert calls["n"] == 2
    assert len(sleeps) == 1 and sleeps[0] > 2.5


def test_search_arxiv_handles_empty_timeout_and_http_errors() -> None:
    arxiv_search._LAST_REQUEST_TS = 0.0

    with pytest.raises(AppError) as exc_empty:
        search_arxiv("   ")
    assert exc_empty.value.code == "empty_arxiv_query"

    res_empty = search_arxiv(
        "no matches xyz",
        use_cache=False,
        http_get=lambda *a, **kw: SimpleNamespace(status_code=200, text=_EMPTY_ATOM),
    )
    assert res_empty.papers == []

    def _timeout(*a, **kw):
        raise requests.Timeout("timed out")

    with pytest.raises(AppError) as exc_to:
        search_arxiv("q", use_cache=False, http_get=_timeout, sleep_fn=lambda _: None)
    assert exc_to.value.code == "arxiv_timeout"

    with pytest.raises(AppError) as exc_503:
        search_arxiv(
            "q",
            use_cache=False,
            http_get=lambda *a, **kw: SimpleNamespace(status_code=503, text=""),
            sleep_fn=lambda _: None,
        )
    assert exc_503.value.code == "arxiv_http_503"


def test_suggest_arxiv_query(tmp_path: Path) -> None:
    cfg = AppConfig(groq_api_key="gsk_test_1234567890", data_dir=tmp_path, uploads_dir=tmp_path / "u", chroma_dir=tmp_path / "c", cache_dir=tmp_path / "ca")
    paper = PaperRecord("p1", "lora.pdf", "a" * 64, "u/l.pdf", "LoRA", "Hu", 1)
    paper.pages = {1: PageRecord("p1", 1, "1", "Low-Rank Adaptation of Large Language Models", "Low-Rank Adaptation of Large Language Models")}

    fake_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=lambda **kw: SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content="low rank adaptation language models"))]
                )
            )
        )
    )
    llm = GroqClient(cfg, client_factory=lambda _: fake_client)
    q = suggest_arxiv_query(paper, llm, cfg)
    assert q == "low rank adaptation language models"
