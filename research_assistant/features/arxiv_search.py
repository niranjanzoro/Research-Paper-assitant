"""Related paper search using the official arXiv API with rate-limit pacing and disk caching."""

from __future__ import annotations

import hashlib
import json
import re
import time
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import requests

from config import AppConfig
from errors import AppError, ErrorClass
from ingestion.models import PaperRecord
from llm import GroqClient, build_arxiv_query_prompts

ARXIV_API_URL = "https://export.arxiv.org/api/query"
ARXIV_MIN_INTERVAL_SECONDS = 3.0  # Official arXiv API terms: max 1 request per 3 seconds
_ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}
_LAST_REQUEST_TS: float = 0.0
_QUOTED_PHRASE_RE = re.compile(r'"([^"]+)"')
_FILLER_WORDS = {"a", "an", "the", "of", "for", "in", "on", "with", "and", "or", "to", "by"}


@dataclass
class ArxivPaper:
    """Metadata for a single paper returned by the official arXiv API."""

    arxiv_id: str
    title: str
    authors: list[str]
    year: str
    abstract: str
    abs_url: str
    pdf_url: str


@dataclass
class ArxivSearchResult:
    """arXiv API search results paired with the exact query URL sent."""

    query_url: str
    papers: list[ArxivPaper]
    from_cache: bool = False


def build_arxiv_search_query(query: str) -> str:
    """Build an arXiv API search_query requiring important terms and preserving quoted phrases."""
    clean = " ".join(query.strip().split())
    if not clean:
        return ""

    clauses: list[str] = []
    for m in _QUOTED_PHRASE_RE.finditer(clean):
        phrase = " ".join(m.group(1).strip().split())
        if phrase:
            clauses.append(f'all:"{phrase}"')

    remainder = _QUOTED_PHRASE_RE.sub(" ", clean)
    tokens = [t.strip(",.;:!?()[]{}") for t in remainder.split()]
    important = [t for t in tokens if t and t.lower() not in _FILLER_WORDS]
    if not important and tokens:
        important = [t for t in tokens if t]

    for term in important:
        clauses.append(f"all:{term}")

    return " AND ".join(clauses)


def _cache_path(cache_dir: Path, search_query: str, max_results: int, sort_by: str) -> Path:
    key = hashlib.sha256(f"{search_query}|{max_results}|{sort_by}".encode("utf-8")).hexdigest()
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / f"arxiv_{key}.json"


def _load_cached(
    cache_dir: Path,
    search_query: str,
    max_results: int,
    sort_by: str,
    ttl_seconds: int = 86400,
) -> Optional[ArxivSearchResult]:
    path = _cache_path(cache_dir, search_query, max_results, sort_by)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if time.time() - float(data.get("ts", 0)) > ttl_seconds:
            return None
        return ArxivSearchResult(
            query_url=str(data.get("query_url", "")),
            papers=[ArxivPaper(**item) for item in data.get("results", [])],
            from_cache=True,
        )
    except Exception:
        return None


def _save_cached(
    cache_dir: Path,
    search_query: str,
    max_results: int,
    sort_by: str,
    result: ArxivSearchResult,
) -> None:
    path = _cache_path(cache_dir, search_query, max_results, sort_by)
    payload = {
        "ts": time.time(),
        "query_url": result.query_url,
        "results": [asdict(r) for r in result.papers],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def parse_arxiv_atom_xml(xml_text: str) -> list[ArxivPaper]:
    """Parse Atom XML returned by export.arxiv.org/api/query into ArxivPaper records."""
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        raise AppError(
            ErrorClass.PROVIDER_ERROR,
            "arxiv_xml_error",
            f"Could not parse arXiv API response: {exc}",
        ) from exc

    results: list[ArxivPaper] = []
    for entry in root.findall("atom:entry", _ATOM_NS):
        raw_id = (entry.findtext("atom:id", default="", namespaces=_ATOM_NS) or "").strip()
        arxiv_id = raw_id.rsplit("/abs/", 1)[-1] if "/abs/" in raw_id else raw_id.rsplit("/", 1)[-1]

        title = " ".join((entry.findtext("atom:title", default="", namespaces=_ATOM_NS) or "").split())
        abstract = " ".join((entry.findtext("atom:summary", default="", namespaces=_ATOM_NS) or "").split())
        published = (entry.findtext("atom:published", default="", namespaces=_ATOM_NS) or "").strip()
        year = published[:4] if len(published) >= 4 and published[:4].isdigit() else "Unknown"

        authors = [
            " ".join((a.findtext("atom:name", default="", namespaces=_ATOM_NS) or "").split())
            for a in entry.findall("atom:author", _ATOM_NS)
        ]
        authors = [a for a in authors if a]

        abs_url = raw_id
        pdf_url = ""
        for link in entry.findall("atom:link", _ATOM_NS):
            href = (link.attrib.get("href") or "").strip()
            if link.attrib.get("title") == "pdf" and href:
                pdf_url = href
            elif link.attrib.get("rel") == "alternate" and href:
                abs_url = href
        if not pdf_url and arxiv_id:
            pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"

        if title and abs_url:
            results.append(
                ArxivPaper(
                    arxiv_id=arxiv_id,
                    title=title,
                    authors=authors,
                    year=year,
                    abstract=abstract,
                    abs_url=abs_url,
                    pdf_url=pdf_url,
                )
            )
    return results


def search_arxiv(
    query: str,
    max_results: int = 10,
    sort_by: str = "relevance",
    cache_dir: Optional[Path] = None,
    use_cache: bool = True,
    min_interval_seconds: float = ARXIV_MIN_INTERVAL_SECONDS,
    timeout: float = 15.0,
    http_get: Callable[..., Any] = requests.get,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> ArxivSearchResult:
    """Search the official arXiv API, returning ArxivSearchResult with the exact query URL."""
    global _LAST_REQUEST_TS

    search_query = build_arxiv_search_query(query)
    if not search_query:
        raise AppError(
            ErrorClass.INSUFFICIENT_SOURCE_INFORMATION,
            "empty_arxiv_query",
            "Please enter search keywords before querying arXiv.",
        )

    api_sort = "submittedDate" if sort_by in ("newest", "submittedDate") else "relevance"
    clamped_max = max(1, min(int(max_results), 25))

    if use_cache and cache_dir is not None:
        cached = _load_cached(cache_dir, search_query, clamped_max, api_sort)
        if cached is not None:
            return cached

    now = time.monotonic()
    elapsed = now - _LAST_REQUEST_TS
    if _LAST_REQUEST_TS > 0 and elapsed < min_interval_seconds:
        sleep_fn(min_interval_seconds - elapsed)

    params = {
        "search_query": search_query,
        "start": 0,
        "max_results": clamped_max,
        "sortBy": api_sort,
        "sortOrder": "descending",
    }
    prep = requests.Request("GET", ARXIV_API_URL, params=params).prepare()
    exact_url = prep.url or ARXIV_API_URL
    headers = {"User-Agent": "ResearchPaperAssistant/1.0 (https://arxiv.org/help/api)"}

    try:
        _LAST_REQUEST_TS = time.monotonic()
        resp = http_get(ARXIV_API_URL, params=params, headers=headers, timeout=timeout)
    except requests.Timeout as exc:
        raise AppError(
            ErrorClass.PROVIDER_ERROR,
            "arxiv_timeout",
            "arXiv API request timed out. Please try again in a few seconds.",
            retryable=True,
        ) from exc
    except requests.RequestException as exc:
        raise AppError(
            ErrorClass.PROVIDER_ERROR,
            "arxiv_network_error",
            f"arXiv API request failed: {exc}",
            retryable=True,
        ) from exc

    if getattr(resp, "status_code", 200) != 200:
        raise AppError(
            ErrorClass.PROVIDER_ERROR,
            f"arxiv_http_{resp.status_code}",
            f"arXiv API returned HTTP {resp.status_code}.",
            retryable=(resp.status_code in (429, 500, 502, 503, 504)),
        )

    papers = parse_arxiv_atom_xml(resp.text)
    result = ArxivSearchResult(
        query_url=getattr(resp, "url", None) or exact_url,
        papers=papers,
        from_cache=False,
    )
    if use_cache and cache_dir is not None:
        _save_cached(cache_dir, search_query, clamped_max, api_sort, result)
    return result


def fetch_arxiv_metadata_by_id(
    arxiv_id: str,
    cache_dir: Optional[Path] = None,
    use_cache: bool = True,
    min_interval_seconds: float = ARXIV_MIN_INTERVAL_SECONDS,
    timeout: float = 15.0,
    http_get: Callable[..., Any] = requests.get,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Optional[ArxivPaper]:
    """Fetch metadata for a single arXiv ID via export.arxiv.org/api/query?id_list=..."""
    global _LAST_REQUEST_TS

    clean_id = re.sub(r"v\d+$", "", arxiv_id.strip(), flags=re.IGNORECASE)
    if not clean_id:
        return None

    if use_cache and cache_dir is not None:
        cached = _load_cached(cache_dir, f"id_list:{clean_id}", 1, "id_list")
        if cached is not None and cached.papers:
            return cached.papers[0]

    now = time.monotonic()
    elapsed = now - _LAST_REQUEST_TS
    if _LAST_REQUEST_TS > 0 and elapsed < min_interval_seconds:
        sleep_fn(min_interval_seconds - elapsed)

    params = {"id_list": clean_id}
    headers = {"User-Agent": "ResearchPaperAssistant/1.0 (https://arxiv.org/help/api)"}

    try:
        _LAST_REQUEST_TS = time.monotonic()
        resp = http_get(ARXIV_API_URL, params=params, headers=headers, timeout=timeout)
    except requests.Timeout as exc:
        raise AppError(
            ErrorClass.PROVIDER_ERROR,
            "arxiv_timeout",
            f"arXiv metadata lookup timed out for {clean_id}.",
            retryable=True,
        ) from exc
    except requests.RequestException as exc:
        raise AppError(
            ErrorClass.PROVIDER_ERROR,
            "arxiv_network_error",
            f"arXiv metadata lookup failed for {clean_id}: {exc}",
            retryable=True,
        ) from exc

    if getattr(resp, "status_code", 200) != 200:
        raise AppError(
            ErrorClass.PROVIDER_ERROR,
            f"arxiv_http_{resp.status_code}",
            f"arXiv metadata lookup for {clean_id} returned HTTP {resp.status_code}.",
            retryable=(resp.status_code in (429, 500, 502, 503, 504)),
        )

    papers = parse_arxiv_atom_xml(resp.text)
    if not papers:
        return None

    if use_cache and cache_dir is not None:
        _save_cached(
            cache_dir,
            f"id_list:{clean_id}",
            1,
            "id_list",
            ArxivSearchResult(query_url=getattr(resp, "url", "") or ARXIV_API_URL, papers=papers[:1]),
        )
    return papers[0]


def suggest_arxiv_query(paper: PaperRecord, llm: GroqClient, config: AppConfig) -> str:
    """Use fast_model to suggest an editable keyword search query from an uploaded paper."""
    page1 = paper.pages[1].cleaned_text if 1 in paper.pages else ""
    sys_p, usr_p = build_arxiv_query_prompts(paper.title or paper.filename, page1)
    raw = llm.complete(
        system_prompt=sys_p,
        user_prompt=usr_p,
        model=config.fast_model,
        temperature=config.temperature_factual,
        max_tokens=400,
    )
    cleaned = " ".join(raw.strip().strip('"').strip("'").split())
    if not cleaned:
        fallback = (paper.title or paper.filename.rsplit(".", 1)[0]).replace("_", " ").strip()
        cleaned = " ".join(fallback.split()[:6])
    return cleaned
