"""Tests for Feature 4: 2-5 paper evidence table comparison with custom columns and caching."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from config import AppConfig
from errors import AppError
from features.comparator import DEFAULT_COLUMNS, build_comparison_cache_key, retrieve_for_column, run_comparison
from ingestion.models import ChunkRecord, PageRecord, PaperRecord
from llm import GroqClient
from retrieval import HybridRetriever


def _fake_embed(texts: list[str]) -> list[list[float]]:
    return [[1.0 if "method" in t.lower() else 0.3, 0.5, 0.2, 0.1] for t in texts]


def _make_paper(pid: str, fname: str, sha: str, text_p1: str, text_p2: str) -> PaperRecord:
    p = PaperRecord(pid, fname, sha, f"data/uploads/{fname}", fname, "Authors", 2)
    p.pages = {1: PageRecord(pid, 1, "1", text_p1, text_p1), 2: PageRecord(pid, 2, "2", text_p2, text_p2)}
    p.chunks = {
        f"{pid}:p1:intro:0": ChunkRecord(pid, f"{pid}:p1:intro:0", fname, "1. Problem", 1, 1, text_p1),
        f"{pid}:p2:results:1": ChunkRecord(pid, f"{pid}:p2:results:1", fname, "2. Results", 2, 2, text_p2),
    }
    return p


def test_comparison_validates_2_to_5_papers(tmp_path: Path) -> None:
    cfg = AppConfig(groq_api_key="gsk_test_1234567890", data_dir=tmp_path, uploads_dir=tmp_path / "u", chroma_dir=tmp_path / "c", cache_dir=tmp_path / "ca")
    ret = HybridRetriever(tmp_path / "c", embed_fn=_fake_embed, collection_name="cmp_val")
    llm = GroqClient(cfg)
    p1 = _make_paper("p1", "a.pdf", "a" * 64, "A1", "A2")

    with pytest.raises(AppError) as exc1:
        run_comparison([p1], DEFAULT_COLUMNS, ret, llm, cfg)
    assert exc1.value.code == "invalid_paper_count"

    six = [_make_paper(f"p{i}", f"{i}.pdf", str(i) * 64, "x", "y") for i in range(6)]
    with pytest.raises(AppError) as exc6:
        run_comparison(six, DEFAULT_COLUMNS, ret, llm, cfg)
    assert exc6.value.code == "invalid_paper_count"


def test_comparison_custom_columns_conflict_not_found_and_cache(tmp_path: Path) -> None:
    cfg = AppConfig(
        groq_api_key="gsk_test_1234567890",
        section_pace_seconds=0.0,
        data_dir=tmp_path,
        uploads_dir=tmp_path / "u",
        chroma_dir=tmp_path / "c",
        cache_dir=tmp_path / "ca",
    )
    ret = HybridRetriever(tmp_path / "c", embed_fn=_fake_embed, collection_name="cmp_full")
    p1 = _make_paper("p1", "alpha.pdf", "a" * 64, "Problem: slow attention.", "Results: 41.0 and 41.8 BLEU.")
    p2 = _make_paper("p2", "beta.pdf", "b" * 64, "Problem: static memory.", "Results: 44.5 EM on NQ.")
    ret.index_paper(p1)
    ret.index_paper(p2)

    calls = {"n": 0}

    class _Completions:
        def create(self, **kwargs):
            calls["n"] += 1
            user_msg = kwargs["messages"][1]["content"]
            if "alpha.pdf" in user_msg:
                payload = {
                    "cells": {
                        "Problem": {"value": "Slow attention [alpha.pdf, p. 1]", "cited_pages": [1], "conflict": False},
                        "Results": {"value": "41.0 vs 41.8 BLEU [alpha.pdf, p. 2]", "cited_pages": [2], "conflict": True},
                        "CO2 Emissions": {"value": "Not found", "cited_pages": [], "conflict": False},
                    }
                }
            else:
                payload = {
                    "cells": {
                        "Problem": {"value": "Static memory [beta.pdf, p. 1]", "cited_pages": [1], "conflict": False},
                        "Results": {"value": "44.5 EM [beta.pdf, p. 2]", "cited_pages": [2], "conflict": False},
                        "CO2 Emissions": {"value": "Not found", "cited_pages": [], "conflict": False},
                    }
                }
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))])

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=_Completions()))
    llm = GroqClient(cfg, client_factory=lambda _: fake_client)

    cols = ["Problem", "Results", "CO2 Emissions"]
    res1 = run_comparison([p1, p2], cols, ret, llm, cfg, use_cache=True)
    assert calls["n"] == 2
    assert res1.from_cache is False
    assert res1.cells["alpha.pdf"]["Results"].conflict is True
    assert res1.cells["alpha.pdf"]["Results"].check_status == "automatically checked"
    assert res1.cells["alpha.pdf"]["CO2 Emissions"].value == "Not found"
    assert len(res1.cells["alpha.pdf"]["Results"].supporting_passages) > 0

    # Cache hit on same hashes + columns + model + prompt_version
    res2 = run_comparison([p1, p2], cols, ret, llm, cfg, use_cache=True)
    assert res2.from_cache is True
    assert calls["n"] == 2

    # Different columns -> cache miss
    k1 = build_comparison_cache_key([p1, p2], cols, cfg.main_model, "v1.1")
    k2 = build_comparison_cache_key([p1, p2], cols + ["Extra"], cfg.main_model, "v1.1")
    assert k1 != k2


def test_results_section_retrieval_includes_both_41_8_and_41_0_with_conflict(tmp_path: Path) -> None:
    cfg = AppConfig(
        groq_api_key="gsk_test_1234567890",
        section_pace_seconds=0.0,
        data_dir=tmp_path,
        uploads_dir=tmp_path / "u",
        chroma_dir=tmp_path / "c",
        cache_dir=tmp_path / "ca",
    )
    ret = HybridRetriever(tmp_path / "c", embed_fn=_fake_embed, collection_name="cmp_conflict_41")

    p1 = PaperRecord("att", "attention_2017.pdf", "c" * 64, "u/att.pdf", "Attention", "Vaswani", 8)
    p1.pages = {
        1: PageRecord("att", 1, "1", "Abstract", "Abstract"),
        8: PageRecord("att", 8, "8", "Results", "Results"),
    }
    p1.chunks = {
        "att:p1:abstract:0": ChunkRecord("att", "att:p1:abstract:0", "attention_2017.pdf", "Abstract", 1, 1, "On WMT 2014 English-to-French, our model establishes 41.8 BLEU."),
        "att:p8:table2:1": ChunkRecord("att", "att:p8:table2:1", "attention_2017.pdf", "Table 2", 8, 8, "[Table on p. 8]\nTransformer (big) | 28.4 | 41.8"),
        "att:p8:results:2": ChunkRecord("att", "att:p8:results:2", "attention_2017.pdf", "6.1 Machine Translation", 8, 8, "On WMT 2014 English-to-French, our big model achieves a BLEU score of 41.0."),
    }
    p2 = _make_paper("p2", "other.pdf", "d" * 64, "Problem: x", "Results: 10.0")
    ret.index_paper(p1)
    ret.index_paper(p2)

    hits = retrieve_for_column(p1, "Results", ret, max_tokens=1400)
    combined_text = "\n".join(h.text for h in hits)
    assert "41.8" in combined_text
    assert "41.0" in combined_text

    class _Completions:
        def create(self, **kwargs):
            user_msg = kwargs["messages"][1]["content"]
            if "attention_2017.pdf" in user_msg:
                payload = {"cells": {"Results": {"value": "41.8 BLEU (Table 2/Abstract) [attention_2017.pdf, p. 1, p. 8] vs 41.0 BLEU (Section 6.1) [attention_2017.pdf, p. 8]", "cited_pages": [1, 8], "conflict": True}}}
            else:
                payload = {"cells": {"Results": {"value": "10.0 [other.pdf, p. 2]", "cited_pages": [2], "conflict": False}}}
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))])

    llm = GroqClient(cfg, client_factory=lambda _: SimpleNamespace(chat=SimpleNamespace(completions=_Completions())))
    res = run_comparison([p1, p2], ["Results"], ret, llm, cfg, use_cache=False)
    cell = res.cells["attention_2017.pdf"]["Results"]
    assert cell.conflict is True
    assert "41.8" in cell.value and "41.0" in cell.value


def test_limitation_judge_rejects_advantage_while_preserving_future_work(tmp_path: Path) -> None:
    cfg = AppConfig(
        groq_api_key="gsk_test_1234567890",
        section_pace_seconds=0.0,
        data_dir=tmp_path,
        uploads_dir=tmp_path / "u",
        chroma_dir=tmp_path / "c",
        cache_dir=tmp_path / "ca",
    )
    ret = HybridRetriever(tmp_path / "c", embed_fn=_fake_embed, collection_name="cmp_judge")
    adv_txt = "Unlike prior methods, our approach does not require external supervision. Future work: joint pre-training."
    p1 = _make_paper("p1", "method_a.pdf", "e" * 64, adv_txt, "Results: SOTA.")
    p2 = _make_paper("p2", "other.pdf", "f" * 64, "No limitations.", "Results: 10.0")
    ret.index_paper(p1)
    ret.index_paper(p2)

    class _Completions:
        def create(self, **kwargs):
            sys_msg = kwargs["messages"][0]["content"]
            user_msg = kwargs["messages"][1]["content"]
            if "strict scientific verification judge" in sys_msg:
                return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="contradicted"))])
            if "method_a.pdf" in user_msg:
                payload = {
                    "cells": {
                        "Limitations": {
                            "value": "Lacks supervision signals [method_a.pdf, p. 1]",
                            "cited_pages": [1],
                            "source_quote": adv_txt,
                            "future_work": "Joint pre-training [method_a.pdf, p. 1]",
                            "conflict": False,
                        }
                    }
                }
            else:
                payload = {
                    "cells": {
                        "Limitations": {
                            "value": "Not explicitly stated",
                            "cited_pages": [],
                            "source_quote": "",
                            "future_work": "",
                            "conflict": False,
                        }
                    }
                }
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))])

    llm = GroqClient(cfg, client_factory=lambda _: SimpleNamespace(chat=SimpleNamespace(completions=_Completions())))
    res = run_comparison([p1, p2], ["Limitations"], ret, llm, cfg, use_cache=False)
    lim_cell = res.cells["method_a.pdf"]["Limitations"]
    assert lim_cell.limitation_judge == "contradicted"
    assert lim_cell.value == "Not explicitly stated"
    assert lim_cell.future_work == "Joint pre-training [method_a.pdf, p. 1]"


def test_general_conflict_check_flags_multi_value_metric_as_possible_conflict(tmp_path: Path) -> None:
    cfg = AppConfig(
        groq_api_key="gsk_test_1234567890",
        section_pace_seconds=0.0,
        data_dir=tmp_path,
        uploads_dir=tmp_path / "u",
        chroma_dir=tmp_path / "c",
        cache_dir=tmp_path / "ca",
    )
    ret = HybridRetriever(tmp_path / "c", embed_fn=_fake_embed, collection_name="cmp_det_conf")
    p1 = PaperRecord("att", "paper_x.pdf", "g" * 64, "u/x.pdf", "Paper X", "Authors", 8)
    p1.pages = {
        1: PageRecord("att", 1, "1", "Our model establishes 41.8 BLEU.", "Our model establishes 41.8 BLEU."),
        8: PageRecord("att", 8, "8", "In Section 6, our model achieves a BLEU score of 41.0.", "In Section 6, our model achieves a BLEU score of 41.0."),
    }
    p1.chunks = {
        "att:p1:abs:0": ChunkRecord("att", "att:p1:abs:0", "paper_x.pdf", "Abstract", 1, 1, p1.pages[1].cleaned_text),
        "att:p8:res:1": ChunkRecord("att", "att:p8:res:1", "paper_x.pdf", "Results", 8, 8, p1.pages[8].cleaned_text),
    }
    p2 = _make_paper("p2", "other.pdf", "h" * 64, "Problem", "Results: 10.0")
    ret.index_paper(p1)
    ret.index_paper(p2)

    class _Completions:
        def create(self, **kwargs):
            user_msg = kwargs["messages"][1]["content"]
            if "paper_x.pdf" in user_msg:
                payload = {"cells": {"Results": {"value": "41.8 BLEU [paper_x.pdf, p. 1]", "cited_pages": [1], "source_quote": "41.8", "conflict": False}}}
            else:
                payload = {"cells": {"Results": {"value": "10.0 [other.pdf, p. 2]", "cited_pages": [2], "source_quote": "10.0", "conflict": False}}}
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))])

    llm = GroqClient(cfg, client_factory=lambda _: SimpleNamespace(chat=SimpleNamespace(completions=_Completions())))
    res = run_comparison([p1, p2], ["Results"], ret, llm, cfg, use_cache=False)
    cell = res.cells["paper_x.pdf"]["Results"]
    # Heuristic note is kept separate without forcing the model-reported conflict flag
    assert cell.conflict is False
    assert "possible conflicts, may be incomplete" in cell.conflict_note
