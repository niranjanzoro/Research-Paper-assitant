"""Thin Streamlit UI for Research Paper Analyzer. Business logic lives in modules."""

from __future__ import annotations

import uuid
from pathlib import Path

import fitz
import streamlit as st

from paper_analyzer.analyses import run_comparison_analysis
from paper_analyzer.budget import BudgetManager
from paper_analyzer.cache import DiskCache
from paper_analyzer.config import load_config
from paper_analyzer.errors import ERROR_CLASS_UI, AppError, ErrorClass
from paper_analyzer.ingest import ingest_pdf
from paper_analyzer.llm_client import LLMClient
from paper_analyzer.llm_gate import LLMGate, configure_process_semaphore
from paper_analyzer.pipeline import check_job_compatibility, run_paper_pipeline
from paper_analyzer.qa import answer_question
from paper_analyzer.registry import SourceRegistry
from paper_analyzer.reports import (
    build_docx_report,
    build_json_report,
    build_markdown_report,
    build_pdf_report,
)
from paper_analyzer.retention import cleanup_abandoned_data, delete_paper
from paper_analyzer.schemas import AmbiguityFlag, ComparisonOutput, VerificationStatus
from paper_analyzer.security import fetch_arxiv_pdf, safe_storage_path, validate_pdf_bytes
from paper_analyzer.session import init_session_state
from paper_analyzer.state_store import StateStore
from paper_analyzer.verify import collect_evidence_refs, compute_coverage_report


def _render_error(err: AppError) -> None:
    icon, label = ERROR_CLASS_UI.get(err.error_class, ("⚠️", "Error"))
    st.error(f"{icon} **{label}** (`{err.code}`): {err.user_message}")


def _render_pdf_page_with_quote(pdf_path: str, physical_page: int, quote: str) -> bytes | None:
    p = Path(pdf_path)
    if not p.exists():
        return None
    doc = fitz.open(str(p))
    try:
        if physical_page < 1 or physical_page > doc.page_count:
            return None
        page = doc.load_page(physical_page - 1)
        if quote:
            rects = page.search_for(quote[:80])
            for r in rects:
                page.add_highlight_annot(r)
        pix = page.get_pixmap(dpi=150)
        return pix.tobytes("png")
    finally:
        doc.close()


def main() -> None:
    st.set_page_config(page_title="Research Paper Analyzer", layout="wide")
    init_session_state(st.session_state)

    config = load_config()
    config.ensure_directories()
    configure_process_semaphore(config.llm_max_concurrency)

    state_store = StateStore(config.db_path)
    cache = DiskCache(config.cache_dir, config.cache_ttl_seconds, config.cache_max_size_mb)
    budget = BudgetManager(
        config.db_path,
        max_requests_per_job=config.budget_max_requests_per_job,
        max_input_tokens_per_job=config.budget_max_input_tokens_per_job,
        max_output_tokens_per_job=config.budget_max_output_tokens_per_job,
        max_requests_per_day=config.budget_max_requests_per_day,
        max_repair_retry_per_job=config.budget_max_repair_retry_per_job,
    )
    gate = LLMGate()
    llm_client = LLMClient(config, budget, gate)
    cleanup_abandoned_data(config, state_store)

    if "registry" not in st.session_state:
        st.session_state["registry"] = SourceRegistry()
    registry: SourceRegistry = st.session_state["registry"]
    owner = "local"

    # --- Sidebar ---
    with st.sidebar:
        st.header("System & Budget")
        st.write(
            f"**Provider:** `{config.primary_provider.name}` / `{config.primary_provider.model}` "
            f"({'Configured' if config.primary_provider.is_configured else 'Missing API key'})"
        )
        daily = budget.get_daily_usage()
        st.metric("Daily Requests", f"{daily['requests_used']} / {config.budget_max_requests_per_day}")
        if st.session_state.get("last_job_id"):
            ju = budget.get_job_usage(st.session_state["last_job_id"])
            st.caption(
                f"Last Job Reqs: {ju['requests_used']} | "
                f"Tokens In: {ju['total_in']} | Out: {ju['total_out']}"
            )
            if st.button("Cancel Current Job"):
                state_store.request_cancel(st.session_state["last_job_id"], owner)
                st.warning("Cancellation requested. In-flight requests complete; queued requests stop.")

        if st.button("Clear All Cache"):
            cache.clear_all()
            st.success("Cache cleared.")

        if st.session_state.get("compatibility_diff"):
            st.warning("Compatibility Diff Detected:")
            st.json(st.session_state["compatibility_diff"])

    st.title("Research Paper Analyzer")

    # --- Upload / arXiv Input ---
    col_up, col_ax = st.columns(2)
    with col_up:
        uploaded_files = st.file_uploader(
            "Upload 1 to 5 PDF papers", type=["pdf"], accept_multiple_files=True
        )
    with col_ax:
        arxiv_url = st.text_input("Or paste an arXiv URL (https://arxiv.org/abs/...)")
        fetch_btn = st.button("Fetch arXiv PDF")

    def _ingest_bytes(raw_bytes: bytes, label: str) -> None:
        try:
            info = validate_pdf_bytes(raw_bytes, config.max_pdf_size_mb, config.max_pdf_pages)
            dest = safe_storage_path(config.uploads_dir, ".pdf")
            dest.write_bytes(raw_bytes)
            paper = ingest_pdf(
                dest,
                paper_id=info["paper_id"],
                sha256=info["sha256"],
                owner=owner,
                margin_ratio=config.header_footer_margin_ratio,
                repeat_threshold=config.header_footer_repeat_threshold,
                chunk_token_target=config.chunk_token_target,
                chunk_overlap_ratio=config.chunk_overlap_ratio,
            )
            registry.register_paper(paper)
            state_store.save_document(paper.paper_id, owner, paper.sha256, str(dest), paper.title)
            st.session_state["active_paper_id"] = paper.paper_id
            st.success(f"Ingested `{paper.paper_id}` ({paper.num_pages} pages) from {label}.")
        except AppError as err:
            _render_error(err)

    if uploaded_files:
        if len(uploaded_files) > config.max_papers_per_job:
            st.warning(f"Maximum {config.max_papers_per_job} papers allowed per batch.")
        for uf in uploaded_files[: config.max_papers_per_job]:
            if st.button(f"Ingest {uf.name}", key=f"ing_{uf.name}_{uf.size}"):
                _ingest_bytes(uf.read(), uf.name)

    if fetch_btn and arxiv_url:
        try:
            pdf_bytes = fetch_arxiv_pdf(arxiv_url, max_size_mb=config.max_pdf_size_mb)
            _ingest_bytes(pdf_bytes, arxiv_url)
        except AppError as err:
            _render_error(err)

    # --- Paper List ---
    papers = registry.list_papers(owner=owner)
    if not papers:
        st.info("Upload or fetch a PDF to begin.")
        return

    paper_ids = [p.paper_id for p in papers]
    selected_ids = st.multiselect(
        "Select papers (1 for single analysis, 2-5 for comparison)",
        options=paper_ids,
        default=paper_ids[:1],
    )
    active_id = selected_ids[0] if selected_ids else paper_ids[0]
    active_paper = registry.get_paper(active_id)

    c_run, c_del = st.columns(2)
    with c_run:
        beginner_toggle = st.toggle("Beginner Methodology Mode", value=False)
        if st.button("Analyze Selected Paper") and active_paper is not None:
            jid = uuid.uuid4().hex[:12]
            st.session_state["last_job_id"] = jid
            prog = st.progress(0.0, text="Starting pipeline...")
            try:
                res = run_paper_pipeline(
                    job_id=jid,
                    paper=active_paper,
                    config=config,
                    registry=registry,
                    state_store=state_store,
                    cache=cache,
                    llm_client=llm_client,
                    owner=owner,
                    methodology_mode="beginner" if beginner_toggle else "expert",
                    progress_cb=lambda stage, pct: prog.progress(pct, text=f"Stage: {stage}"),
                )
                st.session_state["analysis_results"][active_paper.paper_id] = res
                st.success(f"Analysis finished with status: {res['status']}")
            except AppError as err:
                _render_error(err)
    with c_del:
        if st.button("Delete Active Paper") and active_paper is not None:
            delete_paper(active_paper.paper_id, owner, state_store, cache, registry, config.reports_dir)
            st.session_state["analysis_results"].pop(active_paper.paper_id, None)
            st.rerun()

    res = st.session_state["analysis_results"].get(active_id, {})

    tabs = st.tabs([
        "Overview", "Metadata", "Methodology", "Quality", "Research Gaps",
        "Comparison", "Evidence", "Ask the Paper", "Extracted Text",
        "Extraction Warnings", "Reports", "Settings / Cache / Data",
    ])

    with tabs[0]:
        if "reduce" in res:
            red = res["reduce"]
            st.subheader(red.title)
            st.write(red.one_sentence_summary)
            st.markdown("**ELI5 Summary:** " + red.eli5_summary)
        else:
            st.info("Run analysis to view Overview.")

    with tabs[1]:
        if "metadata" in res:
            st.json(res["metadata"])
        else:
            st.info("Run analysis to view Metadata.")

    with tabs[2]:
        if "methodology" in res:
            st.json(res["methodology"].model_dump() if hasattr(res["methodology"], "model_dump") else res["methodology"])
        else:
            st.info("Run analysis to view Methodology.")

    with tabs[3]:
        if "quality" in res:
            q = res["quality"]
            st.warning("These ratings are AI assessments, not actual peer-review decisions.")
            st.info("Global novelty cannot be established from the supplied material alone.")
            st.json(q.model_dump() if hasattr(q, "model_dump") else q)
        else:
            st.info("Run analysis to view Quality.")

    with tabs[4]:
        if "gaps" in res:
            g = res["gaps"]
            st.json(g.model_dump() if hasattr(g, "model_dump") else g)
        else:
            st.info("Run analysis to view Research Gaps.")

    with tabs[5]:
        if len(selected_ids) >= 2 and st.button("Compare Selected Papers"):
            summaries = []
            for pid in selected_ids[:5]:
                r = st.session_state["analysis_results"].get(pid, {})
                if "reduce" in r:
                    summaries.append({"paper_id": pid, "reduce": r["reduce"].model_dump()})
            if len(summaries) >= 2:
                try:
                    comp = run_comparison_analysis(
                        summaries,
                        registry,
                        lambda s, u, c, k: llm_client.call_structured("comp", k, c, s, u),
                    )
                    st.session_state["comparison_result"] = comp
                except AppError as err:
                    _render_error(err)
        if st.session_state.get("comparison_result"):
            st.json(st.session_state["comparison_result"].model_dump())

    with tabs[6]:
        if "reduce" in res:
            refs = collect_evidence_refs(res["reduce"])
            cov = compute_coverage_report(res["reduce"])
            st.metric("Evidence Field Coverage", f"{cov['evidence_field_coverage']:.1%}")
            st.metric("Unsupported Claims", cov["unsupported_claim_count"])
            status_filter = st.multiselect(
                "Filter by Status",
                [s.value for s in VerificationStatus],
                default=[s.value for s in VerificationStatus],
            )
            amb_filter = st.multiselect(
                "Filter by Ambiguity",
                [a.value for a in AmbiguityFlag],
                default=[a.value for a in AmbiguityFlag],
            )
            filtered = [
                r for r in refs
                if (r.verification_status and r.verification_status.value in status_filter)
                and r.ambiguity.value in amb_filter
            ]
            for idx, r in enumerate(filtered):
                with st.expander(f"[{r.verification_status.value if r.verification_status else 'unverified'} | {r.ambiguity.value}] {r.paper_id} p.{r.page}: {r.quote[:60]}"):
                    st.json(r.model_dump())
                    if active_paper and st.button("Inspect Page Image", key=f"img_{idx}"):
                        img = _render_pdf_page_with_quote(active_paper.stored_path, r.page, r.quote)
                        if img:
                            st.image(img, caption=f"Physical Page {r.page}")
                        if r.verification_status == VerificationStatus.PAGE_MISMATCH and r.found_pages:
                            img2 = _render_pdf_page_with_quote(active_paper.stored_path, r.found_pages[0], r.quote)
                            if img2:
                                st.image(img2, caption=f"Found on Physical Page {r.found_pages[0]}")

    with tabs[7]:
        q_in = st.text_input("Ask a question about the paper(s)")
        if st.button("Ask") and q_in:
            try:
                ans = answer_question(
                    q_in,
                    registry,
                    lambda s, u, c, k: llm_client.call_structured("qa", k, c, s, u),
                    history=st.session_state["qa_history"],
                    paper_id=active_id,
                )
                st.session_state["qa_history"].append({"role": "user", "content": q_in})
                st.session_state["qa_history"].append({"role": "assistant", "content": ans.answer})
                st.write(ans.answer)
                st.json([c.model_dump() for c in ans.citations])
            except AppError as err:
                _render_error(err)

    with tabs[8]:
        if active_paper:
            for pno, pg in sorted(active_paper.pages.items()):
                with st.expander(f"Physical Page {pno} (Label: {pg.printed_page_label})"):
                    st.text(pg.cleaned_text)

    with tabs[9]:
        if active_paper:
            if not active_paper.warnings:
                st.success("No extraction warnings.")
            for w in active_paper.warnings:
                st.warning(f"[{w['error_class']}] {w['code']}: {w['message']}")

    with tabs[10]:
        if res:
            md_str = build_markdown_report("single-paper", res, config.primary_provider.name, config.primary_provider.model)
            json_str = build_json_report("single-paper", res, config.primary_provider.name, config.primary_provider.model)
            pdf_bytes = build_pdf_report("single-paper", res, config.primary_provider.name, config.primary_provider.model)
            docx_bytes = build_docx_report("single-paper", res, config.primary_provider.name, config.primary_provider.model)
            st.download_button("Download Markdown", md_str, file_name=f"{active_id}_report.md")
            st.download_button("Download JSON", json_str, file_name=f"{active_id}_report.json")
            st.download_button("Download PDF", pdf_bytes, file_name=f"{active_id}_report.pdf")
            st.download_button("Download DOCX", docx_bytes, file_name=f"{active_id}_report.docx")

    with tabs[11]:
        st.write(f"Data directory: `{config.data_dir}`")
        st.write(f"Deployment mode: `{config.deployment_mode}`")


if __name__ == "__main__":
    main()
