"""Streamlit entrypoint for Research Paper Assistant."""

from __future__ import annotations

import streamlit as st

from config import load_config
from errors import AppError
from features import (
    DEFAULT_COLUMNS,
    export_bibtex_with_warnings,
    export_comparison_csv,
    export_markdown,
    run_comparison,
    search_arxiv,
    stream_lit_review,
    stream_rag_answer,
    stream_structured_summary,
    suggest_arxiv_query,
    verify_cited_pages,
)
from ingestion import extract_pdf_bytes
from llm import GroqClient
from retrieval import HybridRetriever
from ui import (
    inject_glass_theme,
    render_comparison_table,
    render_error,
    render_extracted_paper_view,
    render_hero_header,
    render_sidebar,
    render_supporting_passages,
)


def main() -> None:
    st.set_page_config(page_title="Research Paper Assistant", layout="wide")
    inject_glass_theme()

    config = load_config()
    config.ensure_directories()

    if "papers" not in st.session_state:
        st.session_state["papers"] = {}
    if "summaries" not in st.session_state:
        st.session_state["summaries"] = {}
    if "qa_history" not in st.session_state:
        st.session_state["qa_history"] = []
    if "retriever" not in st.session_state:
        st.session_state["retriever"] = HybridRetriever(
            chroma_dir=config.chroma_dir,
            embedding_model_name=config.embedding_model_name,
        )

    papers = st.session_state["papers"]
    retriever: HybridRetriever = st.session_state["retriever"]
    llm = GroqClient(config)

    def _on_remove(pid: str) -> None:
        retriever.remove_paper(pid)
        st.session_state["summaries"].pop(pid, None)

    render_sidebar(
        papers=papers,
        has_api_key=config.has_api_key,
        main_model=config.main_model,
        fast_model=config.fast_model,
        on_remove_paper=_on_remove,
    )

    render_hero_header()

    uploaded_files = st.file_uploader(
        "Upload one or more PDF papers",
        type=["pdf"],
        accept_multiple_files=True,
    )

    if uploaded_files and st.button("Extract & Index PDFs", type="primary"):
        notices: list[str] = []
        for uf in uploaded_files:
            try:
                raw_bytes = uf.getvalue()
                paper = extract_pdf_bytes(
                    raw_bytes=raw_bytes,
                    filename=uf.name,
                    uploads_dir=config.uploads_dir,
                    max_size_mb=config.max_pdf_size_mb,
                    max_pages=config.max_pdf_pages,
                    margin_ratio=config.header_footer_margin_ratio,
                    repeat_threshold=config.header_footer_repeat_threshold,
                    chunk_token_target=config.chunk_token_target,
                    chunk_overlap_ratio=config.chunk_overlap_ratio,
                    embedding_model_name=config.embedding_model_name,
                )
                papers[paper.paper_id] = paper
                n_indexed = retriever.index_paper(paper)
                notices.append(
                    f"Extracted & indexed `{paper.filename}` "
                    f"({paper.num_pages} pages, {n_indexed} chunks)."
                )
            except AppError as err:
                render_error(err)
        if notices:
            st.session_state["upload_notices"] = notices
            st.rerun()

    for msg in st.session_state.pop("upload_notices", []):
        st.success(msg)

    if not papers:
        st.info("Upload one or more PDF files above and click **Extract & Index PDFs** to begin.")
        return

    paper_list = list(papers.values())
    selected_id = st.selectbox(
        "Active Paper",
        options=[p.paper_id for p in paper_list],
        format_func=lambda pid: f"{papers[pid].filename} ({papers[pid].num_pages} pages)",
    )
    active_paper = papers[selected_id]

    tab_summary, tab_qa, tab_compare, tab_lit, tab_arxiv, tab_export, tab_text = st.tabs([
        "Structured Summary",
        "Ask the Paper (Q&A)",
        "Compare Papers (2–5)",
        "Literature Review & Gaps",
        "Related Papers (arXiv)",
        "Export",
        "Extracted Text",
    ])

    with tab_summary:
        col_a, col_b = st.columns([3, 1])
        with col_a:
            gen_clicked = st.button("Generate Structured Summary", type="primary", key=f"sum_{selected_id}")
        with col_b:
            bypass_cache = st.checkbox("Regenerate (ignore cache)", value=False, key=f"nocache_{selected_id}")

        if gen_clicked:
            from features.summarizer import normalize_markdown_headings
            prog = st.progress(0.0, text="Preparing summary...")
            try:
                stream_it, cached_res = stream_structured_summary(
                    paper=active_paper,
                    llm=llm,
                    config=config,
                    use_cache=not bypass_cache,
                    progress_cb=lambda i, total: prog.progress(
                        min(0.9, i / max(1, total) * 0.9),
                        text=f"Summarizing section batch {i}/{total}...",
                    ),
                )
                if cached_res is not None:
                    prog.empty()
                    st.info("Loaded from SHA-256 file cache.")
                    clean_md = normalize_markdown_headings(cached_res.summary_markdown)
                    st.session_state["summaries"][selected_id] = clean_md
                    st.markdown(clean_md)
                else:
                    prog.progress(0.95, text="Combining section notes into final structured summary...")
                    full_md = normalize_markdown_headings(st.write_stream(stream_it))
                    prog.empty()
                    st.session_state["summaries"][selected_id] = full_md
                    st.rerun()
            except AppError as err:
                prog.empty()
                render_error(err)
        elif selected_id in st.session_state["summaries"]:
            st.markdown(st.session_state["summaries"][selected_id])
        else:
            st.info("Click **Generate Structured Summary** to summarize Problem, Method, Data, Results, and Limitations with page citations.")

    with tab_qa:
        scope = st.radio(
            "Search Scope",
            ["Active Paper Only", "All Uploaded Papers"],
            horizontal=True,
        )
        question = st.text_input("Ask a question about the uploaded paper(s)", key="qa_input")
        if st.button("Ask", type="primary", key="qa_ask_btn") and question.strip():
            target_pid = selected_id if scope == "Active Paper Only" else None
            try:
                stream_it, passages = stream_rag_answer(
                    question=question.strip(),
                    retriever=retriever,
                    llm=llm,
                    config=config,
                    history=st.session_state["qa_history"],
                    paper_id=target_pid,
                )
                answer_text = st.write_stream(stream_it)
                check = verify_cited_pages(answer_text, passages, papers=paper_list)
                render_supporting_passages(passages, check)
                st.session_state["qa_history"].append({"role": "user", "content": question.strip()})
                st.session_state["qa_history"].append({"role": "assistant", "content": answer_text})
            except AppError as err:
                render_error(err)

    with tab_compare:
        if len(paper_list) < 2:
            st.info("Upload at least 2 papers to build a side-by-side evidence table.")
        else:
            compare_ids = st.multiselect(
                "Select 2 to 5 papers to compare",
                options=[p.paper_id for p in paper_list],
                default=[p.paper_id for p in paper_list[:2]],
                format_func=lambda pid: papers[pid].filename,
                max_selections=config.max_papers_per_compare,
            )
            custom_cols_raw = st.text_input(
                "Custom columns (comma-separated, appended to defaults)",
                placeholder="e.g. Training Cost, Hyperparameters",
            )
            extra_cols = [c.strip() for c in custom_cols_raw.split(",") if c.strip()]
            all_cols = list(dict.fromkeys(DEFAULT_COLUMNS + extra_cols))
            st.caption(f"Columns: {', '.join(all_cols)}")

            bypass_cmp_cache = st.checkbox("Regenerate comparison (ignore cache)", value=False)
            if st.button("Build Evidence Table", type="primary") and len(compare_ids) >= 2:
                try:
                    selected_papers = [papers[pid] for pid in compare_ids]
                    comp = run_comparison(
                        papers=selected_papers,
                        columns=all_cols,
                        retriever=retriever,
                        llm=llm,
                        config=config,
                        use_cache=not bypass_cmp_cache,
                    )
                    st.session_state["comparison_result"] = comp
                except AppError as err:
                    render_error(err)

            if "comparison_result" in st.session_state:
                render_comparison_table(st.session_state["comparison_result"])

    with tab_lit:
        if len(paper_list) < 2:
            st.info("Upload at least 2 papers to generate a thematic literature review and scoped research gaps.")
        else:
            lit_ids = st.multiselect(
                "Select 2 to 5 papers for Literature Review",
                options=[p.paper_id for p in paper_list],
                default=[p.paper_id for p in paper_list[:2]],
                format_func=lambda pid: papers[pid].filename,
                max_selections=config.max_papers_per_compare,
                key="lit_select",
            )
            bypass_lit_cache = st.checkbox("Regenerate literature review (ignore cache)", value=False)
            if st.button("Generate Literature Review & Gaps", type="primary") and len(lit_ids) >= 2:
                prog_lit = st.progress(0.0, text="Starting literature review...")
                try:
                    sel_papers = [papers[pid] for pid in lit_ids]
                    existing_cmp = st.session_state.get("comparison_result")
                    if existing_cmp and existing_cmp.paper_ids != [p.paper_id for p in sel_papers]:
                        existing_cmp = None
                    s_it, cached_lit, rev_passages = stream_lit_review(
                        papers=sel_papers,
                        retriever=retriever,
                        llm=llm,
                        config=config,
                        comparison=existing_cmp,
                        use_cache=not bypass_lit_cache,
                        progress_cb=lambda msg, pct: prog_lit.progress(pct, text=msg),
                    )
                    prog_lit.empty()
                    if cached_lit is not None:
                        st.info("Loaded literature review from cache.")
                        rev_md = cached_lit.review_markdown
                        st.markdown(rev_md)
                    else:
                        rev_md = st.write_stream(s_it)
                        if llm.last_finish_reason == "length":
                            st.warning(
                                "The literature review output was cut off by the model's output token limit "
                                "(finish_reason='length'). Try regenerating or comparing fewer papers."
                            )
                        chk_lit = verify_cited_pages(rev_md, rev_passages, papers=sel_papers)
                        if chk_lit.status != "verified":
                            st.warning(
                                f"Citation check (**unverified**): {chk_lit.unverified_citations} "
                                "— automated checks can miss errors in meaning."
                            )
                        elif chk_lit.cited_pairs:
                            st.caption(
                                f"Citation check (**automatically checked**): {len(chk_lit.cited_pairs)} citations "
                                "— automated checks can miss errors in meaning."
                            )
                    st.session_state["lit_review_md"] = rev_md
                except AppError as err:
                    prog_lit.empty()
                    render_error(err)
            elif "lit_review_md" in st.session_state:
                st.markdown(st.session_state["lit_review_md"])

    with tab_arxiv:
        st.caption("Searches the official arXiv API (3s rate limit respected, cached locally). Results come strictly from arXiv.")
        if "arxiv_query_input" not in st.session_state:
            st.session_state["arxiv_query_input"] = ""

        col_q1, col_q2, col_q3 = st.columns([3, 1, 1])
        with col_q2:
            arxiv_sort = st.selectbox("Sort by", ["relevance", "newest"], index=0)
        with col_q3:
            if st.button("Suggest Query from Active Paper"):
                try:
                    st.session_state["arxiv_query_input"] = suggest_arxiv_query(active_paper, llm, config)
                    st.rerun()
                except AppError as err:
                    render_error(err)
        with col_q1:
            arxiv_q = st.text_input("arXiv keywords (supports \"quoted phrases\")", key="arxiv_query_input")

        if st.button("Search arXiv", type="primary"):
            if not arxiv_q.strip():
                st.warning("Please enter search keywords before searching arXiv.")
            else:
                try:
                    st.session_state["arxiv_results"] = search_arxiv(
                        query=arxiv_q.strip(),
                        max_results=10,
                        sort_by=arxiv_sort,
                        cache_dir=config.cache_dir,
                    )
                except AppError as err:
                    render_error(err)

        if "arxiv_results" in st.session_state:
            res_ax = st.session_state["arxiv_results"]
            st.caption(f"Exact API Query URL: `{res_ax.query_url}`")
            hits = res_ax.papers
            if not hits:
                st.info("No matching arXiv papers found for this query.")
            else:
                for item in hits:
                    authors_str = ", ".join(item.authors[:4]) + (" et al." if len(item.authors) > 4 else "")
                    with st.expander(f"{item.title} ({item.year})", expanded=False):
                        st.caption(f"Authors: {authors_str or 'Unknown'} · arXiv ID: `{item.arxiv_id}`")
                        st.write(item.abstract)
                        st.markdown(f"[Abstract]({item.abs_url}) · [PDF]({item.pdf_url})")

    with tab_export:
        st.caption("Export your summaries, Q&A, evidence table, and literature review. Missing BibTeX fields are flagged, never guessed.")
        arxiv_lookup = {}
        if "arxiv_results" in st.session_state:
            for item in st.session_state["arxiv_results"].papers:
                arxiv_lookup[item.arxiv_id] = item

        md_out = export_markdown(
            papers=paper_list,
            summaries=st.session_state.get("summaries"),
            qa_history=st.session_state.get("qa_history"),
            comparison=st.session_state.get("comparison_result"),
            lit_review_md=st.session_state.get("lit_review_md"),
        )
        bib_res = export_bibtex_with_warnings(
            paper_list,
            arxiv_lookup=arxiv_lookup,
            fetch_missing_arxiv=True,
            cache_dir=config.cache_dir,
        )
        bib_out = bib_res.bibtex
        for bw in bib_res.warnings:
            st.warning(bw)

        c_dl1, c_dl2, c_dl3 = st.columns(3)
        with c_dl1:
            st.download_button("Download Markdown (.md)", md_out, file_name="research_export.md", mime="text/markdown")
        with c_dl2:
            st.download_button("Download BibTeX (.bib)", bib_out, file_name="references.bib", mime="application/x-bibtex")
        with c_dl3:
            if "comparison_result" in st.session_state:
                csv_bytes = export_comparison_csv(st.session_state["comparison_result"])
                st.download_button("Download Evidence Table (.csv)", csv_bytes, file_name="evidence_table.csv", mime="text/csv")

        with st.expander("Preview BibTeX", expanded=False):
            st.code(bib_out, language="bibtex")
        with st.expander("Preview Markdown", expanded=False):
            st.markdown(md_out)

    with tab_text:
        render_extracted_paper_view(active_paper)


if __name__ == "__main__":
    main()
