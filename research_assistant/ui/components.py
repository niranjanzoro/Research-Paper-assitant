"""Premium Glassmorphism Streamlit UI components for Research Paper Assistant."""

from __future__ import annotations

import html
import streamlit as st

from errors import ERROR_CLASS_UI, AppError
from features.comparator import ComparisonResult
from features.qa import QACitationCheck
from ingestion.models import PaperRecord
from retrieval import RetrievedPassage

PREMIUM_GLASS_CSS = """
<style>
/* Atmospheric dark backdrop with subtle ambient glows */
.stApp {
    background:
        radial-gradient(circle at 12% 18%, rgba(99, 102, 241, 0.16), transparent 36%),
        radial-gradient(circle at 88% 14%, rgba(6, 182, 212, 0.14), transparent 34%),
        radial-gradient(circle at 50% 90%, rgba(168, 85, 247, 0.10), transparent 40%),
        linear-gradient(160deg, #070b14 0%, #0d1322 50%, #090e1a 100%);
    color: #e5e7eb;
}

/* Frosted glass sidebar */
section[data-testid="stSidebar"] {
    background: rgba(15, 23, 42, 0.62) !important;
    backdrop-filter: blur(20px) saturate(160%);
    -webkit-backdrop-filter: blur(20px) saturate(160%);
    border-right: 1px solid rgba(255, 255, 255, 0.08);
}

/* Glass card container */
.glass-card {
    background: rgba(255, 255, 255, 0.045);
    backdrop-filter: blur(18px) saturate(150%);
    -webkit-backdrop-filter: blur(18px) saturate(150%);
    border: 1px solid rgba(255, 255, 255, 0.10);
    border-radius: 16px;
    padding: 1.25rem 1.4rem;
    margin-bottom: 1rem;
    box-shadow: 0 8px 32px rgba(0, 0, 0, 0.32), inset 0 1px 0 rgba(255, 255, 255, 0.07);
}

.glass-hero {
    background: linear-gradient(135deg, rgba(99, 102, 241, 0.14), rgba(6, 182, 212, 0.08));
    backdrop-filter: blur(22px) saturate(160%);
    -webkit-backdrop-filter: blur(22px) saturate(160%);
    border: 1px solid rgba(255, 255, 255, 0.14);
    border-radius: 20px;
    padding: 1.6rem 1.8rem;
    margin-bottom: 1.25rem;
    box-shadow: 0 12px 40px rgba(0, 0, 0, 0.38), inset 0 1px 0 rgba(255, 255, 255, 0.12);
}

.glass-hero h1 {
    margin: 0 0 0.35rem 0;
    font-size: 2rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    background: linear-gradient(90deg, #f8fafc 0%, #c7d2fe 55%, #67e8f9 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.glass-hero p {
    margin: 0;
    color: #94a3b8;
    font-size: 0.96rem;
}

.glass-pill {
    display: inline-block;
    padding: 0.22rem 0.65rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 500;
    background: rgba(255, 255, 255, 0.07);
    border: 1px solid rgba(255, 255, 255, 0.12);
    color: #e2e8f0;
    margin-right: 0.4rem;
    margin-top: 0.35rem;
}

.glass-pill-ok {
    background: rgba(16, 185, 129, 0.14);
    border-color: rgba(16, 185, 129, 0.35);
    color: #6ee7b7;
}

.glass-pill-warn {
    background: rgba(245, 158, 11, 0.14);
    border-color: rgba(245, 158, 11, 0.35);
    color: #fcd34d;
}

/* File uploader & expanders */
div[data-testid="stFileUploader"] section {
    background: rgba(255, 255, 255, 0.035) !important;
    border: 1px dashed rgba(148, 163, 184, 0.35) !important;
    border-radius: 16px !important;
    backdrop-filter: blur(14px);
}

div[data-testid="stExpander"] {
    background: rgba(255, 255, 255, 0.035) !important;
    border: 1px solid rgba(255, 255, 255, 0.09) !important;
    border-radius: 14px !important;
    backdrop-filter: blur(12px);
}

/* Primary buttons */
button[kind="primary"] {
    background: linear-gradient(135deg, #6366f1 0%, #06b6d4 100%) !important;
    border: 1px solid rgba(255, 255, 255, 0.18) !important;
    border-radius: 12px !important;
    color: #ffffff !important;
    font-weight: 600 !important;
    box-shadow: 0 6px 20px rgba(99, 102, 241, 0.30) !important;
}

/* Tabs */
button[data-baseweb="tab"] {
    border-radius: 10px 10px 0 0 !important;
    color: #94a3b8 !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
    color: #f8fafc !important;
    background: rgba(255, 255, 255, 0.06) !important;
}
</style>
"""


def inject_glass_theme() -> None:
    """Inject the Premium Glassmorphism CSS theme into the Streamlit page."""
    st.markdown(PREMIUM_GLASS_CSS, unsafe_allow_html=True)


def render_hero_header() -> None:
    """Render the frosted glass hero header."""
    st.markdown(
        """
        <div class="glass-hero">
            <h1>Research Paper Assistant</h1>
            <p>Upload PDF papers to extract page-numbered text, summarize with citations, and ask grounded questions.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_error(err: AppError) -> None:
    """Display a structured AppError cleanly without leaking secrets."""
    icon, label = ERROR_CLASS_UI.get(err.error_class, ("⚠️", "Error"))
    st.error(f"{icon} **{label}** (`{err.code}`): {err.user_message}")


def render_sidebar(
    papers: dict[str, PaperRecord],
    has_api_key: bool,
    main_model: str,
    fast_model: str,
    on_remove_paper=None,
) -> None:
    """Render frosted glass sidebar with model config, privacy notice, and uploaded papers."""
    with st.sidebar:
        st.markdown("### Configuration")
        status_cls = "glass-pill-ok" if has_api_key else "glass-pill-warn"
        status_txt = "Groq Key: Configured" if has_api_key else "Groq Key: Missing (.env)"
        st.markdown(
            f"""
            <div class="glass-card">
                <div style="font-size:0.82rem;color:#94a3b8;margin-bottom:0.4rem;">Active Groq Models</div>
                <div style="font-size:0.85rem;color:#f1f5f9;"><strong>Main:</strong> <code>{html.escape(main_model)}</code></div>
                <div style="font-size:0.85rem;color:#f1f5f9;margin-bottom:0.5rem;"><strong>Fast:</strong> <code>{html.escape(fast_model)}</code></div>
                <span class="glass-pill {status_cls}">{status_txt}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption("Privacy notice: Extracted paper text is sent to the Groq API for summarization and Q&A.")
        if not has_api_key:
            st.caption("Add `GROQ_API_KEY=...` to `research_assistant/.env` (copied from `.env.example`).")

        st.markdown(f"### Uploaded Papers ({len(papers)})")
        if not papers:
            st.info("No papers uploaded yet.")
        else:
            for pid, p in list(papers.items()):
                col1, col2 = st.columns([5, 1])
                with col1:
                    st.markdown(
                        f"""
                        <div class="glass-card" style="padding:0.75rem 0.9rem;margin-bottom:0.5rem;">
                            <div style="font-weight:600;font-size:0.9rem;color:#f8fafc;">{html.escape(p.filename)}</div>
                            <span class="glass-pill">{p.num_pages} pages</span>
                            <span class="glass-pill">{len(p.chunks)} chunks</span>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                with col2:
                    if st.button("✕", key=f"del_{pid}", help=f"Remove {p.filename}"):
                        papers.pop(pid, None)
                        if on_remove_paper is not None:
                            on_remove_paper(pid)
                        st.rerun()


def render_extracted_paper_view(paper: PaperRecord) -> None:
    """Render page-numbered extracted text, chunks, and warnings in glass cards."""
    safe_title = html.escape(paper.title or paper.filename)
    safe_file = html.escape(paper.filename)
    authors_html = f'<span class="glass-pill">Authors: {html.escape(paper.authors)}</span>' if paper.authors else ""
    st.markdown(
        f"""
        <div class="glass-card">
            <h3 style="margin:0 0 0.4rem 0;color:#f8fafc;">{safe_title}</h3>
            <span class="glass-pill">File: {safe_file}</span>
            <span class="glass-pill">{paper.num_pages} pages</span>
            <span class="glass-pill">{len(paper.chunks)} chunks</span>
            {authors_html}
        </div>
        """,
        unsafe_allow_html=True,
    )

    if paper.warnings:
        with st.expander(f"Extraction Warnings ({len(paper.warnings)})", expanded=False):
            for w in paper.warnings:
                st.warning(f"[{w['code']}] {w['message']}")

    view_mode = st.radio(
        "View",
        ["Pages (with Page Numbers)", "Chunks"],
        horizontal=True,
        key=f"view_mode_{paper.paper_id}",
    )

    if view_mode == "Pages (with Page Numbers)":
        for pno, pg in sorted(paper.pages.items()):
            label = f" (Label: {pg.printed_page_label})" if pg.printed_page_label else ""
            with st.expander(f"Page {pno}{label}", expanded=(pno == 1)):
                st.text(pg.cleaned_text or "[No text on this page]")
    else:
        for ch in paper.chunks.values():
            with st.expander(f"{ch.section_name} (Page {ch.page_start})"):
                st.text(ch.text)


def render_supporting_passages(
    passages: list[RetrievedPassage],
    citation_check: QACitationCheck | None = None,
) -> None:
    """Display retrieved supporting passages and page-citation verification status."""
    if citation_check is not None:
        if citation_check.status != "verified":
            st.warning(
                f"Citation check (**unverified**): {citation_check.unverified_citations} "
                f"— cited claim/number/label was not supported in retrieved passages (pages {citation_check.retrieved_pages}). "
                "Automated checks can miss errors in meaning."
            )
        elif citation_check.cited_pages:
            st.caption(
                f"Citation check (**automatically checked**): {citation_check.cited_pairs} "
                "— automated checks can miss errors in meaning."
            )

    if passages:
        with st.expander(f"Supporting Passages ({len(passages)})", expanded=True):
            for idx, p in enumerate(passages, start=1):
                st.markdown(
                    f"**[{idx}] {html.escape(p.filename)} — Page {p.page} ({html.escape(p.section_name)})**"
                )
                st.caption(p.text)


def render_comparison_table(comp: ComparisonResult) -> None:
    """Render the 2-5 paper evidence table with Conflict/check badges and supporting passages."""
    if comp.from_cache:
        st.info("Loaded comparison from cache (file hashes + columns + model + prompt version).")

    table_rows: list[dict[str, str]] = []
    for fname in comp.filenames:
        row: dict[str, str] = {"Paper": fname}
        for col in comp.columns:
            cell = comp.cells[fname][col]
            badges = []
            if cell.conflict:
                badges.append("⚠️ Conflict")
            badges.append(cell.check_status)
            badge_str = f" [{' | '.join(badges)}]" if cell.value != "Not found" else ""
            fw_str = f" | Future work: {cell.future_work}" if cell.future_work else ""
            row[col] = f"{cell.value}{fw_str}{badge_str}"
        table_rows.append(row)

    # Render wrapped HTML table so long evidence cells never clip horizontally
    headers_html = "".join(
        f"<th style='text-align:left;padding:10px 12px;border-bottom:1px solid rgba(255,255,255,0.18);"
        f"min-width:{'140px' if col_name == 'Paper' else '200px'};"
        f"color:#e2e8f0;font-weight:600;white-space:normal;overflow-wrap:break-word;word-break:normal;'>{html.escape(col_name)}</th>"
        for col_name in (["Paper"] + list(comp.columns))
    )
    rows_html_parts: list[str] = []
    for row in table_rows:
        cells_html = "".join(
            f"<td style='padding:10px 12px;border-bottom:1px solid rgba(255,255,255,0.08);"
            f"min-width:{'140px' if col_name == 'Paper' else '200px'};"
            f"color:#cbd5e1;vertical-align:top;white-space:normal;overflow-wrap:break-word;word-break:normal;line-height:1.45;'>"
            f"{html.escape(row.get(col_name, ''))}</td>"
            for col_name in (["Paper"] + list(comp.columns))
        )
        rows_html_parts.append(f"<tr>{cells_html}</tr>")
    st.markdown(
        f"<div style='overflow-x:auto;border:1px solid rgba(255,255,255,0.12);border-radius:12px;"
        f"background:rgba(15,23,42,0.45);margin-bottom:0.5rem;'>"
        f"<table style='width:100%;border-collapse:collapse;font-size:0.88rem;'>"
        f"<thead><tr>{headers_html}</tr></thead>"
        f"<tbody>{''.join(rows_html_parts)}</tbody>"
        f"</table></div>",
        unsafe_allow_html=True,
    )
    st.caption("⚠️ Automated checks verify page retrieval and number/label presence, but can miss errors in meaning.")

    heuristic_notes = [
        (fname, col, comp.cells[fname][col].conflict_note)
        for fname in comp.filenames
        for col in comp.columns
        if comp.cells[fname][col].conflict_note and not comp.cells[fname][col].conflict
    ]
    if heuristic_notes:
        with st.expander(f"Possible Conflicts — Heuristic Check ({len(heuristic_notes)}, may be incomplete)", expanded=False):
            for fname, col, note in heuristic_notes:
                st.warning(f"**{html.escape(fname)} ({html.escape(col)}):** {html.escape(note)}")

    st.markdown("#### Supporting Passages per Cell")
    for fname in comp.filenames:
        with st.expander(f"{fname}", expanded=False):
            for col in comp.columns:
                cell = comp.cells[fname][col]
                status_tag = f"**Conflict** · {cell.check_status}" if cell.conflict else cell.check_status
                st.markdown(f"**{html.escape(col)}** ({status_tag}): {html.escape(cell.value)}")
                for sp in cell.supporting_passages:
                    st.caption(f"[{sp['filename']}, p. {sp['page']} | {sp['section']}] {sp['text'][:280]}...")
