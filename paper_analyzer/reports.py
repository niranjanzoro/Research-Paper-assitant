"""Report builders in Markdown, JSON, PDF (reportlab), and DOCX (python-docx)."""

from __future__ import annotations

import io
import json
from typing import Any

from docx import Document as DocxDocument
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

from paper_analyzer.prompts import PROMPT_VERSION
from paper_analyzer.schemas import SCHEMA_REGISTRY
from paper_analyzer.verify import collect_evidence_refs, compute_coverage_report


def _build_report_payload(
    report_type: str,
    data: dict[str, Any],
    provider: str,
    model: str,
) -> dict[str, Any]:
    coverage = compute_coverage_report(data.get("reduce") or data)
    refs = collect_evidence_refs(data.get("reduce") or data)
    return {
        "report_type": report_type,
        "provenance": {
            "provider": provider,
            "model": model,
            "prompt_version": PROMPT_VERSION,
            "schema_registry": dict(SCHEMA_REGISTRY),
        },
        "disclaimer": "These ratings are AI assessments, not actual peer-review decisions.",
        "novelty_limitation": (
            "Global novelty cannot be established from the supplied material alone "
            "without an external literature corpus."
        ),
        "coverage": coverage,
        "extraction_warnings": data.get("warnings", []),
        "metadata": data.get("metadata", {}),
        "evidence_citations": [r.model_dump() for r in refs],
        "content": data,
    }


def build_markdown_report(
    report_type: str,
    data: dict[str, Any],
    provider: str = "configured",
    model: str = "configured",
) -> str:
    """Build a complete Markdown report with provenance, disclaimers, coverage, and warnings."""
    payload = _build_report_payload(report_type, data, provider, model)
    cov = payload["coverage"]
    lines: list[str] = [
        f"# Research Paper Analyzer Report ({report_type})",
        "",
        "## Provenance & Versions",
        f"- Provider / Model: `{provider}` / `{model}`",
        f"- Prompt Version: `{PROMPT_VERSION}`",
        f"- Schema Registry: `{json.dumps(SCHEMA_REGISTRY)}`",
        "",
        "## Disclaimers",
        f"- **AI Assessment Disclaimer:** {payload['disclaimer']}",
        f"- **Novelty Limitation:** {payload['novelty_limitation']}",
        "",
        "## Evidence Coverage Summary",
        f"- Evidence Field Coverage: `{cov['evidence_field_coverage']}`",
        f"- Unsupported Claim Count: `{cov['unsupported_claim_count']}`",
        f"- Total Evidence Refs: `{cov['total_refs']}` (Rejected: `{cov['rejected_count']}`)",
        f"- Status Breakdown: `{json.dumps(cov['status_counts'])}`",
        f"- Ambiguity Breakdown: `{json.dumps(cov['ambiguity_counts'])}`",
        "",
        "## Extraction Warnings",
    ]
    warnings = payload["extraction_warnings"]
    if not warnings:
        lines.append("- None")
    else:
        for w in warnings:
            lines.append(f"- [{w.get('error_class', 'incomplete_extraction')}] {w.get('message', '')}")

    lines.extend(["", "## Metadata"])
    meta = payload["metadata"]
    if isinstance(meta, dict):
        for k, v in meta.items():
            if isinstance(v, dict):
                if v.get("source") == "user_corrected":
                    lines.append(
                        f"- **{k}**: {v.get('value')} *(source: user_corrected; "
                        f"original: {v.get('original_value')} [{v.get('original_source')}])*"
                    )
                else:
                    lines.append(f"- **{k}**: {v.get('value')} *(source: {v.get('source')})*")
            else:
                lines.append(f"- **{k}**: {v}")

    lines.extend(["", "## Evidence Quotations"])
    for ref in payload["evidence_citations"]:
        lines.append(
            f"- `{ref['paper_id']}` | `{ref['chunk_id']}` | p.{ref['page']} "
            f"| status=`{ref.get('verification_status')}` | ambiguity=`{ref.get('ambiguity')}` "
            f": \"{ref.get('quote', '')}\""
        )

    lines.extend(["", "## Structured Analysis"])
    lines.append("```json")
    lines.append(json.dumps(data, indent=2, default=str, ensure_ascii=False))
    lines.append("```")
    return "\n".join(lines)


def build_json_report(
    report_type: str,
    data: dict[str, Any],
    provider: str = "configured",
    model: str = "configured",
) -> str:
    """Build a JSON report string."""
    payload = _build_report_payload(report_type, data, provider, model)
    return json.dumps(payload, indent=2, default=str, ensure_ascii=False)


def build_pdf_report(
    report_type: str,
    data: dict[str, Any],
    provider: str = "configured",
    model: str = "configured",
) -> bytes:
    """Build a PDF report using reportlab."""
    md = build_markdown_report(report_type, data, provider, model)
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=letter)
    styles = getSampleStyleSheet()
    story = []
    for line in md.splitlines():
        if not line.strip():
            story.append(Spacer(1, 6))
            continue
        safe_line = (
            line.replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
        )
        style = styles["Heading2"] if line.startswith("#") else styles["BodyText"]
        story.append(Paragraph(safe_line, style))
    doc.build(story)
    return buf.getvalue()


def build_docx_report(
    report_type: str,
    data: dict[str, Any],
    provider: str = "configured",
    model: str = "configured",
) -> bytes:
    """Build a DOCX report using python-docx."""
    md = build_markdown_report(report_type, data, provider, model)
    doc = DocxDocument()
    for line in md.splitlines():
        if line.startswith("# "):
            doc.add_heading(line[2:], level=1)
        elif line.startswith("## "):
            doc.add_heading(line[3:], level=2)
        else:
            doc.add_paragraph(line)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()
