"""Map -> Reduce -> Verify -> Analyses pipeline with recovery and cooperative cancellation."""

from __future__ import annotations

import json
import threading
from typing import Any, Callable, Optional

from paper_analyzer.analyses import (
    run_gaps_analysis,
    run_methodology_analysis,
    run_quality_analysis,
)
from paper_analyzer.cache import (
    DiskCache,
    canonical_json_hash,
    compute_cache_key,
    compute_upstream_hash,
)
from paper_analyzer.config import AppConfig
from paper_analyzer.errors import AppError, ErrorClass
from paper_analyzer.fingerprint import build_job_fingerprint, diff_fingerprints
from paper_analyzer.llm_client import LLMClient, estimate_tokens
from paper_analyzer.metadata import LocalMetadataProvider
from paper_analyzer.prompts import (
    PROMPT_VERSION,
    build_map_prompt,
    build_reduce_prompt,
)
from paper_analyzer.registry import PaperRecord, SourceRegistry
from paper_analyzer.schemas import (
    SCHEMA_REGISTRY,
    MapOutput,
    ReduceOutput,
    schema_fingerprint,
)
from paper_analyzer.state_store import StateStore
from paper_analyzer.verify import verify_all_evidence


def _check_cancel(job_id: str, state_store: StateStore, cancel_event: Optional[threading.Event]) -> None:
    if (cancel_event is not None and cancel_event.is_set()) or state_store.is_cancel_requested(job_id):
        raise AppError(ErrorClass.CANCELLED, "cancelled", "Job cancelled by user.")


def run_paper_pipeline(
    job_id: str,
    paper: PaperRecord,
    config: AppConfig,
    registry: SourceRegistry,
    state_store: StateStore,
    cache: DiskCache,
    llm_client: LLMClient,
    owner: str = "local",
    methodology_mode: str = "expert",
    cancel_event: Optional[threading.Event] = None,
    retry_failed_only: bool = False,
    progress_cb: Optional[Callable[[str, float], None]] = None,
) -> dict[str, Any]:
    """Execute full paper analysis pipeline with per-chunk persistence, caching, and verification."""
    registry.register_paper(paper)
    fp = build_job_fingerprint(config, {paper.paper_id: paper.sha256})
    existing_job = state_store.get_job(job_id, owner)
    if existing_job is None:
        state_store.create_job(
            job_id=job_id,
            owner=owner,
            provider=config.primary_provider.name,
            model=config.primary_provider.model,
            fingerprint=fp,
            status="running",
            stage="metadata",
        )
    else:
        state_store.update_job_status(job_id, "running", stage="metadata")

    provider_name = config.primary_provider.name
    model_name = config.primary_provider.model
    sfp = schema_fingerprint()
    base_settings = {
        "chunk_target": config.chunk_token_target,
        "overlap": config.chunk_overlap_ratio,
        "margin": config.header_footer_margin_ratio,
    }

    def _llm_adapter(sys_p: str, usr_p: str, cls: Any, schema_key: str) -> Any:
        _check_cancel(job_id, state_store, cancel_event)
        return llm_client.call_structured(
            job_id=job_id,
            schema_key=schema_key,
            model_cls=cls,
            system_prompt=sys_p,
            user_prompt=usr_p,
            cancel_event=cancel_event,
        )

    try:
        # 1. Metadata
        if progress_cb:
            progress_cb("metadata", 0.1)
        meta = LocalMetadataProvider().extract(
            paper,
            llm_call=lambda s, u, c: _llm_adapter(s, u, c, "metadata"),
        )

        # 2. MAP per chunk
        state_store.update_job_status(job_id, "running", stage="mapping")
        existing_chunks = {c["chunk_id"]: c for c in state_store.get_chunk_states(job_id)}
        chunk_list = list(paper.chunks.values())
        map_outputs: list[MapOutput] = []
        map_keys: list[str] = []
        map_hashes: list[str] = []
        failed_chunks: list[str] = []

        for idx, ch in enumerate(chunk_list):
            _check_cancel(job_id, state_store, cancel_event)
            if progress_cb and chunk_list:
                progress_cb("mapping", 0.15 + 0.45 * ((idx + 1) / len(chunk_list)))

            prev_state = existing_chunks.get(ch.chunk_id)
            if retry_failed_only and prev_state and prev_state["status"] == "completed":
                cached_key = prev_state.get("result_ref") or ""
                cached_val = cache.get(cached_key, "map") if cached_key else None
                if cached_val is not None:
                    m_obj = verify_all_evidence(MapOutput.model_validate(cached_val), registry)
                    map_outputs.append(m_obj)
                    map_keys.append(cached_key)
                    map_hashes.append(prev_state.get("result_hash") or canonical_json_hash(cached_val))
                    continue

            c_key = compute_cache_key(
                provider=provider_name,
                model=model_name,
                prompt_version=PROMPT_VERSION,
                schema_fp=sfp,
                operation="map",
                input_hash=canonical_json_hash(ch.text),
                settings={**base_settings, "temp": 0.2},
            )
            cached = cache.get(c_key, "map")
            if cached is not None:
                m_obj = verify_all_evidence(MapOutput.model_validate(cached), registry)
                r_hash = canonical_json_hash(m_obj.model_dump())
                state_store.save_chunk_state(
                    job_id, ch.chunk_id, paper.paper_id, "completed", result_ref=c_key, result_hash=r_hash
                )
                map_outputs.append(m_obj)
                map_keys.append(c_key)
                map_hashes.append(r_hash)
                continue

            try:
                sys_p, usr_p = build_map_prompt(
                    paper.paper_id, ch.chunk_id, ch.page_start, ch.page_end, ch.section_name, ch.text
                )
                raw_map = _llm_adapter(sys_p, usr_p, MapOutput, "map")
                verified_map = verify_all_evidence(raw_map, registry)
                r_hash = cache.put(c_key, verified_map.model_dump(), "map", paper_id=paper.paper_id)
                state_store.save_chunk_state(
                    job_id, ch.chunk_id, paper.paper_id, "completed", result_ref=c_key, result_hash=r_hash
                )
                map_outputs.append(verified_map)
                map_keys.append(c_key)
                map_hashes.append(r_hash)
            except AppError as exc:
                if exc.error_class == ErrorClass.BUDGET_EXHAUSTED:
                    state_store.save_chunk_state(
                        job_id, ch.chunk_id, paper.paper_id, "failed",
                        error_class=exc.error_class.value, error=exc.user_message
                    )
                    state_store.update_job_status(job_id, "paused_budget", stage="mapping", error=exc.to_dict())
                    raise
                if exc.error_class == ErrorClass.CANCELLED:
                    state_store.update_job_status(job_id, "cancelled", stage="mapping", error=exc.to_dict())
                    raise
                state_store.save_chunk_state(
                    job_id, ch.chunk_id, paper.paper_id, "failed",
                    error_class=exc.error_class.value, error=exc.user_message
                )
                failed_chunks.append(ch.chunk_id)

        if failed_chunks and not map_outputs:
            err = AppError(
                ErrorClass.PROVIDER_ERROR,
                "all_chunks_failed",
                f"All {len(failed_chunks)} chunk(s) failed during mapping.",
            )
            state_store.update_job_status(job_id, "failed", stage="mapping", error=err.to_dict())
            raise err

        # 3. REDUCE (two-pass if notes exceed ~60% of context window)
        state_store.update_job_status(job_id, "running", stage="reduction")
        if progress_cb:
            progress_cb("reduction", 0.65)
        up_hash_reduce = compute_upstream_hash(map_hashes)
        red_key = compute_cache_key(
            provider=provider_name,
            model=model_name,
            prompt_version=PROMPT_VERSION,
            schema_fp=sfp,
            operation="reduce",
            input_hash=paper.sha256,
            settings={**base_settings, "temp": 0.3},
            upstream_hash=up_hash_reduce,
        )
        cached_red = cache.get(red_key, "reduce")
        if cached_red is not None:
            reduce_out = verify_all_evidence(ReduceOutput.model_validate(cached_red), registry)
            red_hash = canonical_json_hash(reduce_out.model_dump())
        else:
            notes_dicts = [m.model_dump() for m in map_outputs]
            ctx_limit = int(config.primary_provider.context_window * 0.60)
            if estimate_tokens(json.dumps(notes_dicts)) > ctx_limit and len(notes_dicts) > 2:
                mid = len(notes_dicts) // 2
                s1, u1 = build_reduce_prompt(paper.paper_id, notes_dicts[:mid])
                r1 = _llm_adapter(s1, u1, ReduceOutput, "reduce")
                s2, u2 = build_reduce_prompt(paper.paper_id, notes_dicts[mid:])
                r2 = _llm_adapter(s2, u2, ReduceOutput, "reduce")
                s3, u3 = build_reduce_prompt(paper.paper_id, [r1.model_dump(), r2.model_dump()])
                raw_red = _llm_adapter(s3, u3, ReduceOutput, "reduce")
            else:
                sys_r, usr_r = build_reduce_prompt(paper.paper_id, notes_dicts)
                raw_red = _llm_adapter(sys_r, usr_r, ReduceOutput, "reduce")
            reduce_out = verify_all_evidence(raw_red, registry)
            red_hash = cache.put(
                red_key, reduce_out.model_dump(), "reduce", paper_id=paper.paper_id, upstream_keys=map_keys
            )

        state_store.save_job_result(
            job_id, paper.paper_id, "reduce", SCHEMA_REGISTRY["reduce"], reduce_out.model_dump_json(), red_hash
        )

        # 4. ANALYSES (methodology, quality, gaps)
        state_store.update_job_status(job_id, "running", stage="analyses")
        if progress_cb:
            progress_cb("analyses", 0.80)
        selected_chunks = [
            {"chunk_id": c.chunk_id, "section_name": c.section_name, "page_start": c.page_start, "page_end": c.page_end, "text": c.text}
            for c in chunk_list[:6]
        ]
        up_hash_analyses = compute_upstream_hash([red_hash])

        meth_key = compute_cache_key(
            provider=provider_name, model=model_name, prompt_version=PROMPT_VERSION,
            schema_fp=sfp, operation=f"methodology_{methodology_mode}", input_hash=paper.sha256,
            settings=base_settings, upstream_hash=up_hash_analyses,
        )
        c_meth = cache.get(meth_key, "methodology")
        if c_meth is not None:
            meth_out = verify_all_evidence(c_meth, registry)
        else:
            meth_obj = run_methodology_analysis(
                paper.paper_id, methodology_mode, reduce_out, selected_chunks, registry, _llm_adapter
            )
            cache.put(meth_key, meth_obj.model_dump(), "methodology", paper_id=paper.paper_id, upstream_keys=[red_key])
            meth_out = meth_obj

        qual_key = compute_cache_key(
            provider=provider_name, model=model_name, prompt_version=PROMPT_VERSION,
            schema_fp=sfp, operation="quality", input_hash=paper.sha256,
            settings=base_settings, upstream_hash=up_hash_analyses,
        )
        c_qual = cache.get(qual_key, "quality")
        if c_qual is not None:
            qual_out = c_qual
        else:
            qual_obj = run_quality_analysis(paper.paper_id, reduce_out, selected_chunks, registry, _llm_adapter)
            cache.put(qual_key, qual_obj.model_dump(), "quality", paper_id=paper.paper_id, upstream_keys=[red_key])
            qual_out = qual_obj

        gaps_key = compute_cache_key(
            provider=provider_name, model=model_name, prompt_version=PROMPT_VERSION,
            schema_fp=sfp, operation="gaps", input_hash=paper.sha256,
            settings=base_settings, upstream_hash=up_hash_analyses,
        )
        c_gaps = cache.get(gaps_key, "gaps")
        if c_gaps is not None:
            gaps_out = c_gaps
        else:
            gaps_obj = run_gaps_analysis(paper.paper_id, reduce_out, selected_chunks, registry, _llm_adapter)
            cache.put(gaps_key, gaps_obj.model_dump(), "gaps", paper_id=paper.paper_id, upstream_keys=[red_key])
            gaps_out = gaps_obj

        final_status = "partial_failure" if failed_chunks else "completed"
        state_store.update_job_status(job_id, final_status, stage="done")
        if progress_cb:
            progress_cb("done", 1.0)

        return {
            "job_id": job_id,
            "paper_id": paper.paper_id,
            "status": final_status,
            "failed_chunks": failed_chunks,
            "metadata": meta,
            "map": map_outputs,
            "reduce": reduce_out,
            "methodology": meth_out,
            "quality": qual_out,
            "gaps": gaps_out,
        }
    except AppError as exc:
        if exc.error_class == ErrorClass.BUDGET_EXHAUSTED:
            state_store.update_job_status(job_id, "paused_budget", stage="paused", error=exc.to_dict())
        elif exc.error_class == ErrorClass.CANCELLED:
            state_store.update_job_status(job_id, "cancelled", stage="cancelled", error=exc.to_dict())
        raise


def check_job_compatibility(
    job_id: str,
    owner: str,
    config: AppConfig,
    current_source_sha256s: dict[str, str],
    state_store: StateStore,
) -> dict[str, Any]:
    """Compare stored job fingerprint with current settings and mark stale scopes."""
    job = state_store.get_job(job_id, owner)
    if job is None:
        raise AppError(ErrorClass.INCOMPATIBLE_JOB, "job_not_found", f"Job {job_id} not found.")

    current_fp = build_job_fingerprint(config, current_source_sha256s)
    diff = diff_fingerprints(job["fingerprint"], current_fp)
    if not diff["compatible"]:
        if diff["scope"] == "incompatible_source":
            raise AppError(
                ErrorClass.INCOMPATIBLE_JOB,
                "source_mismatch",
                "Source PDF is missing or its SHA-256 changed.",
                details=diff,
            )
        if diff["scope"] == "full_rerun":
            state_store.mark_stale(job_id, operations=None)
        elif diff["scope"] == "partial_stale":
            state_store.mark_stale(job_id, operations=["map", "reduce", "methodology", "quality", "gaps"])
    return diff
