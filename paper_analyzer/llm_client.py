"""OpenAI-compatible LLM client with timeouts, retry/backoff, fallback, JSON repair, and redaction."""

from __future__ import annotations

import email.utils
import json
import logging
import random
import re
import threading
import time
from typing import Any, Callable, Optional, Type, TypeVar

from openai import OpenAI
from pydantic import ValidationError

from paper_analyzer.budget import BudgetManager
from paper_analyzer.config import AppConfig, ProviderConfig
from paper_analyzer.errors import AppError, ErrorClass
from paper_analyzer.llm_gate import LLMGate
from paper_analyzer.prompts import build_repair_prompt
from paper_analyzer.schemas import LLMOutputBase, stamp_schema_version
from paper_analyzer.security import redact_secrets

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=LLMOutputBase)

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


def estimate_tokens(text: str) -> int:
    """Estimate token count using chars/4 heuristic."""
    return max(1, len(text) // 4)


def extract_json_object(raw_text: str) -> str:
    """Strip markdown fences and extract the first balanced JSON object."""
    cleaned = raw_text.strip()
    fence_m = _FENCE_RE.search(cleaned)
    if fence_m:
        cleaned = fence_m.group(1).strip()

    start = cleaned.find("{")
    if start == -1:
        raise ValueError("No JSON object opening brace '{' found in response.")

    depth = 0
    in_string = False
    escape = False
    for idx in range(start, len(cleaned)):
        ch = cleaned[idx]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
        else:
            if ch == '"':
                in_string = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return cleaned[start : idx + 1]
    raise ValueError("Unbalanced JSON braces in response.")


def parse_retry_after(header_val: Optional[str], max_delay: float) -> Optional[float]:
    """Parse Retry-After header (seconds or HTTP-date), capped by max_delay."""
    if not header_val:
        return None
    val = header_val.strip()
    try:
        secs = float(val)
        return max(0.0, min(secs, max_delay))
    except ValueError:
        pass
    try:
        parsed = email.utils.parsedate_to_datetime(val)
        delta = parsed.timestamp() - time.time()
        return max(0.0, min(delta, max_delay))
    except Exception:
        return None


def _classify_exception(exc: Exception) -> tuple[bool, Optional[float], str]:
    """Return (retryable, retry_after_hint, code) for an exception."""
    status = getattr(exc, "status_code", None)
    if status is None and hasattr(exc, "response") and exc.response is not None:
        status = getattr(exc.response, "status_code", None)

    retry_after: Optional[float] = None
    resp = getattr(exc, "response", None)
    if resp is not None and hasattr(resp, "headers"):
        retry_after = parse_retry_after(resp.headers.get("Retry-After"), 60.0)

    if status in (408, 429, 500, 502, 503, 504):
        return True, retry_after, f"http_{status}"
    if status in (400, 401, 403, 404, 422):
        return False, None, f"http_{status}"

    name = type(exc).__name__.lower()
    if any(k in name for k in ("timeout", "connection", "network", "apiconnection")):
        return True, retry_after, name
    return False, None, name


class LLMClient:
    """Reliable OpenAI-SDK LLM client with gate, atomic budget, retries, fallback, and repair."""

    def __init__(
        self,
        config: AppConfig,
        budget: BudgetManager,
        gate: Optional[LLMGate] = None,
        client_factory: Optional[Callable[[ProviderConfig], Any]] = None,
    ) -> None:
        self.config = config
        self.budget = budget
        self.gate = gate or LLMGate()
        self._client_factory = client_factory or self._default_client_factory
        self.call_logs: list[dict[str, Any]] = []

    @staticmethod
    def _default_client_factory(provider: ProviderConfig) -> OpenAI:
        return OpenAI(
            base_url=provider.base_url,
            api_key=provider.api_key,
            timeout=provider.timeout,
            max_retries=0,  # We manage bounded retries and gate release ourselves
        )

    def _secrets_to_redact(self) -> list[str]:
        secrets = [self.config.primary_provider.api_key]
        if self.config.fallback_provider is not None:
            secrets.append(self.config.fallback_provider.api_key)
        return [s for s in secrets if s]

    def _validate_token_window(
        self,
        provider: ProviderConfig,
        system_prompt: str,
        user_prompt: str,
    ) -> tuple[int, int]:
        est_in = estimate_tokens(system_prompt) + estimate_tokens(user_prompt)
        est_out = provider.max_output_tokens
        if est_in + est_out > provider.context_window:
            raise AppError(
                ErrorClass.PROVIDER_ERROR,
                "context_window_exceeded",
                f"Estimated tokens ({est_in + est_out}) exceed provider context window ({provider.context_window}).",
                retryable=False,
            )
        return est_in, est_out

    def _invoke_provider_with_retries(
        self,
        provider: ProviderConfig,
        job_id: str,
        messages: list[dict[str, str]],
        est_in: int,
        est_out: int,
        kind: str,
        cancel_event: Optional[threading.Event],
    ) -> tuple[str, Optional[int], Optional[int], int]:
        """Run bounded retries against one provider; returns (content, actual_in, actual_out, retries)."""
        client = self._client_factory(provider)
        max_retries = self.config.llm_max_retries
        secrets = self._secrets_to_redact()

        for attempt in range(max_retries + 1):
            attempt_kind = kind if attempt == 0 else "retry"
            res_id = self.budget.reserve(job_id, est_in, est_out, kind=attempt_kind)
            sent = False
            t0 = time.monotonic()
            try:
                def _do_call() -> Any:
                    kwargs: dict[str, Any] = {
                        "model": provider.model,
                        "messages": messages,
                        "max_tokens": provider.max_output_tokens,
                        "temperature": 0.2,
                    }
                    if provider.supports_json_mode:
                        kwargs["response_format"] = {"type": "json_object"}
                    return client.chat.completions.create(**kwargs)

                sent = True
                resp = self.gate.run_single_attempt(_do_call, cancel_event=cancel_event)
                latency = round(time.monotonic() - t0, 4)

                usage = getattr(resp, "usage", None)
                actual_in = getattr(usage, "prompt_tokens", None) if usage else None
                actual_out = getattr(usage, "completion_tokens", None) if usage else None
                self.budget.commit(res_id, actual_in=actual_in, actual_out=actual_out)

                content = resp.choices[0].message.content or ""
                self.call_logs.append(
                    {
                        "job_id": job_id,
                        "provider": provider.name,
                        "model": provider.model,
                        "tokens_in": actual_in if actual_in is not None else est_in,
                        "tokens_out": actual_out if actual_out is not None else est_out,
                        "usage_source": "provider_reported" if actual_in is not None else "estimated",
                        "latency_s": latency,
                        "retry_count": attempt,
                        "error_class": None,
                    }
                )
                return content, actual_in, actual_out, attempt
            except AppError as app_err:
                if not sent:
                    self.budget.release(res_id)
                else:
                    self.budget.commit(res_id)
                raise app_err
            except Exception as exc:
                self.budget.commit(res_id)
                retryable, retry_after, code = _classify_exception(exc)
                latency = round(time.monotonic() - t0, 4)
                safe_msg = redact_secrets(str(exc), secrets)
                self.call_logs.append(
                    {
                        "job_id": job_id,
                        "provider": provider.name,
                        "model": provider.model,
                        "tokens_in": est_in,
                        "tokens_out": 0,
                        "usage_source": "estimated",
                        "latency_s": latency,
                        "retry_count": attempt,
                        "error_class": ErrorClass.PROVIDER_ERROR.value,
                        "error": safe_msg,
                    }
                )
                if not retryable or attempt >= max_retries:
                    raise AppError(
                        ErrorClass.PROVIDER_ERROR,
                        code,
                        f"Provider '{provider.name}' failed: {safe_msg}",
                        retryable=retryable,
                    ) from exc

                # Exponential backoff + jitter, capped by max_delay (outside semaphore!)
                base_delay = min(
                    self.config.llm_backoff_max_delay,
                    self.config.llm_backoff_base * (2**attempt) + random.uniform(0.0, 0.5),
                )
                delay = (
                    min(retry_after, self.config.llm_backoff_max_delay)
                    if retry_after is not None
                    else base_delay
                )
                self.gate.sleep_backoff(delay, cancel_event=cancel_event)

        raise AppError(ErrorClass.PROVIDER_ERROR, "retry_exhausted", "Retries exhausted.")

    def call_structured(
        self,
        job_id: str,
        schema_key: str,
        model_cls: Type[T],
        system_prompt: str,
        user_prompt: str,
        cancel_event: Optional[threading.Event] = None,
    ) -> T:
        """Call configured primary (and optional fallback) provider and return validated model."""
        providers: list[ProviderConfig] = []
        if self.config.primary_provider.is_configured:
            providers.append(self.config.primary_provider)
        if self.config.fallback_provider is not None and self.config.fallback_provider.is_configured:
            providers.append(self.config.fallback_provider)

        if not providers:
            raise AppError(
                ErrorClass.PROVIDER_ERROR,
                "no_provider_configured",
                "No LLM provider is configured. Set PRIMARY_API_KEY and PRIMARY_MODEL in .env.",
                retryable=False,
            )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        last_err: Optional[AppError] = None
        for provider in providers:
            est_in, est_out = self._validate_token_window(provider, system_prompt, user_prompt)
            try:
                raw_text, _, _, _ = self._invoke_provider_with_retries(
                    provider=provider,
                    job_id=job_id,
                    messages=messages,
                    est_in=est_in,
                    est_out=est_out,
                    kind="primary",
                    cancel_event=cancel_event,
                )
            except AppError as exc:
                if exc.error_class in (ErrorClass.BUDGET_EXHAUSTED, ErrorClass.CANCELLED):
                    raise
                last_err = exc
                continue

            # Parse and validate JSON, with at most 1 repair retry
            try:
                json_str = extract_json_object(raw_text)
                parsed = model_cls.model_validate_json(json_str)
                return stamp_schema_version(parsed, schema_key)  # type: ignore[return-value]
            except (ValueError, ValidationError, json.JSONDecodeError) as val_err:
                repair_msg = build_repair_prompt(str(val_err))
                repair_messages = messages + [
                    {"role": "assistant", "content": raw_text},
                    {"role": "user", "content": repair_msg},
                ]
                repair_in = est_in + estimate_tokens(raw_text) + estimate_tokens(repair_msg)
                try:
                    repaired_text, _, _, _ = self._invoke_provider_with_retries(
                        provider=provider,
                        job_id=job_id,
                        messages=repair_messages,
                        est_in=repair_in,
                        est_out=est_out,
                        kind="repair",
                        cancel_event=cancel_event,
                    )
                    json_str2 = extract_json_object(repaired_text)
                    parsed2 = model_cls.model_validate_json(json_str2)
                    return stamp_schema_version(parsed2, schema_key)  # type: ignore[return-value]
                except AppError:
                    raise
                except Exception as repair_err:
                    raise AppError(
                        ErrorClass.PROVIDER_ERROR,
                        "malformed_json",
                        f"Model returned invalid JSON after repair attempt: {redact_secrets(str(repair_err), self._secrets_to_redact())}",
                        retryable=False,
                    ) from repair_err

        assert last_err is not None
        raise last_err
