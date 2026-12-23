"""Official Groq SDK client with exponential backoff, streaming, token guard, and secret redaction."""

from __future__ import annotations

import email.utils
import logging
import random
import re
import time
from typing import Any, Callable, Iterator, Optional

from groq import Groq

from config import AppConfig
from errors import AppError, ErrorClass
from security import redact_secrets

logger = logging.getLogger(__name__)


def estimate_tokens(text: str) -> int:
    """Estimate token count using chars/4 heuristic."""
    return max(1, len(text) // 4)


_DURATION_RE = re.compile(r"(?:(\d+(?:\.\d+)?)m(?!s))?(?:(\d+(?:\.\d+)?)ms)?(?:(\d+(?:\.\d+)?)s)?")


def parse_duration_seconds(val: Optional[str]) -> Optional[float]:
    """Parse Groq rate-limit reset strings like '6.5s', '500ms', or '1m2s'."""
    if not val:
        return None
    s = val.strip().lower()
    if s.endswith("ms"):
        try:
            return float(s[:-2]) / 1000.0
        except ValueError:
            return None
    m = _DURATION_RE.fullmatch(s)
    if not m or not any(m.groups()):
        return None
    mins = float(m.group(1) or 0.0)
    ms = float(m.group(2) or 0.0)
    secs = float(m.group(3) or 0.0)
    return mins * 60.0 + secs + ms / 1000.0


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


def classify_exception(exc: Exception) -> tuple[bool, Optional[float], str]:
    """Return (retryable, retry_after_hint, code) for a Groq/HTTP exception."""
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
    if any(k in name for k in ("timeout", "connection", "network", "ratelimit", "internalserver")):
        return True, retry_after, name
    return False, None, name


class GroqClient:
    """Groq LLM client with exponential backoff, streaming, and API key redaction."""

    def __init__(
        self,
        config: AppConfig,
        client_factory: Optional[Callable[[AppConfig], Any]] = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.config = config
        self._client_factory = client_factory or self._default_client_factory
        self._sleep = sleep_fn
        self.last_rate_limit: dict[str, Any] = {}
        self.last_finish_reason: Optional[str] = None

    def _capture_headers(self, headers: Any) -> None:
        if not headers:
            return
        lower = {str(k).lower(): str(v) for k, v in headers.items()}
        info: dict[str, Any] = {}
        for key in ("x-ratelimit-remaining-requests", "x-ratelimit-remaining-tokens"):
            if key in lower:
                try:
                    info[key] = int(lower[key])
                except ValueError:
                    pass
        for key in ("x-ratelimit-reset-requests", "x-ratelimit-reset-tokens"):
            if key in lower:
                parsed = parse_duration_seconds(lower[key])
                if parsed is not None:
                    info[key] = parsed
        if info:
            self.last_rate_limit = info

    def recommended_pace_delay(self, min_tokens_needed: int = 3000) -> float:
        """Compute pacing delay from Groq's last rate-limit headers."""
        rl = self.last_rate_limit
        if not rl:
            return 0.0
        delay = 0.0
        rem_reqs = rl.get("x-ratelimit-remaining-requests")
        if rem_reqs is not None and rem_reqs <= 2:
            delay = max(delay, float(rl.get("x-ratelimit-reset-requests", 2.0)))
        rem_toks = rl.get("x-ratelimit-remaining-tokens")
        if rem_toks is not None and rem_toks < min_tokens_needed:
            delay = max(delay, float(rl.get("x-ratelimit-reset-tokens", 2.0)))
        return min(delay, self.config.llm_backoff_max_delay)

    @staticmethod
    def _default_client_factory(config: AppConfig) -> Groq:
        return Groq(
            api_key=config.groq_api_key,
            timeout=config.llm_timeout,
            max_retries=0,  # Managed bounded exponential backoff below
        )

    def _ensure_configured(self) -> None:
        if not self.config.has_api_key:
            raise AppError(
                ErrorClass.PROVIDER_ERROR,
                "missing_api_key",
                "GROQ_API_KEY is not set. Add it to research_assistant/.env and restart.",
            )

    def _validate_token_budget(self, system_prompt: str, user_prompt: str) -> None:
        est_in = estimate_tokens(system_prompt) + estimate_tokens(user_prompt)
        if est_in > self.config.max_input_tokens:
            raise AppError(
                ErrorClass.PROVIDER_ERROR,
                "token_limit_exceeded",
                f"Request (~{est_in} tokens) exceeds max_input_tokens ({self.config.max_input_tokens}).",
            )

    def _redact(self, text: str) -> str:
        secrets = [self.config.groq_api_key] if self.config.groq_api_key else []
        return redact_secrets(text, extra_secrets=secrets)

    def _call_with_backoff(self, fn: Callable[[], Any]) -> Any:
        last_exc: Optional[Exception] = None
        for attempt in range(self.config.llm_max_retries + 1):
            try:
                return fn()
            except AppError:
                raise
            except Exception as exc:
                last_exc = exc
                retryable, retry_after, code = classify_exception(exc)
                if not retryable or attempt >= self.config.llm_max_retries:
                    safe_msg = self._redact(str(exc))
                    logger.warning("Groq call failed (%s): %s", code, safe_msg)
                    raise AppError(
                        ErrorClass.PROVIDER_ERROR,
                        code,
                        f"Groq API error ({code}): {safe_msg}",
                        retryable=retryable,
                    ) from exc

                delay = min(
                    self.config.llm_backoff_max_delay,
                    self.config.llm_backoff_base * (2 ** attempt) + random.uniform(0.0, 0.5),
                )
                if retry_after is not None:
                    delay = max(delay, min(retry_after, self.config.llm_backoff_max_delay))
                logger.info("Retrying Groq call (%s) in %.2fs", code, delay)
                self._sleep(delay)

        safe_msg = self._redact(str(last_exc)) if last_exc else "Unknown error"
        raise AppError(ErrorClass.PROVIDER_ERROR, "max_retries_exceeded", safe_msg)

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        """Execute a non-streaming Groq chat completion with exponential backoff."""
        self._ensure_configured()
        self._validate_token_budget(system_prompt, user_prompt)
        client = self._client_factory(self.config)
        chosen_model = model or self.config.main_model
        chosen_temp = self.config.temperature_factual if temperature is None else temperature
        chosen_max = max_tokens or self.config.max_output_tokens

        def _invoke() -> str:
            completions = client.chat.completions
            if hasattr(completions, "with_raw_response"):
                raw = completions.with_raw_response.create(
                    model=chosen_model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=chosen_temp,
                    max_tokens=chosen_max,
                    stream=False,
                )
                self._capture_headers(getattr(raw, "headers", None))
                resp = raw.parse()
            else:
                resp = completions.create(
                    model=chosen_model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=chosen_temp,
                    max_tokens=chosen_max,
                    stream=False,
                )
            return (resp.choices[0].message.content or "").strip()

        return self._call_with_backoff(_invoke)

    def stream(
        self,
        system_prompt: str,
        user_prompt: str,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> Iterator[str]:
        """Stream text deltas from Groq chat completions with exponential backoff on init."""
        self._ensure_configured()
        self._validate_token_budget(system_prompt, user_prompt)
        self.last_finish_reason = None
        client = self._client_factory(self.config)
        chosen_model = model or self.config.main_model
        chosen_temp = self.config.temperature_factual if temperature is None else temperature
        chosen_max = max_tokens or self.config.max_output_tokens

        def _open_stream() -> Any:
            return client.chat.completions.create(
                model=chosen_model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=chosen_temp,
                max_tokens=chosen_max,
                stream=True,
            )

        completion = self._call_with_backoff(_open_stream)
        for chunk in completion:
            if chunk.choices:
                fr = getattr(chunk.choices[0], "finish_reason", None)
                if fr:
                    self.last_finish_reason = fr
                delta = chunk.choices[0].delta.content
                if delta:
                    yield delta
