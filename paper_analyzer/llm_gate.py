"""Process-wide LLM concurrency gate with backoff-aware slot release.

NOTE: `_PROCESS_GATE_SEMAPHORE` is the only allowed shared module-level state.
In local mode, Streamlit runs in a single Python process and all sessions share
this bounded semaphore.
"""

from __future__ import annotations

import threading
from typing import Callable, Optional, TypeVar

from paper_analyzer.errors import AppError, ErrorClass

T = TypeVar("T")

# Single process-wide bounded semaphore shared across all Streamlit sessions.
_PROCESS_GATE_LOCK = threading.Lock()
_PROCESS_GATE_LIMIT = 2
_PROCESS_GATE_SEMAPHORE = threading.BoundedSemaphore(_PROCESS_GATE_LIMIT)


def configure_process_semaphore(max_concurrency: int) -> None:
    """Reconfigure the process-wide semaphore limit (used at startup or in tests)."""
    global _PROCESS_GATE_LIMIT, _PROCESS_GATE_SEMAPHORE
    with _PROCESS_GATE_LOCK:
        _PROCESS_GATE_LIMIT = max(1, int(max_concurrency))
        _PROCESS_GATE_SEMAPHORE = threading.BoundedSemaphore(_PROCESS_GATE_LIMIT)


def get_process_semaphore() -> threading.BoundedSemaphore:
    """Return the active process-wide BoundedSemaphore."""
    return _PROCESS_GATE_SEMAPHORE


class LLMGate:
    """Acquires a process-wide slot only during actual network calls, never during backoff."""

    def __init__(self, semaphore: Optional[threading.BoundedSemaphore] = None) -> None:
        self._custom_sem = semaphore

    @property
    def semaphore(self) -> threading.BoundedSemaphore:
        return self._custom_sem if self._custom_sem is not None else get_process_semaphore()

    def run_single_attempt(
        self,
        fn: Callable[[], T],
        cancel_event: Optional[threading.Event] = None,
    ) -> T:
        """Acquire slot for one attempt, run fn(), and always release before returning."""
        if cancel_event is not None and cancel_event.is_set():
            raise AppError(ErrorClass.CANCELLED, "cancelled", "Operation cancelled by user.")

        sem = self.semaphore
        while not sem.acquire(timeout=0.1):
            if cancel_event is not None and cancel_event.is_set():
                raise AppError(ErrorClass.CANCELLED, "cancelled", "Operation cancelled while waiting for LLM slot.")

        try:
            if cancel_event is not None and cancel_event.is_set():
                raise AppError(ErrorClass.CANCELLED, "cancelled", "Operation cancelled by user.")
            return fn()
        finally:
            sem.release()

    @staticmethod
    def sleep_backoff(
        delay_seconds: float,
        cancel_event: Optional[threading.Event] = None,
    ) -> None:
        """Sleep outside any held semaphore slot; wake immediately on cancellation."""
        if delay_seconds <= 0:
            return
        if cancel_event is not None:
            woken = cancel_event.wait(timeout=delay_seconds)
            if woken:
                raise AppError(ErrorClass.CANCELLED, "cancelled", "Operation cancelled during retry backoff.")
        else:
            threading.Event().wait(timeout=delay_seconds)
