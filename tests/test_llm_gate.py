"""Tests for llm_gate.py: concurrency limit, slot release during backoff, cancellation."""

from __future__ import annotations

import threading
import time

import pytest

from paper_analyzer.errors import AppError, ErrorClass
from paper_analyzer.llm_gate import LLMGate


def test_max_inflight_bounded():
    sem = threading.BoundedSemaphore(2)
    gate = LLMGate(semaphore=sem)
    active = 0
    max_seen = 0
    lock = threading.Lock()

    def task():
        nonlocal active, max_seen
        def _fn():
            nonlocal active, max_seen
            with lock:
                active += 1
                max_seen = max(max_seen, active)
            time.sleep(0.03)
            with lock:
                active -= 1
            return True
        gate.run_single_attempt(_fn)

    threads = [threading.Thread(target=task) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert max_seen <= 2


def test_slot_released_during_backoff_and_cancellation_wakes_immediately():
    sem = threading.BoundedSemaphore(1)
    gate = LLMGate(semaphore=sem)
    cancel_ev = threading.Event()

    # Sleep backoff does not hold the semaphore, so another attempt can run concurrently
    second_ran = threading.Event()

    def sleeper():
        try:
            gate.sleep_backoff(2.0, cancel_event=cancel_ev)
        except AppError:
            pass

    t = threading.Thread(target=sleeper)
    t.start()
    time.sleep(0.02)
    gate.run_single_attempt(lambda: second_ran.set())
    assert second_ran.is_set()

    t0 = time.monotonic()
    cancel_ev.set()
    t.join(timeout=1.0)
    assert (time.monotonic() - t0) < 0.5
