"""Tests for cache.py: key sensitivity, upstream cascade, TTL, size cap, corruption."""

from __future__ import annotations

import time
from pathlib import Path

from paper_analyzer.cache import DiskCache, compute_cache_key, compute_upstream_hash
from paper_analyzer.schemas import SCHEMA_REGISTRY


def test_cache_key_sensitivity():
    base = dict(
        provider="gemini",
        model="gemini-2.0-flash",
        prompt_version="v4.0",
        schema_fp="fp1",
        operation="map",
        input_hash="in1",
        settings={"temp": 0.2},
        upstream_hash="up1",
    )
    k0 = compute_cache_key(**base)
    for field, val in [
        ("provider", "groq"),
        ("model", "llama"),
        ("prompt_version", "v4.1"),
        ("schema_fp", "fp2"),
        ("operation", "reduce"),
        ("input_hash", "in2"),
        ("settings", {"temp": 0.3}),
        ("upstream_hash", "up2"),
    ]:
        mod = dict(base)
        mod[field] = val
        assert compute_cache_key(**mod) != k0


def test_cache_upstream_cascade_and_paper_invalidation(tmp_path: Path):
    cache = DiskCache(tmp_path / "cache")
    k_map = compute_cache_key(
        provider="g", model="m", prompt_version="v4.0", schema_fp="f",
        operation="map", input_hash="c1", settings={}, upstream_hash="",
    )
    h_map = cache.put(k_map, {"data": "map"}, "map", paper_id="p1")

    k_red = compute_cache_key(
        provider="g", model="m", prompt_version="v4.0", schema_fp="f",
        operation="reduce", input_hash="p1", settings={},
        upstream_hash=compute_upstream_hash([h_map]),
    )
    h_red = cache.put(k_red, {"data": "reduce"}, "reduce", paper_id="p1", upstream_keys=[k_map])

    k_comp = compute_cache_key(
        provider="g", model="m", prompt_version="v4.0", schema_fp="f",
        operation="comparison", input_hash="p1+p2", settings={},
        upstream_hash=compute_upstream_hash([h_red]),
    )
    cache.put(k_comp, {"data": "comp"}, "comparison", paper_id="p1", upstream_keys=[k_red])

    assert cache.get(k_comp, "comparison") is not None
    cache.invalidate_paper("p1")
    assert cache.get(k_map, "map") is None
    assert cache.get(k_red, "reduce") is None
    assert cache.get(k_comp, "comparison") is None


def test_cache_ttl_and_corrupt_and_schema_mismatch(tmp_path: Path):
    cache = DiskCache(tmp_path / "cache", ttl_seconds=0)
    k = "k1"
    cache.put(k, {"x": 1}, "map", paper_id="p1")
    time.sleep(0.02)
    assert cache.get(k, "map") is None

    cache2 = DiskCache(tmp_path / "cache2", ttl_seconds=3600)
    cache2.put("k2", {"x": 2}, "map", paper_id="p1")
    (tmp_path / "cache2" / "k2.json").write_text("{bad json", encoding="utf-8")
    assert cache2.get("k2", "map") is None

    cache2.put("k3", {"x": 3}, "map", paper_id="p1")
    (tmp_path / "cache2" / "k3.json").write_text(
        f'{{"schema_version": "0.0.0", "x": 3}}', encoding="utf-8"
    )
    assert cache2.get("k3", "map") is None


def test_cache_size_cap_eviction(tmp_path: Path):
    cache = DiskCache(tmp_path / "cache", max_size_mb=1)
    cache.max_size_bytes = 200  # tiny cap for test
    cache.put("old", {"text": "a" * 150}, "map", paper_id="p1")
    time.sleep(0.01)
    cache.put("new", {"text": "b" * 150}, "map", paper_id="p1")
    assert cache.get("old", "map") is None
    assert cache.get("new", "map") is not None
