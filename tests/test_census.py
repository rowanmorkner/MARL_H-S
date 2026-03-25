"""Tests for PUMS-based census income pipeline (no real network calls)."""

from __future__ import annotations

import numpy as np
import pytest

from src.census import (
    _sample_from_pums,
    _pums_cache_store,
    _pums_cache_lookup,
    _CITY_COUNTY_PUMAS,
    get_city_incomes,
    _pums_mem_cache,
    _mem_cache,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_pums_records(
    hincp: list[float],
    agep: list[int],
    esr: list[int],
    wgtp: list[int],
) -> dict[str, np.ndarray]:
    return {
        "hincp": np.array(hincp, dtype=np.float32),
        "agep": np.array(agep, dtype=np.int32),
        "esr": np.array(esr, dtype=np.int32),
        "wgtp": np.array(wgtp, dtype=np.int32),
    }


# ---------------------------------------------------------------------------
# _sample_from_pums tests
# ---------------------------------------------------------------------------

class TestSampleFromPums:
    def test_weighted_sampling(self):
        """Sampling distribution should approximate survey weights."""
        # Two income levels: $30k (weight 1) and $90k (weight 9)
        records = _make_pums_records(
            hincp=[30_000.0, 90_000.0],
            agep=[30, 35],
            esr=[1, 1],
            wgtp=[1, 9],
        )
        rng = np.random.default_rng(42)
        incomes = _sample_from_pums(records, 10_000, rng, "all")
        frac_high = (incomes == 90_000.0).mean()
        assert 0.85 < frac_high < 0.95, f"Expected ~90% at $90k, got {frac_high:.2%}"

    def test_filter_working_age(self):
        """working_age filter excludes age <18, >64, and income <= 0."""
        records = _make_pums_records(
            hincp=[50_000.0, 60_000.0, 0.0, 70_000.0, -5_000.0],
            agep=[25, 70, 30, 16, 40],
            esr=[1, 3, 1, 0, 1],
            wgtp=[10, 10, 10, 10, 10],
        )
        rng = np.random.default_rng(0)
        incomes = _sample_from_pums(records, 5_000, rng, "working_age")
        # Only $50k (age 25, income > 0) should survive
        unique = set(np.unique(incomes))
        assert unique == {50_000.0}, f"Expected only $50k, got {unique}"

    def test_filter_labor_force(self):
        """labor_force filter keeps ESR 1-5, excludes ESR 0 and 6."""
        records = _make_pums_records(
            hincp=[40_000.0, 50_000.0, 60_000.0, 70_000.0],
            agep=[30, 40, 50, 35],
            esr=[1, 5, 6, 0],
            wgtp=[10, 10, 10, 10],
        )
        rng = np.random.default_rng(1)
        incomes = _sample_from_pums(records, 5_000, rng, "labor_force")
        unique = set(np.unique(incomes))
        assert unique == {40_000.0, 50_000.0}, f"Expected $40k/$50k, got {unique}"

    def test_filter_all(self):
        """'all' filter keeps every record."""
        records = _make_pums_records(
            hincp=[10_000.0, 0.0, -5_000.0, 200_000.0],
            agep=[17, 80, 30, 45],
            esr=[0, 6, 1, 3],
            wgtp=[5, 5, 5, 5],
        )
        rng = np.random.default_rng(2)
        incomes = _sample_from_pums(records, 5_000, rng, "all")
        unique = set(np.unique(incomes))
        assert len(unique) == 4, f"Expected 4 unique incomes, got {unique}"

    def test_unknown_filter_raises(self):
        records = _make_pums_records([50_000.0], [30], [1], [10])
        rng = np.random.default_rng(0)
        with pytest.raises(ValueError, match="Unknown census_filter"):
            _sample_from_pums(records, 10, rng, "bogus")


# ---------------------------------------------------------------------------
# Fallback test
# ---------------------------------------------------------------------------

class TestPumsFallback:
    def test_unmapped_city_falls_back_to_acs(self, monkeypatch):
        """Cities not in _CITY_COUNTY_PUMAS should fall back to B25118 with a warning."""
        # Use a city that's definitely not in the PUMA mapping
        assert "smalltown_ks" not in _CITY_COUNTY_PUMAS

        # Mock the ACS fallback path to return known bracket counts
        fake_counts = np.array([100, 200, 300, 200, 100, 50, 30, 20, 10, 5, 2], dtype=np.int64)

        def fake_fallback(city_key, city_name, state, n, rng):
            from src.census import _sample_from_brackets
            return _sample_from_brackets(fake_counts, n, rng)

        monkeypatch.setattr("src.census._fallback_acs", fake_fallback)

        rng = np.random.default_rng(42)
        incomes = get_city_incomes("Smalltown, KS", 100, rng, census_filter="working_age")
        assert len(incomes) == 100
        assert incomes.dtype == np.float32


# ---------------------------------------------------------------------------
# DuckDB cache roundtrip
# ---------------------------------------------------------------------------

class TestPumsCacheRoundtrip:
    def test_store_and_retrieve(self, tmp_path, monkeypatch):
        """PUMS records survive a store → lookup roundtrip through DuckDB."""
        # Point cache DB to temp directory
        test_db = tmp_path / "test_census.duckdb"
        monkeypatch.setattr("src.census._CACHE_DB_PATH", test_db)

        records = _make_pums_records(
            hincp=[55_000.0, 82_000.0, 120_000.0],
            agep=[28, 45, 60],
            esr=[1, 3, 5],
            wgtp=[15, 25, 10],
        )

        _pums_cache_store("test_city_xx", records)
        loaded = _pums_cache_lookup("test_city_xx")

        assert loaded is not None
        assert len(loaded["hincp"]) == 3
        np.testing.assert_allclose(loaded["hincp"], records["hincp"], atol=1.0)
        np.testing.assert_array_equal(loaded["agep"], records["agep"])
        np.testing.assert_array_equal(loaded["esr"], records["esr"])
        np.testing.assert_array_equal(loaded["wgtp"], records["wgtp"])

    def test_lookup_missing_returns_none(self, tmp_path, monkeypatch):
        test_db = tmp_path / "test_census2.duckdb"
        monkeypatch.setattr("src.census._CACHE_DB_PATH", test_db)
        assert _pums_cache_lookup("nonexistent_xx") is None
