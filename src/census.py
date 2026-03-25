"""
Census income data pipeline.

Fetches real *renter* household income distributions from the U.S. Census
Bureau's American Community Survey (ACS) 5-Year estimates.

Primary source: ACS PUMS (Public Use Microdata Sample) — individual household
records with income, age, employment status, and survey weights. Provides
exact income values and demographic filtering (no bracket interpolation).

Fallback source: ACS table B25118 (Tenure by Household Income — renter-occupied)
Used when PUMS data is unavailable for a city (no PUMA mapping).

API docs: https://www.census.gov/data/developers/data-sets/acs-5year.html

Usage:
    from src.census import get_city_incomes
    incomes = get_city_incomes("Sacramento, CA", n=5000, rng=np.random.default_rng(42))
    incomes = get_city_incomes("Sacramento, CA", n=5000, rng=rng, census_filter="labor_force")
"""

from __future__ import annotations

import json
import logging
import os
import urllib.error
import urllib.request
from pathlib import Path

import duckdb
import numpy as np
from numpy.typing import NDArray

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).parent.parent
_CACHE_DB_PATH = _PROJECT_ROOT / "data" / "census_income.duckdb"

# ACS 5-Year dataset year
_ACS_YEAR = 2022
_ACS_BASE_URL = f"https://api.census.gov/data/{_ACS_YEAR}/acs/acs5"
_PUMS_BASE_URL = f"https://api.census.gov/data/{_ACS_YEAR}/acs/acs5/pums"

# Table B25118: Tenure by Household Income in the Past 12 Months
# Variables 015–025 are the 11 *renter-occupied* income brackets.
_BRACKET_VARS = [f"B25118_{i:03d}E" for i in range(15, 26)]

# (lower_bound, upper_bound) for each renter bracket. None = open-ended.
_INCOME_BRACKETS: list[tuple[int, int | None]] = [
    (0, 5_000),           # B25118_015E  Less than $5,000
    (5_000, 10_000),      # B25118_016E  $5,000 to $9,999
    (10_000, 15_000),     # B25118_017E  $10,000 to $14,999
    (15_000, 20_000),     # B25118_018E  $15,000 to $19,999
    (20_000, 25_000),     # B25118_019E  $20,000 to $24,999
    (25_000, 35_000),     # B25118_020E  $25,000 to $34,999
    (35_000, 50_000),     # B25118_021E  $35,000 to $49,999
    (50_000, 75_000),     # B25118_022E  $50,000 to $74,999
    (75_000, 100_000),    # B25118_023E  $75,000 to $99,999
    (100_000, 150_000),   # B25118_024E  $100,000 to $149,999
    (150_000, None),      # B25118_025E  $150,000 or more — Pareto tail
]

# Pareto shape for the $150k+ renter tail (α ≈ 1.5 is standard for US income)
_PARETO_ALPHA = 1.5

# State abbreviation -> FIPS code
_STATE_FIPS = {
    "AL": "01", "AK": "02", "AZ": "04", "AR": "05", "CA": "06",
    "CO": "08", "CT": "09", "DE": "10", "DC": "11", "FL": "12",
    "GA": "13", "HI": "15", "ID": "16", "IL": "17", "IN": "18",
    "IA": "19", "KS": "20", "KY": "21", "LA": "22", "ME": "23",
    "MD": "24", "MA": "25", "MI": "26", "MN": "27", "MS": "28",
    "MO": "29", "MT": "30", "NE": "31", "NV": "32", "NH": "33",
    "NJ": "34", "NM": "35", "NY": "36", "NC": "37", "ND": "38",
    "OH": "39", "OK": "40", "OR": "41", "PA": "42", "PR": "72",
    "RI": "44", "SC": "45", "SD": "46", "TN": "47", "TX": "48",
    "UT": "49", "VT": "50", "VA": "51", "WA": "53", "WV": "54",
    "WI": "55", "WY": "56",
}

# ---------------------------------------------------------------------------
# PUMS: City → County PUMA codes (2020 vintage)
# ---------------------------------------------------------------------------

# Maps city keys to (state_fips, [puma_codes]).
# Sacramento County PUMAs from 2020 Census PUMA delineation files.
_CITY_COUNTY_PUMAS: dict[str, tuple[str, list[str]]] = {
    "sacramento_ca": ("06", [
        "07301", "07302", "07303", "07304", "07305", "07306",
        "07307", "07308", "07309", "07310", "07311", "07312",
    ]),
    "austin_tx": ("48", [
        "05301", "05302", "05303", "05304", "05305", "05306",
        "05307", "05308", "05309", "05310", "05311",
    ]),
    "denver_co": ("08", [
        "00801", "00802", "00803", "00804", "00805",
    ]),
    "seattle_wa": ("53", [
        "11601", "11602", "11603", "11604", "11605", "11606",
    ]),
    "portland_or": ("41", [
        "01301", "01302", "01303", "01304", "01305",
    ]),
    "phoenix_az": ("04", [
        "00101", "00102", "00103", "00104", "00105", "00106",
        "00107", "00108", "00109", "00110", "00111", "00112",
        "00113", "00114", "00115", "00116", "00117", "00118",
    ]),
    "minneapolis_mn": ("27", [
        "01001", "01002", "01003", "01004", "01005",
    ]),
}

# In-memory caches so DuckDB is only hit once per process.
_mem_cache: dict[str, NDArray[np.int64]] = {}
_pums_mem_cache: dict[str, dict[str, NDArray]] = {}


# ---------------------------------------------------------------------------
# DuckDB cache layer
# ---------------------------------------------------------------------------

_CACHE_SCHEMA = """\
CREATE TABLE IF NOT EXISTS income_distributions (
    city_key       TEXT PRIMARY KEY,
    city_name      TEXT,
    state          TEXT,
    state_fips     TEXT,
    place_fips     TEXT,
    bracket_counts TEXT,
    acs_year       INTEGER,
    fetched_at     TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS pums_records (
    city_key TEXT,
    hincp    REAL,
    agep     INTEGER,
    esr      INTEGER,
    wgtp     INTEGER,
    acs_year INTEGER,
    fetched_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
"""


def _get_cache_db() -> duckdb.DuckDBPyConnection:
    _CACHE_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = duckdb.connect(str(_CACHE_DB_PATH))
    conn.execute(_CACHE_SCHEMA)
    return conn


def _cache_lookup(city_key: str) -> NDArray[np.int64] | None:
    if not _CACHE_DB_PATH.exists():
        return None
    try:
        conn = duckdb.connect(str(_CACHE_DB_PATH), read_only=True)
    except duckdb.IOException:
        return None
    try:
        row = conn.execute(
            "SELECT bracket_counts FROM income_distributions WHERE city_key = ?",
            [city_key],
        ).fetchone()
        if row:
            logger.info("Census cache hit for '%s'", city_key)
            return np.array(json.loads(row[0]), dtype=np.int64)
        return None
    except duckdb.CatalogException:
        # Table doesn't exist yet
        return None
    finally:
        conn.close()


def _cache_store(
    city_key: str,
    city_name: str,
    state: str,
    state_fips: str,
    place_fips: str,
    counts: NDArray[np.int64],
) -> None:
    conn = _get_cache_db()
    try:
        conn.execute(
            """INSERT INTO income_distributions
               (city_key, city_name, state, state_fips, place_fips, bracket_counts, acs_year)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            [city_key, city_name, state, state_fips, place_fips,
             json.dumps(counts.tolist()), _ACS_YEAR],
        )
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# PUMS DuckDB cache
# ---------------------------------------------------------------------------

def _pums_cache_lookup(city_key: str) -> dict[str, NDArray] | None:
    if not _CACHE_DB_PATH.exists():
        return None
    try:
        conn = duckdb.connect(str(_CACHE_DB_PATH), read_only=True)
    except duckdb.IOException:
        return None
    try:
        rows = conn.execute(
            "SELECT hincp, agep, esr, wgtp FROM pums_records WHERE city_key = ?",
            [city_key],
        ).fetchall()
        if not rows:
            return None
        logger.info("PUMS cache hit for '%s' (%d records)", city_key, len(rows))
        arr = np.array(rows)
        return {
            "hincp": arr[:, 0].astype(np.float32),
            "agep": arr[:, 1].astype(np.int32),
            "esr": arr[:, 2].astype(np.int32),
            "wgtp": arr[:, 3].astype(np.int32),
        }
    except duckdb.CatalogException:
        return None
    finally:
        conn.close()


def _pums_cache_store(city_key: str, records: dict[str, NDArray]) -> None:
    conn = _get_cache_db()
    try:
        n = len(records["hincp"])
        for i in range(n):
            conn.execute(
                """INSERT INTO pums_records (city_key, hincp, agep, esr, wgtp, acs_year)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                [city_key,
                 float(records["hincp"][i]),
                 int(records["agep"][i]),
                 int(records["esr"][i]),
                 int(records["wgtp"][i]),
                 _ACS_YEAR],
            )
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Census API
# ---------------------------------------------------------------------------

def _parse_city(city_str: str) -> tuple[str, str]:
    """Parse 'City, ST' into (city_name, state_abbrev)."""
    parts = city_str.rsplit(",", 1)
    if len(parts) != 2:
        raise ValueError(
            f"City must be 'City, ST' format (e.g. 'Austin, TX'), got: {city_str!r}"
        )
    city_name = parts[0].strip()
    state = parts[1].strip().upper()
    if state not in _STATE_FIPS:
        raise ValueError(f"Unknown state abbreviation: {state!r}")
    return city_name, state


def _census_get(url: str) -> list[list[str]]:
    """HTTP GET against the Census API, returns parsed JSON rows."""
    api_key = os.environ.get("CENSUS_API_KEY", "")
    if api_key:
        sep = "&" if "?" in url else "?"
        url = f"{url}{sep}key={api_key}"

    log_url = url.split("key=")[0]  # strip key from logs
    logger.info("Census API GET %s", log_url)

    req = urllib.request.Request(url, headers={"User-Agent": "MARL-Housing-Sim/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:
        body = e.read().decode() if e.fp else ""
        raise RuntimeError(
            f"Census API HTTP {e.code}: {body}\nURL: {log_url}"
        ) from e
    except urllib.error.URLError as e:
        raise RuntimeError(f"Census API connection failed: {e.reason}") from e


def _fetch_income_distribution(
    state_fips: str, city_name: str,
) -> tuple[str, NDArray[np.int64]]:
    """Fetch B25118 renter income bracket counts for a city. Returns (place_fips, counts)."""
    vars_str = ",".join(["NAME"] + _BRACKET_VARS)
    url = f"{_ACS_BASE_URL}?get={vars_str}&for=place:*&in=state:{state_fips}"
    data = _census_get(url)

    headers = data[0]
    name_idx = headers.index("NAME")
    place_idx = headers.index("place")

    # Census place names look like "Austin city, Texas"
    city_lower = city_name.lower()
    matches = []
    for row in data[1:]:
        census_name = row[name_idx].lower()
        if census_name.startswith(city_lower + " ") or census_name == city_lower:
            matches.append(row)

    # Fallback: substring match
    if not matches:
        for row in data[1:]:
            if city_lower in row[name_idx].lower():
                matches.append(row)

    if not matches:
        examples = [row[name_idx] for row in data[1:6]]
        raise ValueError(
            f"City '{city_name}' not found in state FIPS {state_fips}. "
            f"Examples of available places: {examples}"
        )

    # Prefer exact "City city" form (Census convention)
    if len(matches) > 1:
        exact = [r for r in matches if r[name_idx].lower().startswith(city_lower + " city")]
        if exact:
            matches = exact
        if len(matches) > 1:
            logger.warning(
                "Multiple matches for '%s': %s — using first",
                city_name, [r[name_idx] for r in matches],
            )

    row = matches[0]
    place_fips = row[place_idx]
    var_indices = [headers.index(v) for v in _BRACKET_VARS]
    counts = np.array([int(row[i]) for i in var_indices], dtype=np.int64)

    logger.info(
        "Fetched income distribution for '%s' (FIPS %s-%s): %d households surveyed",
        row[name_idx], state_fips, place_fips, counts.sum(),
    )
    return place_fips, counts


# ---------------------------------------------------------------------------
# PUMS fetch
# ---------------------------------------------------------------------------

def _fetch_pums_records(
    state_fips: str, puma_codes: list[str],
) -> dict[str, NDArray]:
    """Fetch PUMS microdata for renter householders in given PUMAs.

    Queries ACS 5-Year PUMS API for individual household records, filtering
    to householders (SPORDER=1) who rent (TEN=3).

    Returns dict of arrays: hincp (float32), agep (int32), esr (int32), wgtp (int32).
    """
    all_rows: list[list[str]] = []
    # Chunk PUMAs into groups of 20 to stay within URL length limits
    chunk_size = 20
    for i in range(0, len(puma_codes), chunk_size):
        chunk = puma_codes[i : i + chunk_size]
        puma_str = ",".join(chunk)
        url = (
            f"{_PUMS_BASE_URL}?get=SERIALNO,HINCP,AGEP,TEN,ESR,WGTP,SPORDER"
            f"&for=state:{state_fips}&PUMA20={puma_str}"
        )
        data = _census_get(url)
        if not all_rows:
            # First chunk: save header
            headers = data[0]
            all_rows.extend(data[1:])
        else:
            all_rows.extend(data[1:])

    if not all_rows:
        raise RuntimeError(f"PUMS query returned no data for state {state_fips}")

    # Parse column indices
    hincp_idx = headers.index("HINCP")
    agep_idx = headers.index("AGEP")
    ten_idx = headers.index("TEN")
    esr_idx = headers.index("ESR")
    wgtp_idx = headers.index("WGTP")
    sporder_idx = headers.index("SPORDER")

    # Filter: householder (SPORDER=1) AND renter (TEN=3)
    hincp_list, agep_list, esr_list, wgtp_list = [], [], [], []
    for row in all_rows:
        if row[sporder_idx] != "1" or row[ten_idx] != "3":
            continue
        # HINCP can be missing/null — skip those records
        hincp_val = row[hincp_idx]
        if hincp_val is None or hincp_val == "":
            continue
        # ESR can be 'b' (not applicable, e.g. under 16) — map to 0
        esr_val = row[esr_idx]
        if esr_val is None or esr_val == "" or esr_val == "b":
            esr_val = "0"
        hincp_list.append(float(hincp_val))
        agep_list.append(int(row[agep_idx]))
        esr_list.append(int(esr_val))
        wgtp_list.append(int(row[wgtp_idx]))

    n_records = len(hincp_list)
    if n_records == 0:
        raise RuntimeError(
            f"PUMS query returned no renter householder records for state {state_fips}"
        )

    logger.info("Fetched %d PUMS renter householder records", n_records)
    return {
        "hincp": np.array(hincp_list, dtype=np.float32),
        "agep": np.array(agep_list, dtype=np.int32),
        "esr": np.array(esr_list, dtype=np.int32),
        "wgtp": np.array(wgtp_list, dtype=np.int32),
    }


# ---------------------------------------------------------------------------
# PUMS sampling
# ---------------------------------------------------------------------------

def _sample_from_pums(
    records: dict[str, NDArray],
    n: int,
    rng: np.random.Generator,
    census_filter: str = "working_age",
) -> NDArray[np.float32]:
    """Sample n yearly household incomes from PUMS microdata with demographic filtering.

    Filters:
        "working_age": age 18-64, income > 0 (removes elderly + zero-income noise)
        "labor_force": age 18-64, in labor force (ESR 1-5)
        "all": no filtering (equivalent to B25118 coverage)
    """
    hincp = records["hincp"]
    agep = records["agep"]
    esr = records["esr"]
    wgtp = records["wgtp"]

    if census_filter == "working_age":
        mask = (agep >= 18) & (agep <= 64) & (hincp > 0)
    elif census_filter == "labor_force":
        mask = (agep >= 18) & (agep <= 64) & (esr >= 1) & (esr <= 5)
    elif census_filter == "all":
        mask = np.ones(len(hincp), dtype=np.bool_)
    else:
        raise ValueError(f"Unknown census_filter: {census_filter!r}")

    filtered_hincp = hincp[mask]
    filtered_wgtp = wgtp[mask].astype(np.float64)

    if len(filtered_hincp) == 0:
        raise ValueError(
            f"PUMS filter '{census_filter}' excluded all records "
            f"({len(hincp)} total before filtering)"
        )

    # Normalize weights to probabilities
    weight_sum = filtered_wgtp.sum()
    if weight_sum <= 0:
        raise ValueError("PUMS weights sum to zero after filtering")
    probs = filtered_wgtp / weight_sum

    # Weighted sampling with replacement
    indices = rng.choice(len(filtered_hincp), size=n, p=probs, replace=True)
    return filtered_hincp[indices].astype(np.float32)


# ---------------------------------------------------------------------------
# B25118 sampling (fallback)
# ---------------------------------------------------------------------------

def _sample_from_brackets(
    counts: NDArray[np.int64],
    n: int,
    rng: np.random.Generator,
) -> NDArray[np.float32]:
    """Sample n individual yearly incomes from renter bracket distribution.

    Closed brackets: uniform within [lower, upper).
    Top bracket ($150k+): Pareto(alpha=1.5, xm=150_000).
    """
    total = counts.sum()
    if total == 0:
        raise ValueError("Income distribution has zero total households")

    probs = counts.astype(np.float64) / total
    bracket_idx = rng.choice(len(_INCOME_BRACKETS), size=n, p=probs)

    incomes = np.empty(n, dtype=np.float64)
    for i, (lo, hi) in enumerate(_INCOME_BRACKETS):
        mask = bracket_idx == i
        count = int(mask.sum())
        if count == 0:
            continue
        if hi is not None:
            incomes[mask] = rng.uniform(lo, hi, count)
        else:
            # Pareto tail: X = xm * (U^{-1/alpha}), E[X] ~ alpha*xm/(alpha-1)
            incomes[mask] = (rng.pareto(_PARETO_ALPHA, count) + 1) * lo

    return incomes.astype(np.float32)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def get_city_incomes(
    city: str,
    n: int,
    rng: np.random.Generator,
    *,
    census_filter: str = "working_age",
) -> NDArray[np.float32]:
    """Sample *n* yearly household incomes from a real city's distribution.

    Primary path: PUMS microdata with demographic filtering.
    Fallback path: B25118 bracket interpolation (if city has no PUMA mapping).

    Lookup order: in-memory cache -> DuckDB cache -> Census API.
    Subsequent calls (even across resets) only re-sample; no I/O.

    Args:
        city: "City, ST" format (e.g. "Sacramento, CA").
        n: How many incomes to draw.
        rng: NumPy Generator for reproducible sampling.
        census_filter: Demographic filter for PUMS data.
            "working_age" (default): age 18-64, income > 0
            "labor_force": age 18-64, in labor force (ESR 1-5)
            "all": no filtering

    Returns:
        (n,) float32 array of yearly household incomes.
    """
    city_name, state = _parse_city(city)
    city_key = f"{city_name.lower()}_{state.lower()}"

    # --- PUMS path (preferred) ---
    if city_key in _CITY_COUNTY_PUMAS:
        # 1. In-memory cache
        if city_key not in _pums_mem_cache:
            # 2. DuckDB cache
            records = _pums_cache_lookup(city_key)
            if records is None:
                # 3. Census PUMS API
                state_fips, puma_codes = _CITY_COUNTY_PUMAS[city_key]
                try:
                    logger.info(
                        "Fetching PUMS data for %s, %s (%d PUMAs)...",
                        city_name, state, len(puma_codes),
                    )
                    records = _fetch_pums_records(state_fips, puma_codes)
                    _pums_cache_store(city_key, records)
                    logger.info(
                        "Cached %d PUMS records for %s, %s",
                        len(records["hincp"]), city_name, state,
                    )
                except (RuntimeError, urllib.error.URLError) as exc:
                    logger.warning(
                        "PUMS fetch failed for %s, %s: %s — falling back to B25118",
                        city_name, state, exc,
                    )
                    return _fallback_acs(city_key, city_name, state, n, rng)
            _pums_mem_cache[city_key] = records

        return _sample_from_pums(_pums_mem_cache[city_key], n, rng, census_filter)

    # --- B25118 fallback (city not in PUMA lookup) ---
    logger.warning(
        "No PUMA mapping for '%s' — using B25118 bracket interpolation "
        "(census_filter ignored)",
        city,
    )
    return _fallback_acs(city_key, city_name, state, n, rng)


def _fallback_acs(
    city_key: str,
    city_name: str,
    state: str,
    n: int,
    rng: np.random.Generator,
) -> NDArray[np.float32]:
    """B25118 bracket-based income sampling (original pipeline)."""
    if city_key not in _mem_cache:
        counts = _cache_lookup(city_key)
        if counts is None:
            state_fips = _STATE_FIPS[state]
            logger.info("Fetching income data for %s, %s from Census Bureau...", city_name, state)
            place_fips, counts = _fetch_income_distribution(state_fips, city_name)
            _cache_store(city_key, city_name, state, state_fips, place_fips, counts)
            logger.info(
                "Cached income distribution for %s, %s (%d households)",
                city_name, state, int(counts.sum()),
            )
        _mem_cache[city_key] = counts

    return _sample_from_brackets(_mem_cache[city_key], n, rng)
