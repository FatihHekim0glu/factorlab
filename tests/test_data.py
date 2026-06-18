from __future__ import annotations

import sys
import types
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import factorlab
from factorlab import data as data_module

# ---------------------------------------------------------------------------
# Existing pre-mock-era tests (kept verbatim).
# ---------------------------------------------------------------------------


def test_resample_to_monthly() -> None:
    """Compounded monthly resampling equals ``(1 + r).resample('ME').prod() - 1``."""
    rng = np.random.default_rng(7)
    idx = pd.date_range("2022-01-03", periods=400, freq="B")
    daily = pd.Series(rng.normal(0.0005, 0.01, size=len(idx)), index=idx, name="r")
    expected = (1.0 + daily).resample("ME").prod() - 1.0
    actual = factorlab.resample_to_monthly(daily)
    common = expected.index.intersection(actual.index)
    assert len(common) > 0
    np.testing.assert_allclose(
        actual.loc[common].to_numpy(),
        expected.loc[common].to_numpy(),
        rtol=1e-10,
        atol=1e-12,
    )


def test_compute_excess_returns_aligns() -> None:
    """Excess returns inner-align on the index and subtract elementwise."""
    idx_a = pd.date_range("2023-01-31", periods=6, freq="ME")
    idx_b = pd.date_range("2023-03-31", periods=6, freq="ME")
    asset = pd.Series([0.01, 0.02, -0.005, 0.015, 0.0, -0.01], index=idx_a, name="A")
    rf = pd.Series([0.002] * 6, index=idx_b, name="rf")
    out = factorlab.compute_excess_returns(asset, rf)
    common = idx_a.intersection(idx_b)
    assert list(out.index) == list(common)
    np.testing.assert_allclose(
        out.to_numpy(),
        (asset.loc[common] - rf.loc[common]).to_numpy(),
        rtol=1e-12,
    )


# ---------------------------------------------------------------------------
# Helpers for installing a fake ``pandas_datareader`` / ``yfinance`` in
# ``sys.modules`` so the loader's inner ``import`` statements resolve to the
# stub instead of hitting the network.
# ---------------------------------------------------------------------------


def _install_fake_pdr(monkeypatch: pytest.MonkeyPatch, datareader):
    """Insert a fake ``pandas_datareader.data`` exposing ``DataReader``.

    Also disables the direct-CSV loader so tests force the pandas_datareader
    fallback path. (The library tries direct CSV first as of round 3.)
    """
    fake_pkg = types.ModuleType("pandas_datareader")
    fake_data = types.ModuleType("pandas_datareader.data")
    fake_data.DataReader = datareader
    fake_pkg.data = fake_data
    monkeypatch.setitem(sys.modules, "pandas_datareader", fake_pkg)
    monkeypatch.setitem(sys.modules, "pandas_datareader.data", fake_data)

    # Make the direct-CSV primary path raise so the fallback (pandas_datareader)
    # is exercised. Tests written before the direct-CSV loader assumed pdr
    # was primary; preserve that contract.
    def _csv_fails(_dataset: str):
        raise RuntimeError("direct CSV disabled in unit tests")

    monkeypatch.setattr("factorlab.data._download_ff_csv", _csv_fails)


def _install_fake_yfinance(monkeypatch: pytest.MonkeyPatch, downloader):
    """Insert a fake ``yfinance`` module exposing ``download``."""
    fake = types.ModuleType("yfinance")
    fake.download = downloader
    monkeypatch.setitem(sys.modules, "yfinance", fake)


def _install_fake_curl_cffi(monkeypatch: pytest.MonkeyPatch):
    """Insert a fake ``curl_cffi.requests`` so ``Session(impersonate=...)`` works."""
    fake_pkg = types.ModuleType("curl_cffi")
    fake_requests = types.ModuleType("curl_cffi.requests")

    class _FakeSession:
        def __init__(self, impersonate: str | None = None) -> None:
            self.impersonate = impersonate

    fake_requests.Session = _FakeSession
    fake_pkg.requests = fake_requests
    monkeypatch.setitem(sys.modules, "curl_cffi", fake_pkg)
    monkeypatch.setitem(sys.modules, "curl_cffi.requests", fake_requests)


def _ff_dict_factory(start_date: str, n: int = 36) -> dict:
    """Build a fake Ken French response: ``{0: monthly_df, 1: annual_df}``."""
    idx = pd.period_range(start=start_date, periods=n, freq="M")
    df0 = pd.DataFrame(
        {
            "Mkt-RF": np.linspace(1.0, 2.0, n),
            "SMB   ": np.linspace(0.5, 0.6, n),  # trailing space deliberately
            "HML": np.linspace(-0.5, 0.5, n),
            "RF": np.linspace(0.1, 0.2, n),
        },
        index=idx,
    )
    # Inject a missing-data sentinel into row 0 for the conversion test.
    df0.iloc[0, 0] = -99.99
    df0.iloc[0, 2] = -999.0
    df1 = pd.DataFrame({"annual": [1, 2, 3]})
    return {0: df0, 1: df1}


# ---------------------------------------------------------------------------
# load_ff_factors
# ---------------------------------------------------------------------------


def test_load_ff_factors_rejects_unknown_dataset(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unknown Ken French dataset"):
        data_module.load_ff_factors("NOT_A_DATASET", cache_dir=tmp_path)


def test_load_ff_factors_fetches_and_writes_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """First call hits the (mocked) network, then writes a parquet cache."""
    calls: list[tuple] = []

    def fake_datareader(name, source, start=None, end=None):
        calls.append((name, source, start, end))
        return _ff_dict_factory("2020-01")

    _install_fake_pdr(monkeypatch, fake_datareader)

    out = data_module.load_ff_factors(
        "F-F_Research_Data_Factors",
        start="2020-01-01",
        end="2022-12-31",
        cache_dir=tmp_path,
    )
    assert isinstance(out, pd.DataFrame)
    assert isinstance(out.index, pd.DatetimeIndex)
    # -99.99 sentinel must become NaN *before* the /100 divide.
    assert np.isnan(out["Mkt-RF"].iloc[0])
    assert np.isnan(out["HML"].iloc[0])
    # Non-sentinel values were divided by 100.
    np.testing.assert_allclose(out["RF"].iloc[-1], 0.2 / 100.0)
    # Cache should now exist on disk.
    cache_file = tmp_path / "famafrench" / "F-F_Research_Data_Factors_monthly.parquet"
    assert cache_file.exists()
    assert len(calls) == 1


def test_load_ff_factors_uses_fresh_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A fresh on-disk cache short-circuits the network call entirely."""
    # Hand-write a fresh cache so the loader prefers it.
    cache_root = tmp_path / "famafrench"
    cache_root.mkdir(parents=True)
    today = pd.Timestamp.today().normalize()
    idx = pd.date_range(end=today, periods=10, freq="ME")
    cached_df = pd.DataFrame({"Mkt-RF": np.arange(10, dtype=float)}, index=idx)
    cached_df.to_parquet(cache_root / "F-F_Research_Data_Factors_monthly.parquet")

    def boom(*a, **kw):  # pragma: no cover - must not be called
        raise AssertionError("Network must not be touched when cache is fresh.")

    _install_fake_pdr(monkeypatch, boom)
    out = data_module.load_ff_factors(
        "F-F_Research_Data_Factors", start="2000-01-01", cache_dir=tmp_path
    )
    assert not out.empty
    assert "Mkt-RF" in out.columns


def test_load_ff_factors_stale_cache_refetches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Stale cache (last obs older than freshness window) triggers a refetch."""
    cache_root = tmp_path / "famafrench"
    cache_root.mkdir(parents=True)
    # Stale: last obs is over a year old.
    stale_idx = pd.date_range("2010-01-31", periods=5, freq="ME")
    pd.DataFrame({"Mkt-RF": [0.0] * 5}, index=stale_idx).to_parquet(
        cache_root / "F-F_Research_Data_Factors_monthly.parquet"
    )
    calls: list[str] = []

    def fake_datareader(name, source, start=None, end=None):
        calls.append(name)
        return _ff_dict_factory("2020-01")

    _install_fake_pdr(monkeypatch, fake_datareader)
    data_module.load_ff_factors("F-F_Research_Data_Factors", cache_dir=tmp_path)
    assert calls == ["F-F_Research_Data_Factors"]


def test_load_ff_factors_corrupt_cache_warns_and_refetches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cache file that fails to read triggers a warning + refetch."""
    cache_root = tmp_path / "famafrench"
    cache_root.mkdir(parents=True)
    (cache_root / "F-F_Research_Data_Factors_monthly.parquet").write_bytes(b"not parquet")

    def fake_datareader(name, source, start=None, end=None):
        return _ff_dict_factory("2020-01")

    _install_fake_pdr(monkeypatch, fake_datareader)
    with pytest.warns(UserWarning, match="Failed to read cache"):
        out = data_module.load_ff_factors("F-F_Research_Data_Factors", cache_dir=tmp_path)
    assert not out.empty


def test_load_ff_factors_cache_write_failure_warns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A write failure surfaces as a warning but data is still returned."""

    def fake_datareader(name, source, start=None, end=None):
        return _ff_dict_factory("2020-01")

    _install_fake_pdr(monkeypatch, fake_datareader)

    original_to_parquet = pd.DataFrame.to_parquet

    def angry_to_parquet(self, path, *a, **kw):
        if isinstance(path, Path) and "famafrench" in str(path):
            raise OSError("disk full")
        return original_to_parquet(self, path, *a, **kw)

    monkeypatch.setattr(pd.DataFrame, "to_parquet", angry_to_parquet)
    with pytest.warns(UserWarning, match="Failed to write cache"):
        out = data_module.load_ff_factors("F-F_Research_Data_Factors", cache_dir=tmp_path)
    assert not out.empty


def test_load_ff_factors_unexpected_response_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An unexpected response shape from Ken French is reported."""

    def fake_datareader(name, source, start=None, end=None):
        return {"weird": "shape"}

    _install_fake_pdr(monkeypatch, fake_datareader)
    with pytest.raises(RuntimeError, match="Unexpected response shape"):
        data_module.load_ff_factors("F-F_Research_Data_Factors", cache_dir=tmp_path)


def test_load_ff_factors_missing_extra_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If both the direct CSV loader and ``pandas_datareader`` fail, an
    ImportError with the ``[data]`` install hint is raised."""

    # Block the direct-CSV primary path (network) and the fallback import.
    def _csv_fails(_dataset: str):
        raise RuntimeError("direct CSV disabled in unit tests")

    monkeypatch.setattr("factorlab.data._download_ff_csv", _csv_fails)
    monkeypatch.setitem(sys.modules, "pandas_datareader", None)
    with pytest.raises(ImportError, match="factorlab\\[data\\]"):
        data_module.load_ff_factors("F-F_Research_Data_Factors", cache_dir=tmp_path)


# ---------------------------------------------------------------------------
# load_momentum_factor
# ---------------------------------------------------------------------------


def test_load_momentum_factor_invalid_frequency(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="frequency must be"):
        data_module.load_momentum_factor(frequency="weekly", cache_dir=tmp_path)


def test_load_momentum_factor_strips_whitespace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ken French ships ``"Mom   "``; the loader strips it to ``"Mom"``."""
    idx = pd.period_range("2020-01", periods=12, freq="M")
    df0 = pd.DataFrame({"Mom   ": np.linspace(1.0, 2.0, 12)}, index=idx)

    def fake_datareader(name, source, start=None, end=None):
        return {0: df0}

    _install_fake_pdr(monkeypatch, fake_datareader)
    out = data_module.load_momentum_factor(cache_dir=tmp_path)
    assert out.name == "Mom"
    assert isinstance(out, pd.Series)
    assert not out.empty


def test_load_momentum_factor_fallback_first_column(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If no ``"Mom"`` column exists, fall back to the first column."""
    idx = pd.period_range("2020-01", periods=6, freq="M")
    df0 = pd.DataFrame({"weird_label": np.arange(6, dtype=float)}, index=idx)

    def fake_datareader(name, source, start=None, end=None):
        return {0: df0}

    _install_fake_pdr(monkeypatch, fake_datareader)
    out = data_module.load_momentum_factor(cache_dir=tmp_path)
    assert out.name == "Mom"
    assert len(out) == 6


# ---------------------------------------------------------------------------
# load_returns
# ---------------------------------------------------------------------------


def _yf_frame(start: str, n: int, ticker: str = "AAPL") -> pd.DataFrame:
    idx = pd.date_range(start=start, periods=n, freq="B")
    return pd.DataFrame({"Close": np.linspace(100.0, 110.0, n)}, index=idx)


def test_load_returns_invalid_source(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="source must be"):
        data_module.load_returns("AAPL", source="bloomberg", cache_dir=tmp_path)


def test_load_returns_empty_tickers(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="non-empty"):
        data_module.load_returns([], cache_dir=tmp_path)


def test_load_returns_single_string_ticker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Passing a bare string yields a single-column DataFrame."""

    def fake_download(ticker, start=None, end=None, **kwargs):
        return _yf_frame("2024-01-02", 10, ticker)

    _install_fake_yfinance(monkeypatch, fake_download)
    _install_fake_curl_cffi(monkeypatch)
    out = data_module.load_returns("AAPL", start="2024-01-01", end="2024-12-31", cache_dir=tmp_path)
    assert isinstance(out, pd.DataFrame)
    assert list(out.columns) == ["AAPL"]
    assert len(out) > 0


def test_load_returns_list_of_tickers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_download(ticker, start=None, end=None, **kwargs):
        return _yf_frame("2024-01-02", 10, ticker)

    _install_fake_yfinance(monkeypatch, fake_download)
    _install_fake_curl_cffi(monkeypatch)
    out = data_module.load_returns(
        ["AAPL", "MSFT"], start="2024-01-01", end="2024-12-31", cache_dir=tmp_path
    )
    assert list(out.columns) == ["AAPL", "MSFT"]


def test_load_returns_yfinance_missing_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "yfinance", None)
    with pytest.raises(ImportError, match="factorlab\\[data\\]"):
        data_module.load_returns("AAPL", cache_dir=tmp_path)


def test_load_returns_curl_cffi_missing_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_fake_yfinance(monkeypatch, lambda *a, **kw: pd.DataFrame())
    monkeypatch.setitem(sys.modules, "curl_cffi", None)
    monkeypatch.setitem(sys.modules, "curl_cffi.requests", None)
    with pytest.raises(ImportError, match="factorlab\\[data\\]"):
        data_module.load_returns("AAPL", cache_dir=tmp_path)


def test_load_returns_rate_limit_falls_back_to_stooq(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A ``YFRateLimitError`` triggers a warning and a Stooq fallback fetch."""

    class YFRateLimitError(Exception):
        pass

    def angry_download(ticker, **kwargs):
        raise YFRateLimitError("rate limited")

    _install_fake_yfinance(monkeypatch, angry_download)
    _install_fake_curl_cffi(monkeypatch)

    def fake_pdr(ticker, source, start=None, end=None):
        idx = pd.date_range("2024-01-02", periods=8, freq="B")
        return pd.DataFrame({"Close": np.linspace(50.0, 55.0, 8)}, index=idx)

    _install_fake_pdr(monkeypatch, fake_pdr)
    with pytest.warns(UserWarning, match="rate-limited"):
        out = data_module.load_returns(
            "AAPL", start="2024-01-01", end="2024-12-31", cache_dir=tmp_path
        )
    assert "AAPL" in out.columns
    assert len(out) > 0


def test_load_returns_empty_yf_falls_back_to_stooq(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An empty yfinance response triggers a warning and Stooq fallback."""

    def empty_download(*a, **kw):
        return pd.DataFrame()

    _install_fake_yfinance(monkeypatch, empty_download)
    _install_fake_curl_cffi(monkeypatch)

    def fake_pdr(ticker, source, start=None, end=None):
        idx = pd.date_range("2024-01-02", periods=8, freq="B")
        return pd.DataFrame({"Close": np.linspace(20.0, 25.0, 8)}, index=idx)

    _install_fake_pdr(monkeypatch, fake_pdr)
    with pytest.warns(UserWarning, match="no data"):
        out = data_module.load_returns(
            "AAPL", start="2024-01-01", end="2024-12-31", cache_dir=tmp_path
        )
    assert "AAPL" in out.columns


def test_load_returns_stooq_source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Setting ``source='stooq'`` bypasses yfinance entirely."""

    def fake_pdr(ticker, source, start=None, end=None):
        assert source == "stooq"
        idx = pd.date_range("2024-01-02", periods=6, freq="B")
        return pd.DataFrame({"Close": np.linspace(10.0, 12.0, 6)}, index=idx)

    _install_fake_pdr(monkeypatch, fake_pdr)
    out = data_module.load_returns(
        "AAPL",
        source="stooq",
        start="2024-01-01",
        end="2024-12-31",
        cache_dir=tmp_path,
    )
    assert "AAPL" in out.columns


def test_load_returns_uses_cache_when_recent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If the cache already covers up through yesterday, no fetch happens."""
    cache_root = tmp_path / "prices" / "yfinance"
    cache_root.mkdir(parents=True)
    today = pd.Timestamp.today().normalize()
    idx = pd.date_range(end=today, periods=20, freq="B")
    pd.DataFrame({"price": np.linspace(100.0, 120.0, 20)}, index=idx).to_parquet(
        cache_root / "AAPL.parquet"
    )

    def boom(*a, **kw):  # pragma: no cover
        raise AssertionError("Should not fetch - cache covers through yesterday.")

    _install_fake_yfinance(monkeypatch, boom)
    _install_fake_curl_cffi(monkeypatch)
    out = data_module.load_returns("AAPL", start="2024-01-01", cache_dir=tmp_path)
    assert "AAPL" in out.columns


def test_load_returns_incremental_tail_fetch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stale cache triggers an incremental tail fetch from last+1 day."""
    cache_root = tmp_path / "prices" / "yfinance"
    cache_root.mkdir(parents=True)
    # Old cache.
    idx = pd.date_range("2020-01-02", periods=10, freq="B")
    pd.DataFrame({"price": np.linspace(50.0, 60.0, 10)}, index=idx).to_parquet(
        cache_root / "AAPL.parquet"
    )
    fetch_args: list[dict] = []

    def fake_download(ticker, start=None, end=None, **kwargs):
        fetch_args.append({"ticker": ticker, "start": start, "end": end})
        idx2 = pd.date_range("2020-01-20", periods=5, freq="B")
        return pd.DataFrame({"Close": np.linspace(70.0, 75.0, 5)}, index=idx2)

    _install_fake_yfinance(monkeypatch, fake_download)
    _install_fake_curl_cffi(monkeypatch)
    out = data_module.load_returns("AAPL", start="2020-01-01", end="2020-12-31", cache_dir=tmp_path)
    assert "AAPL" in out.columns
    # Fetch start should be after the last cached date.
    assert fetch_args[0]["start"] > "2020-01-15"


def test_load_returns_live_fetch_failure_uses_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If fetch fails but cache exists, fall back to cache with a warning."""
    cache_root = tmp_path / "prices" / "yfinance"
    cache_root.mkdir(parents=True)
    idx = pd.date_range("2020-01-02", periods=10, freq="B")
    pd.DataFrame({"price": np.linspace(50.0, 60.0, 10)}, index=idx).to_parquet(
        cache_root / "AAPL.parquet"
    )

    def angry_download(*a, **kw):
        raise RuntimeError("network down")

    _install_fake_yfinance(monkeypatch, angry_download)
    _install_fake_curl_cffi(monkeypatch)

    def angry_pdr(*a, **kw):
        raise RuntimeError("stooq also down")

    _install_fake_pdr(monkeypatch, angry_pdr)
    with pytest.warns(UserWarning, match="Live fetch failed"):
        out = data_module.load_returns(
            "AAPL", start="2020-01-01", end="2020-12-31", cache_dir=tmp_path
        )
    assert "AAPL" in out.columns


def test_load_returns_multiindex_columns(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """yfinance returns multi-index columns for single ticker; loader collapses."""
    idx = pd.date_range("2024-01-02", periods=8, freq="B")
    df = pd.DataFrame(
        {
            ("Close", "AAPL"): np.linspace(100.0, 110.0, 8),
            ("Volume", "AAPL"): np.linspace(1e6, 2e6, 8),
        },
        index=idx,
    )
    df.columns = pd.MultiIndex.from_tuples(df.columns)

    def fake_download(*a, **kw):
        return df

    _install_fake_yfinance(monkeypatch, fake_download)
    _install_fake_curl_cffi(monkeypatch)
    out = data_module.load_returns("AAPL", start="2024-01-01", end="2024-12-31", cache_dir=tmp_path)
    assert "AAPL" in out.columns
    assert len(out) > 0


# ---------------------------------------------------------------------------
# compute_excess_returns
# ---------------------------------------------------------------------------


def test_compute_excess_returns_rejects_non_series() -> None:
    idx = pd.date_range("2024-01-31", periods=3, freq="ME")
    ret = pd.Series([0.01, 0.02, 0.03], index=idx)
    with pytest.raises(TypeError, match="must be a pandas Series"):
        data_module.compute_excess_returns(ret, rf=[0.001, 0.001, 0.001])  # type: ignore[arg-type]


def test_compute_excess_returns_no_overlap_raises() -> None:
    a = pd.Series([0.01, 0.02], index=pd.date_range("2024-01-31", periods=2, freq="ME"))
    rf = pd.Series([0.001], index=pd.date_range("2030-01-31", periods=1, freq="ME"))
    with pytest.raises(ValueError, match="No overlap"):
        data_module.compute_excess_returns(a, rf)


def test_compute_excess_returns_dataframe_input() -> None:
    idx = pd.date_range("2024-01-31", periods=4, freq="ME")
    df = pd.DataFrame({"A": [0.01, 0.02, 0.03, 0.04], "B": [0.0, 0.01, 0.02, 0.0]}, index=idx)
    rf = pd.Series([0.002] * 4, index=idx)
    out = data_module.compute_excess_returns(df, rf)
    assert isinstance(out, pd.DataFrame)
    np.testing.assert_allclose(out["A"].to_numpy(), df["A"].to_numpy() - 0.002)


# ---------------------------------------------------------------------------
# build_factor_set
# ---------------------------------------------------------------------------


def test_build_factor_set_invalid_model(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unknown model preset"):
        data_module.build_factor_set(model="XYZ", cache_dir=tmp_path)


def test_build_factor_set_invalid_frequency(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="frequency must be"):
        data_module.build_factor_set(model="FF3", frequency="weekly", cache_dir=tmp_path)


def _ff5_dict(n: int = 24) -> dict:
    idx = pd.period_range("2020-01", periods=n, freq="M")
    return {
        0: pd.DataFrame(
            {
                "Mkt-RF": np.linspace(1.0, 1.5, n),
                "SMB": np.linspace(0.2, 0.3, n),
                "HML": np.linspace(-0.3, 0.3, n),
                "RMW": np.linspace(0.1, 0.2, n),
                "CMA": np.linspace(0.05, 0.15, n),
                "RF": np.linspace(0.1, 0.2, n),
            },
            index=idx,
        )
    }


def _ff3_dict(n: int = 24) -> dict:
    idx = pd.period_range("2020-01", periods=n, freq="M")
    return {
        0: pd.DataFrame(
            {
                "Mkt-RF": np.linspace(1.0, 1.5, n),
                "SMB": np.linspace(0.2, 0.3, n),
                "HML": np.linspace(-0.3, 0.3, n),
                "RF": np.linspace(0.1, 0.2, n),
            },
            index=idx,
        )
    }


def _mom_dict(n: int = 24) -> dict:
    idx = pd.period_range("2020-01", periods=n, freq="M")
    return {0: pd.DataFrame({"Mom   ": np.linspace(0.0, 0.5, n)}, index=idx)}


@pytest.mark.parametrize(
    "model,expected_cols",
    [
        ("CAPM", ["Mkt-RF", "RF"]),
        ("FF3", ["Mkt-RF", "SMB", "HML"]),
        ("FF5", ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF"]),
        ("Carhart4", ["Mkt-RF", "SMB", "HML", "Mom"]),
        ("FF6", ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom", "RF"]),
    ],
)
def test_build_factor_set_each_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model: str, expected_cols: list[str]
) -> None:
    """Every preset returns its declared column set in the right order."""

    def fake_datareader(name, source, start=None, end=None):
        if "5_Factors" in name:
            return _ff5_dict()
        if "Momentum" in name:
            return _mom_dict()
        return _ff3_dict()

    _install_fake_pdr(monkeypatch, fake_datareader)
    out = data_module.build_factor_set(model=model, cache_dir=tmp_path)
    assert list(out.columns) == expected_cols
    assert not out.empty


def test_build_factor_set_inner_join_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When momentum and base have mismatched indices, inner-join drops rows + warns."""

    def fake_datareader(name, source, start=None, end=None):
        if "Momentum" in name:
            # Shorter momentum series → drops rows from base.
            idx = pd.period_range("2020-01", periods=10, freq="M")
            return {0: pd.DataFrame({"Mom": np.linspace(0.0, 0.5, 10)}, index=idx)}
        # Base has 24 rows.
        return _ff3_dict(n=24)

    _install_fake_pdr(monkeypatch, fake_datareader)
    with warnings.catch_warnings(record=True) as wlog:
        warnings.simplefilter("always")
        out = data_module.build_factor_set(model="Carhart4", cache_dir=tmp_path)
    assert any("inner-join dropped" in str(w.message) for w in wlog)
    assert len(out) == 10


def test_build_factor_set_missing_column_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If Ken French source lacks an expected column, raise RuntimeError."""

    def fake_datareader(name, source, start=None, end=None):
        # Return a frame missing the "HML" column the preset wants.
        idx = pd.period_range("2020-01", periods=12, freq="M")
        return {0: pd.DataFrame({"Mkt-RF": np.zeros(12), "SMB": np.zeros(12)}, index=idx)}

    _install_fake_pdr(monkeypatch, fake_datareader)
    with pytest.raises(RuntimeError, match="missing expected columns"):
        data_module.build_factor_set(model="FF3", cache_dir=tmp_path)


# ---------------------------------------------------------------------------
# resample_to_monthly
# ---------------------------------------------------------------------------


def test_resample_to_monthly_dataframe_input() -> None:
    idx = pd.date_range("2024-01-02", periods=120, freq="B")
    df = pd.DataFrame(
        {"A": np.linspace(-0.01, 0.01, 120), "B": np.linspace(0.0, 0.02, 120)},
        index=idx,
    )
    out = data_module.resample_to_monthly(df)
    assert isinstance(out, pd.DataFrame)
    assert list(out.columns) == ["A", "B"]
    assert isinstance(out.index, pd.DatetimeIndex)


def test_resample_to_monthly_rejects_non_datetime_index() -> None:
    s = pd.Series([0.01, 0.02, 0.03], index=[1, 2, 3])
    with pytest.raises(TypeError, match="DatetimeIndex"):
        data_module.resample_to_monthly(s)
