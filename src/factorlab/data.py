"""Data loaders for Fama-French factor returns and asset prices.

Factor returns come from Ken French's data library via
``pandas_datareader``; asset prices come from yfinance (with a Stooq
fallback). All returns are normalised to **decimal** internally — Ken
French CSVs ship in percent and are converted at ingest.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd

from factorlab._constants import FF_DATASETS, MODEL_PRESETS

__all__ = [
    "build_factor_set",
    "compute_excess_returns",
    "load_ff_factors",
    "load_momentum_factor",
    "load_returns",
    "resample_to_monthly",
]

_DATA_EXTRA_HINT = "Install with `pip install factorlab[data]` to enable price fetching."
_CACHE_STALE_DAYS = 30


def _default_cache_dir(cache_dir: str | Path | None) -> Path:
    """Resolve cache directory, defaulting to ``~/.cache/factorlab``."""
    if cache_dir is None:
        return Path.home() / ".cache" / "factorlab"
    return Path(cache_dir)


def _normalize_ff_index(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce a Ken French frame to a tz-naive DatetimeIndex at period-end."""
    idx = df.index
    if isinstance(idx, pd.PeriodIndex):
        df = df.copy()
        df.index = idx.to_timestamp(how="end").normalize()
    elif not isinstance(idx, pd.DatetimeIndex):
        df = df.copy()
        df.index = pd.to_datetime(df.index)
    return df


def _cache_is_fresh(df: pd.DataFrame) -> bool:
    """Return ``True`` if the cached frame's last date is within the freshness window."""
    if df.empty:
        return False
    last = pd.Timestamp(df.index.max()).normalize()
    today = pd.Timestamp.today().normalize()
    return (today - last).days < _CACHE_STALE_DAYS


def load_ff_factors(
    dataset: str,
    start: str = "2000-01-01",
    end: str | None = None,
    frequency: str = "monthly",
    cache_dir: str | Path | None = None,
) -> pd.DataFrame:
    """Load a Fama-French dataset from Ken French's online data library.

    Returns values in **decimal** (Ken French ships percent; the loader divides
    by 100 at ingest). The annual summary table that ``pandas_datareader``
    bundles in its return dict is dropped — only ``df[0]`` is returned.

    Args:
        dataset: Ken French dataset code (must be in the supported whitelist).
        start: ISO-formatted start date, inclusive. Defaults to ``"2000-01-01"``.
        end: ISO-formatted end date, inclusive. ``None`` fetches through today.
        frequency: ``"monthly"`` or ``"daily"``. Used only to annotate the cache
            filename; the dataset code itself encodes the true frequency.
        cache_dir: Root cache directory. Defaults to ``~/.cache/factorlab``.

    Returns:
        DataFrame indexed by tz-naive DatetimeIndex (month-end for monthly,
        trading-day date for daily), all numeric columns in decimal.

    Raises:
        ValueError: If ``dataset`` is not in the supported whitelist.
        ImportError: If the ``[data]`` extra is not installed.

    Example:
        >>> ff3 = load_ff_factors("F-F_Research_Data_Factors", start="2010-01-01")
        >>> ff3.head()  # doctest: +SKIP
    """
    if dataset not in FF_DATASETS:
        raise ValueError(
            f"Unknown Ken French dataset {dataset!r}. Supported codes: {sorted(FF_DATASETS)}"
        )

    cache_root = _default_cache_dir(cache_dir) / "famafrench"
    cache_root.mkdir(parents=True, exist_ok=True)
    cache_path = cache_root / f"{dataset}_{frequency}.parquet"

    if cache_path.exists():
        try:
            cached = pd.read_parquet(cache_path)
            cached = _normalize_ff_index(cached)
            if _cache_is_fresh(cached):
                return cached.loc[start:end]
        except Exception as exc:
            warnings.warn(
                f"Failed to read cache at {cache_path}: {exc!r}. Refetching.",
                stacklevel=2,
            )

    # Primary fetch: direct CSV download from Ken French's site. This avoids
    # the broken `pandas_datareader` chain on Python 3.12 (its `compat`
    # module imports the removed `distutils`, and even with setuptools its
    # `deprecate_kwarg` call is incompatible with current pandas). The CSV
    # endpoint is the canonical source anyway.
    try:
        df = _download_ff_csv(dataset)
    except Exception as csv_exc:
        # Fall back to pandas_datareader if direct CSV failed for any reason.
        try:
            from pandas_datareader import data as pdr_data
        except ImportError as exc:
            raise ImportError(
                f"{_DATA_EXTRA_HINT} Direct CSV fetch also failed: {csv_exc!r}"
            ) from exc
        raw = pdr_data.DataReader(dataset, "famafrench", start=start, end=end)
        if not isinstance(raw, dict) or 0 not in raw:
            raise RuntimeError(
                f"Unexpected response shape for {dataset!r} from Ken French library."
            ) from None
        df = raw[0].copy()

    # Normalize index and decimal-convert, stripping Ken French's missing-data
    # sentinels (-99.99 / -999.0 / -99.0 in percent units) BEFORE the /100 so
    # they don't silently become legitimate-looking -99.99% / -9.99 losses.
    df = _normalize_ff_index(df)
    df = df.astype(float).replace([-99.99, -999.0, -99.0], np.nan) / 100.0

    try:
        df.to_parquet(cache_path)
    except Exception as exc:
        warnings.warn(f"Failed to write cache at {cache_path}: {exc!r}.", stacklevel=2)

    return df.loc[start:end]


def _download_ff_csv(dataset: str) -> pd.DataFrame:
    """Download a Ken French CSV directly from the Dartmouth site and parse it.

    Bypasses ``pandas_datareader`` (which is broken on Python 3.12). Handles
    both monthly and daily file layouts: each ZIP contains one CSV with the
    monthly/daily block at the top followed by an annual block separated by
    one or more blank lines. We return only the first block.
    """
    import io
    import re
    import urllib.request
    import zipfile

    url = f"https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/{dataset}_CSV.zip"
    request = urllib.request.Request(url, headers={"User-Agent": "factorlab/0.1.0"})
    with urllib.request.urlopen(request, timeout=30) as response:
        archive_bytes = response.read()

    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
        csv_names = [name for name in archive.namelist() if name.lower().endswith(".csv")]
        if not csv_names:
            raise RuntimeError(
                f"No CSV file in Ken French archive for {dataset!r}; "
                f"archive contained: {archive.namelist()!r}"
            )
        text = archive.read(csv_names[0]).decode("latin-1")

    # Find the data section. The header has variable preamble lines describing
    # the dataset; the first row whose first cell parses as a date (YYYYMM or
    # YYYYMMDD) marks the start. The data ends at the first blank line or at
    # the start of the annual block (which begins with text rather than a date).
    lines = text.splitlines()
    header_line_idx = None
    data_start = None
    for i, line in enumerate(lines):
        cells = [cell.strip() for cell in line.split(",")]
        if data_start is None and cells and re.fullmatch(r"\d{6}|\d{8}", cells[0]):
            data_start = i
            # The header is the most recent non-blank line above this row.
            for j in range(i - 1, -1, -1):
                if lines[j].strip():
                    header_line_idx = j
                    break
            break
    if data_start is None or header_line_idx is None:
        raise RuntimeError(f"Could not locate data block in Ken French CSV for {dataset!r}.")

    data_end = data_start
    for i in range(data_start, len(lines)):
        cells = [cell.strip() for cell in lines[i].split(",")]
        if not cells or not cells[0] or not re.fullmatch(r"\d{6}|\d{8}", cells[0]):
            break
        data_end = i + 1

    header = [cell.strip() for cell in lines[header_line_idx].split(",")]
    # Ken French sometimes leaves the first header cell blank; replace with "Date".
    if not header[0]:
        header[0] = "Date"

    data_text = "\n".join([",".join(header), *lines[data_start:data_end]])
    df = pd.read_csv(io.StringIO(data_text))
    df = df.rename(columns={df.columns[0]: "Date"})
    # Convert YYYYMM or YYYYMMDD strings to DatetimeIndex at period-end.
    dates_str = df["Date"].astype(str).str.strip()
    if dates_str.str.len().max() <= 6:
        df.index = pd.PeriodIndex(dates_str, freq="M").to_timestamp(how="end").normalize()
    else:
        df.index = pd.to_datetime(dates_str, format="%Y%m%d")
    return df.drop(columns=["Date"])


def load_momentum_factor(
    start: str = "2000-01-01",
    end: str | None = None,
    frequency: str = "monthly",
    cache_dir: str | Path | None = None,
) -> pd.Series:
    """Load the Ken French momentum factor as a single decimal-valued Series.

    Args:
        start: ISO-formatted start date, inclusive.
        end: ISO-formatted end date, inclusive. ``None`` fetches through today.
        frequency: ``"monthly"`` or ``"daily"``.
        cache_dir: Root cache directory. Defaults to ``~/.cache/factorlab``.

    Returns:
        Series named ``"Mom"`` indexed by tz-naive DatetimeIndex, in decimal.

    Raises:
        ValueError: If ``frequency`` is not ``"monthly"`` or ``"daily"``.
        ImportError: If the ``[data]`` extra is not installed.

    Example:
        >>> mom = load_momentum_factor(start="2015-01-01")
        >>> mom.name
        'Mom'
    """
    if frequency not in {"monthly", "daily"}:
        raise ValueError(f"frequency must be 'monthly' or 'daily', got {frequency!r}.")
    dataset = "F-F_Momentum_Factor_daily" if frequency == "daily" else "F-F_Momentum_Factor"
    df = load_ff_factors(dataset, start=start, end=end, frequency=frequency, cache_dir=cache_dir)
    # Ken French names the column with leading whitespace ("Mom   "); normalize.
    df = df.rename(columns={col: col.strip() for col in df.columns})
    # Fall back to the first column if the upstream label changes from "Mom".
    series = df.iloc[:, 0] if "Mom" not in df.columns else df["Mom"]
    series = series.rename("Mom")
    return series


def _read_price_cache(path: Path) -> pd.DataFrame | None:
    """Best-effort price cache reader; returns ``None`` on miss or failure."""
    if not path.exists():
        return None
    try:
        return pd.read_parquet(path)
    except Exception as exc:
        warnings.warn(f"Failed to read cache {path}: {exc!r}.", stacklevel=2)
        return None


def _fetch_yfinance(
    ticker: str,
    start: str,
    end: str | None,
    auto_adjust: bool,
) -> pd.Series:
    """Download a single-ticker adjusted-close series from yfinance."""
    try:
        import yfinance as yf
    except ImportError as exc:
        raise ImportError(_DATA_EXTRA_HINT) from exc
    try:
        from curl_cffi import requests as cffi_requests
    except ImportError as exc:
        raise ImportError(_DATA_EXTRA_HINT) from exc

    session: Any = cffi_requests.Session(impersonate="chrome")
    df = yf.download(
        ticker,
        start=start,
        end=end,
        auto_adjust=auto_adjust,
        progress=False,
        session=session,
        threads=False,
    )
    if df is None or df.empty:
        return pd.Series(dtype=float, name=ticker)
    # yfinance returns multiindex columns when downloading a single ticker
    # in newer releases; collapse to the close series.
    if isinstance(df.columns, pd.MultiIndex):
        # Prefer "Close" — auto_adjust=True already folds dividends/splits in.
        if "Close" in df.columns.get_level_values(0):
            close = df["Close"]
            if isinstance(close, pd.DataFrame):
                close = close.iloc[:, 0]
        else:
            close = df.iloc[:, 0]
    else:
        col = "Close" if "Close" in df.columns else df.columns[0]
        close = df[col]
    close = close.dropna()
    close.index = pd.to_datetime(close.index).tz_localize(None)
    close.name = ticker
    return cast(pd.Series, close)


def _fetch_stooq(ticker: str, start: str, end: str | None) -> pd.Series:
    """Download adjusted-close from Stooq via pandas-datareader."""
    try:
        from pandas_datareader import data as pdr_data
    except ImportError as exc:
        raise ImportError(_DATA_EXTRA_HINT) from exc
    df = pdr_data.DataReader(ticker, "stooq", start=start, end=end)
    if df is None or df.empty:
        return pd.Series(dtype=float, name=ticker)
    col = "Close" if "Close" in df.columns else df.columns[0]
    close = df[col].sort_index()
    close.index = pd.to_datetime(close.index).tz_localize(None)
    close.name = ticker
    return cast(pd.Series, close)


def _fetch_single_price(
    ticker: str,
    start: str,
    end: str | None,
    source: str,
    auto_adjust: bool,
) -> pd.Series:
    """Dispatch a single-ticker price fetch with Stooq fallback."""
    if source not in {"yfinance", "stooq"}:
        raise ValueError(f"source must be 'yfinance' or 'stooq', got {source!r}.")
    if source == "stooq":
        return _fetch_stooq(ticker, start, end)

    # Primary: yfinance. Fall back to Stooq on rate-limit or empty response.
    try:
        series = _fetch_yfinance(ticker, start, end, auto_adjust)
    except Exception as exc:
        name = exc.__class__.__name__
        if name == "YFRateLimitError" or "RateLimit" in name:
            warnings.warn(
                f"yfinance rate-limited for {ticker!r}; falling back to Stooq.",
                stacklevel=2,
            )
            return _fetch_stooq(ticker, start, end)
        raise
    if series.empty:
        warnings.warn(
            f"yfinance returned no data for {ticker!r}; falling back to Stooq.",
            stacklevel=2,
        )
        return _fetch_stooq(ticker, start, end)
    return series


def load_returns(
    tickers: str | Sequence[str],
    start: str = "2000-01-01",
    end: str | None = None,
    source: str = "yfinance",
    cache_dir: str | Path | None = None,
    auto_adjust: bool = True,
) -> pd.DataFrame:
    """Fetch adjusted-close prices and return wide simple-daily-return DataFrame.

    Prices are cached per-ticker as parquet; returns are recomputed on read so
    the cache never goes stale relative to the return calculation. Incremental
    fetches only request the tail since the cache's last observation.

    Args:
        tickers: Single ticker or sequence of tickers.
        start: ISO-formatted start date, inclusive.
        end: ISO-formatted end date, inclusive. ``None`` fetches through today.
        source: ``"yfinance"`` (default, with Stooq fallback) or ``"stooq"``.
        cache_dir: Root cache directory. Defaults to ``~/.cache/factorlab``.
        auto_adjust: Whether yfinance should split/dividend-adjust closes.

    Returns:
        Wide DataFrame of simple daily returns (``.pct_change().dropna()``),
        one column per ticker. A single ticker still yields a single-column
        DataFrame for consistent downstream handling.

    Raises:
        ValueError: If ``tickers`` is empty or ``source`` is unsupported.
        ImportError: If the ``[data]`` extra is not installed.

    Example:
        >>> rets = load_returns(["AAPL", "MSFT"], start="2020-01-01")
        >>> rets.shape[1]
        2
    """
    if isinstance(tickers, str):
        ticker_list: list[str] = [tickers]
    else:
        ticker_list = list(tickers)
    if not ticker_list:
        raise ValueError("`tickers` must be a non-empty string or sequence.")

    cache_root = _default_cache_dir(cache_dir) / "prices" / source
    cache_root.mkdir(parents=True, exist_ok=True)

    price_columns: dict[str, pd.Series] = {}
    today = pd.Timestamp.today().normalize()

    for ticker in ticker_list:
        cache_path = cache_root / f"{ticker}.parquet"
        cached = _read_price_cache(cache_path)
        cached_series: pd.Series | None = None
        if cached is not None and not cached.empty:
            cached_series = cached.iloc[:, 0]
            cached_series.index = pd.to_datetime(cached_series.index).tz_localize(None)
            cached_series.name = ticker

        fetch_start = start
        if cached_series is not None:
            last = pd.Timestamp(cached_series.index.max()).normalize()
            if last >= today - pd.Timedelta(days=1):
                # Cache already covers up through yesterday; skip fetch.
                price_columns[ticker] = cached_series
                continue
            # Incremental tail fetch from the day after last cached observation.
            fetch_start = (last + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

        try:
            fetched = _fetch_single_price(ticker, fetch_start, end, source, auto_adjust)
        except Exception as exc:
            if cached_series is not None:
                warnings.warn(
                    f"Live fetch failed for {ticker!r} ({exc!r}); using cache only.",
                    stacklevel=2,
                )
                price_columns[ticker] = cached_series
                continue
            raise

        if cached_series is not None and not fetched.empty:
            combined = pd.concat([cached_series, fetched])
            combined = combined[~combined.index.duplicated(keep="last")].sort_index()
        elif cached_series is not None:
            combined = cached_series
        else:
            combined = fetched

        combined.name = ticker
        if not combined.empty:
            try:
                combined.to_frame().to_parquet(cache_path)
            except Exception as exc:
                warnings.warn(
                    f"Failed to write price cache {cache_path}: {exc!r}.",
                    stacklevel=2,
                )
        price_columns[ticker] = combined

    # Never ffill prices before computing returns: compute per-ticker, then align.
    return_columns: dict[str, pd.Series] = {}
    for ticker, prices in price_columns.items():
        prices = prices.loc[start:end] if not prices.empty else prices
        if prices.empty:
            return_columns[ticker] = pd.Series(dtype=float, name=ticker)
            continue
        rets = prices.sort_index().pct_change().dropna()
        rets.name = ticker
        return_columns[ticker] = rets

    out = pd.concat(return_columns, axis=1)
    out.columns = list(return_columns.keys())
    return out


def compute_excess_returns(
    returns: pd.DataFrame | pd.Series,
    rf: pd.Series,
) -> pd.DataFrame | pd.Series:
    """Subtract a risk-free rate from each return column on the inner-aligned index.

    Args:
        returns: Asset returns in decimal. Series or wide DataFrame.
        rf: Risk-free rate series in decimal at the same frequency as ``returns``.

    Returns:
        Excess returns with the same shape (Series or DataFrame) as the input,
        indexed by the intersection of ``returns.index`` and ``rf.index``.

    Raises:
        ValueError: If the aligned index is empty.

    Example:
        >>> ex = compute_excess_returns(rets, ff3["RF"])  # doctest: +SKIP
    """
    if not isinstance(rf, pd.Series):
        raise TypeError("`rf` must be a pandas Series of risk-free rates.")

    common = returns.index.intersection(rf.index)
    if len(common) == 0:
        raise ValueError("No overlap between `returns` index and `rf` index after alignment.")

    rf_aligned = rf.reindex(common)
    ret_aligned = returns.loc[common]

    if isinstance(ret_aligned, pd.Series):
        return ret_aligned - rf_aligned
    return ret_aligned.sub(rf_aligned, axis=0)


def build_factor_set(
    model: str = "FF6",
    start: str = "2000-01-01",
    end: str | None = None,
    frequency: str = "monthly",
    cache_dir: str | Path | None = None,
) -> pd.DataFrame:
    """Assemble a named factor model preset as a wide DataFrame.

    Args:
        model: One of ``"CAPM"``, ``"FF3"``, ``"FF5"``, ``"Carhart4"``, ``"FF6"``.
        start: ISO-formatted start date, inclusive.
        end: ISO-formatted end date, inclusive. ``None`` fetches through today.
        frequency: ``"monthly"`` or ``"daily"``.
        cache_dir: Root cache directory. Defaults to ``~/.cache/factorlab``.

    Returns:
        DataFrame with columns matching ``MODEL_PRESETS[model]``. Columns are
        inner-joined across the underlying Ken French datasets and momentum
        series. All values are decimal.

    Raises:
        ValueError: If ``model`` is not a recognized preset or ``frequency``
            is not supported.

    Example:
        >>> ff6 = build_factor_set("FF6", start="2010-01-01")  # doctest: +SKIP
        >>> list(ff6.columns)  # doctest: +SKIP
        ['Mkt-RF', 'SMB', 'HML', 'RMW', 'CMA', 'Mom', 'RF']
    """
    if model not in MODEL_PRESETS:
        raise ValueError(f"Unknown model preset {model!r}. Choose from {sorted(MODEL_PRESETS)}.")
    if frequency not in {"monthly", "daily"}:
        raise ValueError(f"frequency must be 'monthly' or 'daily', got {frequency!r}.")

    # ``MODEL_PRESETS`` carries the *factor* columns only. ``build_factor_set``
    # additionally returns the raw risk-free series for CAPM / FF5 / FF6 so the
    # caller can compute excess returns without a second fetch.
    _RF_MODELS = {"CAPM", "FF5", "FF6"}
    target_columns = list(MODEL_PRESETS[model])
    if model in _RF_MODELS and "RF" not in target_columns:
        target_columns.append("RF")
    needs_momentum = "Mom" in target_columns
    needs_five = any(col in target_columns for col in ("RMW", "CMA"))

    if needs_five:
        base_ds = (
            "F-F_Research_Data_5_Factors_2x3_daily"
            if frequency == "daily"
            else "F-F_Research_Data_5_Factors_2x3"
        )
    else:
        base_ds = (
            "F-F_Research_Data_Factors_daily"
            if frequency == "daily"
            else "F-F_Research_Data_Factors"
        )

    base = load_ff_factors(
        base_ds,
        start=start,
        end=end,
        frequency=frequency,
        cache_dir=cache_dir,
    )
    base = base.rename(columns={col: col.strip() for col in base.columns})

    frames: list[pd.DataFrame] = [base]
    if needs_momentum:
        mom = load_momentum_factor(
            start=start,
            end=end,
            frequency=frequency,
            cache_dir=cache_dir,
        )
        frames.append(mom.to_frame())

    # Inner-join across factor sources so every row has every requested column.
    pre_join_lengths = {f"frame_{i}": len(f) for i, f in enumerate(frames)}
    combined = frames[0]
    for extra in frames[1:]:
        combined = combined.join(extra, how="inner")

    rows_after = len(combined)
    for name, n in pre_join_lengths.items():
        dropped = n - rows_after
        if dropped > 0:
            warnings.warn(
                f"build_factor_set: inner-join dropped {dropped} rows from {name} "
                f"(kept {rows_after}/{n}).",
                stacklevel=2,
            )

    missing = [c for c in target_columns if c not in combined.columns]
    if missing:
        raise RuntimeError(
            f"Ken French source missing expected columns {missing} for model {model!r}. "
            f"Available: {list(combined.columns)}"
        )

    return combined.loc[:, target_columns].copy()


def resample_to_monthly(
    returns: pd.DataFrame | pd.Series,
) -> pd.DataFrame | pd.Series:
    """Compound daily simple returns into monthly simple returns.

    Uses ``(1 + r).resample('ME').prod() - 1`` with the pandas 2.x
    month-end alias ``'ME'`` (avoids the deprecated ``'M'``).

    Args:
        returns: Daily simple returns in decimal. Series or DataFrame.

    Returns:
        Monthly simple returns with a tz-naive month-end DatetimeIndex,
        preserving input shape.

    Raises:
        TypeError: If ``returns`` does not have a DatetimeIndex.

    Example:
        >>> monthly = resample_to_monthly(daily_returns)  # doctest: +SKIP
    """
    if not isinstance(returns.index, pd.DatetimeIndex):
        raise TypeError("`returns` must have a DatetimeIndex to resample to month-end.")
    # ``min_count=1`` ensures months with no observations (data gaps) yield NaN
    # rather than the misleading 1.0 default that pandas returns for empty .prod().
    growth = (1.0 + returns).resample("ME").prod(min_count=1)
    return growth - 1.0
