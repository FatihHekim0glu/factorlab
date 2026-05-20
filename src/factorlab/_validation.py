"""Input validation helpers for factorlab.

These helpers coerce loose user inputs (lists, ndarrays, untyped DataFrames)
into the canonical pandas containers expected by the regression engine, and
raise informative ``ValueError`` instances when the input would silently
produce a misleading regression result.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

_VALID_COV_TYPES: frozenset[str] = frozenset({"HAC", "HC0", "HC1", "HC2", "HC3", "NONROBUST"})


def ensure_series(x: Any, name: str = "returns") -> pd.Series:
    """Coerce ``x`` to a :class:`pandas.Series` and validate its contents.

    NaN values are PRESERVED (not rejected) so callers can pass the output of
    ``prices.pct_change()`` directly — ``align_inner`` drops NaN rows on the
    intersection later. ``inf`` values are rejected because they cannot be
    safely aligned away.

    Parameters
    ----------
    x:
        A Series, ndarray, or sequence of floats.
    name:
        Label used in error messages so the caller can identify which input
        failed validation.

    Raises
    ------
    ValueError
        If the input is empty or contains ``+inf`` / ``-inf`` values.
    TypeError
        If the input cannot be coerced to a 1-D Series.
    """
    if isinstance(x, pd.Series):
        s = x
    elif isinstance(x, pd.DataFrame):
        if x.shape[1] != 1:
            raise TypeError(
                f"{name} must be 1-dimensional; got DataFrame with {x.shape[1]} columns"
            )
        s = x.iloc[:, 0]
    else:
        arr = np.asarray(x)
        if arr.ndim != 1:
            raise TypeError(f"{name} must be 1-dimensional; got array with shape {arr.shape}")
        s = pd.Series(arr)

    if s.empty:
        raise ValueError(f"{name} is empty")
    values = s.to_numpy(dtype=float, na_value=np.nan)
    if np.isinf(values).any():
        raise ValueError(f"{name} contains +inf/-inf values")
    return s


def ensure_dataframe(x: Any, name: str = "factors") -> pd.DataFrame:
    """Coerce ``x`` to a :class:`pandas.DataFrame` and validate its contents.

    NaN values are preserved (so callers can pass loosely-aligned frames);
    ``inf`` is rejected because alignment cannot remove it safely.

    Raises
    ------
    ValueError
        If the input is empty or any column contains ``+inf`` / ``-inf``.
    TypeError
        If the input cannot be coerced to a 2-D DataFrame.
    """
    if isinstance(x, pd.DataFrame):
        df = x
    elif isinstance(x, pd.Series):
        df = x.to_frame()
    else:
        arr = np.asarray(x)
        if arr.ndim != 2:
            raise TypeError(f"{name} must be 2-dimensional; got array with shape {arr.shape}")
        df = pd.DataFrame(arr)

    if df.empty or df.shape[1] == 0:
        raise ValueError(f"{name} is empty")
    values = df.to_numpy(dtype=float, na_value=np.nan)
    if np.isinf(values).any():
        raise ValueError(f"{name} contains +inf/-inf values")
    return df


def align_inner(y: pd.Series, X: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
    """Inner-align ``y`` and ``X`` on their indexes and drop NaN rows.

    Raises
    ------
    ValueError
        If the index intersection is empty.
    """
    common = y.index.intersection(X.index)
    if len(common) == 0:
        raise ValueError(
            "returns and factors have no overlapping index values; "
            "check that both are indexed on the same period frequency"
        )
    y_aligned = y.loc[common]
    X_aligned = X.loc[common]
    mask = y_aligned.notna() & X_aligned.notna().all(axis=1)
    y_clean = y_aligned.loc[mask]
    X_clean = X_aligned.loc[mask]
    if y_clean.empty:
        raise ValueError(
            "no observations remain after aligning returns and factors and dropping NaN rows"
        )
    return y_clean, X_clean


def validate_min_obs(s: pd.Series, min_obs: int, metric: str = "regression") -> None:
    """Raise ``ValueError`` if ``s`` has fewer than ``min_obs`` rows."""
    if len(s) < min_obs:
        raise ValueError(f"{metric} requires at least {min_obs} observations; got {len(s)}")


def validate_cov_type(cov_type: str) -> str:
    """Validate a covariance-estimator name and return the canonical form.

    Accepted set: ``{HAC, HC0, HC1, HC2, HC3, nonrobust}``. ``nonrobust`` is
    returned in lowercase (statsmodels insists); the others are returned
    uppercased.
    """
    if not isinstance(cov_type, str):
        raise ValueError(f"cov_type must be a string; got {type(cov_type).__name__}")
    upper = cov_type.upper()
    if upper not in _VALID_COV_TYPES:
        raise ValueError(
            f"cov_type must be one of {{HAC, HC0, HC1, HC2, HC3, nonrobust}}; got {cov_type!r}"
        )
    if upper == "NONROBUST":
        return "nonrobust"
    return upper
