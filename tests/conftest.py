from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def tiny_returns() -> pd.Series:
    """A tiny 5-obs return series used for hand-calculated CAPM checks."""
    idx = pd.date_range("2024-01-31", periods=5, freq="ME")
    return pd.Series([0.02, -0.01, 0.03, 0.00, 0.01], index=idx, name="asset")


@pytest.fixture
def tiny_factors(tiny_returns: pd.Series) -> pd.DataFrame:
    """A tiny single-factor frame aligned to ``tiny_returns``."""
    return pd.DataFrame(
        {"Mkt-RF": [0.01, -0.02, 0.04, 0.00, 0.005]},
        index=tiny_returns.index,
    )


@pytest.fixture
def synthetic_factors_3() -> pd.DataFrame:
    """200 monthly observations of FF3-style factors with a fixed seed."""
    rng = np.random.default_rng(20240501)
    n = 200
    idx = pd.date_range("2008-01-31", periods=n, freq="ME")
    return pd.DataFrame(
        {
            "Mkt-RF": rng.normal(0.005, 0.04, size=n),
            "SMB": rng.normal(0.001, 0.025, size=n),
            "HML": rng.normal(0.002, 0.020, size=n),
        },
        index=idx,
    )


@pytest.fixture
def synthetic_asset_returns(synthetic_factors_3: pd.DataFrame) -> pd.Series:
    """An asset with known alpha/beta on top of ``synthetic_factors_3``.

    Truth:
        alpha = 0.002
        beta_MKT = 1.2
        beta_SMB = 0.3
        beta_HML = -0.2
        sigma_eps = 0.015
    """
    rng = np.random.default_rng(20240502)
    alpha = 0.002
    betas = np.array([1.2, 0.3, -0.2])
    eps = rng.normal(0.0, 0.015, size=len(synthetic_factors_3))
    y = alpha + synthetic_factors_3.to_numpy() @ betas + eps
    return pd.Series(y, index=synthetic_factors_3.index, name="asset")


@pytest.fixture
def ff3_sample() -> tuple[pd.Series, pd.DataFrame]:
    """A small but realistic 60-obs FF3 sample for cross-method comparisons."""
    rng = np.random.default_rng(20240503)
    n = 60
    idx = pd.date_range("2019-01-31", periods=n, freq="ME")
    factors = pd.DataFrame(
        {
            "Mkt-RF": rng.normal(0.006, 0.045, size=n),
            "SMB": rng.normal(0.001, 0.025, size=n),
            "HML": rng.normal(0.002, 0.022, size=n),
        },
        index=idx,
    )
    alpha = 0.0015
    betas = np.array([1.05, 0.20, 0.10])
    eps = rng.normal(0.0, 0.014, size=n)
    returns = pd.Series(
        alpha + factors.to_numpy() @ betas + eps,
        index=idx,
        name="asset",
    )
    return returns, factors
