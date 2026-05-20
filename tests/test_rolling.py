from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

import factorlab


def test_rolling_regression_shape(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    """Rolling result shapes match: (T, k+1) for params/bse and (T,) for R^2."""
    n = len(synthetic_asset_returns)
    rr = factorlab.rolling_regression(
        synthetic_asset_returns, synthetic_factors_3, window=36
    )
    assert rr.params.shape == (n, 4)
    assert rr.bse.shape == (n, 4)
    assert rr.r_squared.shape == (n,)


def test_rolling_first_window_minus_one_are_nan(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    """The first ``window - 1`` rows of ``params`` are NaN by construction."""
    rr = factorlab.rolling_regression(
        synthetic_asset_returns, synthetic_factors_3, window=36
    )
    head = rr.params.iloc[:35]
    assert head.isna().all().all()


def test_rolling_matches_manual_ols_at_last_bar(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    """At the last bar the rolling fit equals a fresh OLS on the trailing window."""
    rr = factorlab.rolling_regression(
        synthetic_asset_returns, synthetic_factors_3, window=36
    )
    y = synthetic_asset_returns.iloc[-36:]
    x = sm.add_constant(synthetic_factors_3.iloc[-36:])
    manual = sm.OLS(y, x).fit()

    rolling_last = np.asarray(rr.params.iloc[-1].to_numpy(), dtype=float)
    manual_params = np.asarray(manual.params.to_numpy(), dtype=float)
    np.testing.assert_allclose(rolling_last, manual_params, rtol=1e-10, atol=1e-12)


def test_ci_band_widens_with_higher_confidence(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    """A 99% interval is strictly wider than a 95% interval (where defined)."""
    rr_95 = factorlab.rolling_regression(
        synthetic_asset_returns, synthetic_factors_3, window=36, confidence=0.95
    )
    rr_99 = factorlab.rolling_regression(
        synthetic_asset_returns, synthetic_factors_3, window=36, confidence=0.99
    )
    band_95 = rr_95.ci_band("Mkt-RF").dropna()
    band_99 = rr_99.ci_band("Mkt-RF").dropna()
    width_95 = band_95["upper"] - band_95["lower"]
    width_99 = band_99["upper"] - band_99["lower"]
    common = width_95.index.intersection(width_99.index)
    assert len(common) > 0
    assert (width_99.loc[common].to_numpy() >= width_95.loc[common].to_numpy() - 1e-12).all()
    assert (width_99.loc[common].to_numpy() > width_95.loc[common].to_numpy()).any()
