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
    rr = factorlab.rolling_regression(synthetic_asset_returns, synthetic_factors_3, window=36)
    assert rr.params.shape == (n, 4)
    assert rr.bse.shape == (n, 4)
    assert rr.r_squared.shape == (n,)


def test_rolling_first_window_minus_one_are_nan(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    """The first ``window - 1`` rows of ``params`` are NaN by construction."""
    rr = factorlab.rolling_regression(synthetic_asset_returns, synthetic_factors_3, window=36)
    head = rr.params.iloc[:35]
    assert head.isna().all().all()


def test_rolling_matches_manual_ols_at_last_bar(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    """At the last bar the rolling fit equals a fresh OLS on the trailing window."""
    rr = factorlab.rolling_regression(synthetic_asset_returns, synthetic_factors_3, window=36)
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


# ---------------------------------------------------------------------------
# rolling_regression error paths
# ---------------------------------------------------------------------------
def test_rolling_regression_window_too_small_raises(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    # With 3 factors + constant = 4, window must exceed 5.
    with pytest.raises(ValueError, match="window must exceed"):
        factorlab.rolling_regression(synthetic_asset_returns, synthetic_factors_3, window=4)


def test_rolling_regression_min_nobs_defaults_to_window(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    rr = factorlab.rolling_regression(synthetic_asset_returns, synthetic_factors_3, window=36)
    assert rr.min_nobs == 36


def test_rolling_regression_min_nobs_below_window_is_stored(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    """An explicit ``min_nobs < window`` is plumbed through to the result."""
    rr = factorlab.rolling_regression(
        synthetic_asset_returns, synthetic_factors_3, window=36, min_nobs=20
    )
    assert rr.min_nobs == 20
    # Estimates from the last full window match a fresh OLS fit regardless
    # of the min_nobs setting.
    y = synthetic_asset_returns.iloc[-36:]
    x = sm.add_constant(synthetic_factors_3.iloc[-36:])
    manual = sm.OLS(y, x).fit()
    np.testing.assert_allclose(
        rr.params.iloc[-1].to_numpy(),
        manual.params.to_numpy(),
        rtol=1e-10,
        atol=1e-12,
    )


# ---------------------------------------------------------------------------
# rolling_alpha / rolling_beta / rolling_r_squared round-trip
# ---------------------------------------------------------------------------
def test_rolling_alpha_matches_manual_at_last_bar(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    alpha = factorlab.rolling_alpha(
        synthetic_asset_returns, synthetic_factors_3, window=36, periods_per_year=12
    )
    y = synthetic_asset_returns.iloc[-36:]
    x = sm.add_constant(synthetic_factors_3.iloc[-36:])
    manual = sm.OLS(y, x).fit()
    expected = float(manual.params["const"]) * 12
    np.testing.assert_allclose(float(alpha.iloc[-1]), expected, rtol=1e-10, atol=1e-12)


def test_rolling_beta_matches_manual_at_last_bar(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    beta = factorlab.rolling_beta(
        synthetic_asset_returns, synthetic_factors_3, factor_name="Mkt-RF", window=36
    )
    assert beta.name == "Mkt-RF"
    y = synthetic_asset_returns.iloc[-36:]
    x = sm.add_constant(synthetic_factors_3.iloc[-36:])
    manual = sm.OLS(y, x).fit()
    np.testing.assert_allclose(
        float(beta.iloc[-1]), float(manual.params["Mkt-RF"]), rtol=1e-10, atol=1e-12
    )


def test_rolling_beta_invalid_factor_name_raises(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    with pytest.raises(KeyError, match="MOM"):
        factorlab.rolling_beta(
            synthetic_asset_returns, synthetic_factors_3, factor_name="MOM", window=36
        )


def test_rolling_r_squared_matches_manual_at_last_bar(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    r2 = factorlab.rolling_r_squared(synthetic_asset_returns, synthetic_factors_3, window=36)
    y = synthetic_asset_returns.iloc[-36:]
    x = sm.add_constant(synthetic_factors_3.iloc[-36:])
    manual = sm.OLS(y, x).fit()
    np.testing.assert_allclose(float(r2.iloc[-1]), float(manual.rsquared), rtol=1e-10, atol=1e-12)


# ---------------------------------------------------------------------------
# RollingResult.ci_band monotone in confidence
# ---------------------------------------------------------------------------
def test_ci_band_monotone_in_confidence(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    """Widths increase monotonically as confidence rises across 90/95/99%."""
    rrs = {
        c: factorlab.rolling_regression(
            synthetic_asset_returns, synthetic_factors_3, window=36, confidence=c
        )
        for c in (0.90, 0.95, 0.99)
    }
    widths = {}
    for c, rr in rrs.items():
        band = rr.ci_band("Mkt-RF").dropna()
        widths[c] = (band["upper"] - band["lower"]).iloc[-1]
    assert widths[0.90] < widths[0.95] < widths[0.99]


def test_annualized_alpha_and_se(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    rr = factorlab.rolling_regression(synthetic_asset_returns, synthetic_factors_3, window=36)
    a = rr.annualized_alpha(periods_per_year=12)
    se = rr.annualized_alpha_se(periods_per_year=12)
    np.testing.assert_allclose(a.dropna().to_numpy(), (rr.params["const"] * 12).dropna().to_numpy())
    np.testing.assert_allclose(se.dropna().to_numpy(), (rr.bse["const"] * 12).dropna().to_numpy())
