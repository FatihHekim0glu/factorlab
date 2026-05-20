from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

import factorlab


_RETURN_DTYPE = np.float64


@st.composite
def _returns_and_factors(draw: st.DrawFn) -> tuple[pd.Series, pd.DataFrame]:
    n = draw(st.integers(min_value=60, max_value=500))
    y = draw(
        arrays(
            _RETURN_DTYPE,
            shape=n,
            elements=st.floats(
                min_value=-0.30, max_value=0.30, allow_nan=False, allow_infinity=False
            ),
        )
    )
    x = draw(
        arrays(
            _RETURN_DTYPE,
            shape=n,
            elements=st.floats(
                min_value=-0.30, max_value=0.30, allow_nan=False, allow_infinity=False
            ),
        )
    )
    idx = pd.date_range("2000-01-31", periods=n, freq="ME")
    returns = pd.Series(np.asarray(y, dtype=float), index=idx, name="asset")
    factors = pd.DataFrame({"Mkt-RF": np.asarray(x, dtype=float)}, index=idx)
    # Guarantee the factor has variance so OLS is defined.
    if float(np.var(factors["Mkt-RF"])) < 1e-12:
        factors["Mkt-RF"] = factors["Mkt-RF"] + np.linspace(-0.01, 0.01, n)
    return returns, factors


@settings(max_examples=100, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(_returns_and_factors())
def test_property_intercept_is_alpha_field(
    case: tuple[pd.Series, pd.DataFrame],
) -> None:
    returns, factors = case
    result = factorlab.run_regression(returns, factors)
    raw_params = np.asarray(result.raw_result.params)
    assert float(raw_params[0]) == pytest.approx(result.alpha, rel=1e-10, abs=1e-12)


@settings(max_examples=100, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(_returns_and_factors())
def test_property_residuals_mean_zero(
    case: tuple[pd.Series, pd.DataFrame],
) -> None:
    returns, factors = case
    result = factorlab.run_regression(returns, factors)
    assert abs(float(np.mean(np.asarray(result.residuals)))) < 1e-10


@settings(max_examples=100, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(_returns_and_factors())
def test_property_r_squared_in_unit_interval(
    case: tuple[pd.Series, pd.DataFrame],
) -> None:
    returns, factors = case
    # R² is undefined when the asset itself has zero variance — drop those draws.
    assume(float(returns.var(ddof=1)) > 1e-12)
    result = factorlab.run_regression(returns, factors)
    r2 = float(result.r_squared)
    assert -1e-9 <= r2 <= 1.0 + 1e-9


@settings(max_examples=100, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(_returns_and_factors())
def test_property_fitted_plus_residuals_equals_y(
    case: tuple[pd.Series, pd.DataFrame],
) -> None:
    returns, factors = case
    result = factorlab.run_regression(returns, factors)
    fitted = np.asarray(result.fitted, dtype=float)
    resid = np.asarray(result.residuals, dtype=float)
    reconstructed = fitted + resid
    np.testing.assert_allclose(reconstructed, returns.to_numpy(), rtol=1e-10, atol=1e-10)


@settings(max_examples=100, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(_returns_and_factors(), st.floats(min_value=0.5, max_value=3.0, allow_nan=False))
def test_property_alpha_scale_under_return_scaling(
    case: tuple[pd.Series, pd.DataFrame], k: float
) -> None:
    returns, factors = case
    base = factorlab.run_regression(returns, factors)
    scaled = factorlab.run_regression(k * returns, factors)
    assert scaled.alpha == pytest.approx(k * base.alpha, rel=1e-8, abs=1e-12)
