from __future__ import annotations

import warnings
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

import factorlab
from factorlab.grs import GRSResult, alpha_vector, grs_test, max_sharpe_squared


def _make_factor_data(
    seed: int, n: int, k: int, n_assets: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2000-01-31", periods=n, freq="ME")
    factor_names = [f"F{i + 1}" for i in range(k)]
    factors = pd.DataFrame(
        rng.normal(0.005, 0.04, size=(n, k)),
        index=idx,
        columns=factor_names,
    )
    return factors, pd.DataFrame(index=idx)


def test_grs_under_null_high_pvalue() -> None:
    """Under H0 (all alphas truly zero) the GRS p-value is roughly uniform."""
    pvals: list[float] = []
    n = 240
    k = 3
    n_assets = 5
    for seed in range(50):
        factors, _ = _make_factor_data(seed, n, k, n_assets)
        rng = np.random.default_rng(seed + 5000)
        betas = rng.normal(1.0, 0.2, size=(k, n_assets))
        eps = rng.normal(0.0, 0.02, size=(n, n_assets))
        asset = factors.to_numpy() @ betas + eps
        asset_df = pd.DataFrame(
            asset, index=factors.index, columns=[f"A{j + 1}" for j in range(n_assets)]
        )
        result = factorlab.grs_test(asset_df, factors)
        pvals.append(float(result.pvalue))

    arr = np.array(pvals)
    assert arr.size == 50
    assert abs(float(np.median(arr)) - 0.5) < 0.15


def test_grs_under_alternative_low_pvalue() -> None:
    """When alphas are non-zero the GRS test reliably rejects."""
    rng = np.random.default_rng(2024)
    n = 240
    k = 3
    n_assets = 5
    idx = pd.date_range("2000-01-31", periods=n, freq="ME")
    factors = pd.DataFrame(
        rng.normal(0.005, 0.04, size=(n, k)),
        index=idx,
        columns=[f"F{i + 1}" for i in range(k)],
    )
    betas = rng.normal(1.0, 0.2, size=(k, n_assets))
    eps = rng.normal(0.0, 0.015, size=(n, n_assets))
    alphas = np.array([0.010, 0.012, -0.008, 0.011, -0.009])
    asset = alphas + factors.to_numpy() @ betas + eps
    asset_df = pd.DataFrame(asset, index=idx, columns=[f"A{j + 1}" for j in range(n_assets)])
    result = factorlab.grs_test(asset_df, factors)
    assert float(result.pvalue) < 0.05


def test_grs_raises_when_n_exceeds_t_minus_k() -> None:
    """The test is undefined when ``N > T - K - 1``; we expect ``ValueError``."""
    rng = np.random.default_rng(0)
    t = 50
    k = 3
    n_assets = 100
    idx = pd.date_range("2010-01-31", periods=t, freq="ME")
    factors = pd.DataFrame(
        rng.normal(0.005, 0.04, size=(t, k)),
        index=idx,
        columns=[f"F{i + 1}" for i in range(k)],
    )
    assets = pd.DataFrame(
        rng.normal(0.0, 0.02, size=(t, n_assets)),
        index=idx,
        columns=[f"A{j + 1}" for j in range(n_assets)],
    )
    with pytest.raises(ValueError):
        factorlab.grs_test(assets, factors)


# ---------------------------------------------------------------------------
# helpers for the new test suite
# ---------------------------------------------------------------------------


def _make_assets_factors(
    seed: int = 0,
    t: int = 240,
    k: int = 3,
    n_assets: int = 5,
    alpha: float | np.ndarray = 0.0,
    sigma_eps: float = 0.015,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2000-01-31", periods=t, freq="ME")
    factors = pd.DataFrame(
        rng.normal(0.005, 0.04, size=(t, k)),
        index=idx,
        columns=[f"F{i + 1}" for i in range(k)],
    )
    betas = rng.normal(1.0, 0.2, size=(k, n_assets))
    eps = rng.normal(0.0, sigma_eps, size=(t, n_assets))
    asset = alpha + factors.to_numpy() @ betas + eps
    assets = pd.DataFrame(
        asset,
        index=idx,
        columns=[f"A{j + 1}" for j in range(n_assets)],
    )
    return assets, factors


# ---------------------------------------------------------------------------
# grs_test edge cases
# ---------------------------------------------------------------------------


def test_grs_empty_inner_alignment_raises() -> None:
    """Disjoint indices -> empty intersection -> ValueError."""
    rng = np.random.default_rng(0)
    idx_a = pd.date_range("2000-01-31", periods=60, freq="ME")
    idx_f = pd.date_range("2020-01-31", periods=60, freq="ME")
    assets = pd.DataFrame(
        rng.normal(size=(60, 3)),
        index=idx_a,
        columns=["A1", "A2", "A3"],
    )
    factors = pd.DataFrame(
        rng.normal(size=(60, 2)),
        index=idx_f,
        columns=["F1", "F2"],
    )
    with pytest.raises(ValueError, match="empty"):
        grs_test(assets, factors)


def test_grs_sample_too_small_raises() -> None:
    """T < N + K + 2 -> ValueError with explanatory message."""
    assets, factors = _make_assets_factors(seed=1, t=6, k=2, n_assets=3)
    with pytest.raises(ValueError, match="Sample too small"):
        grs_test(assets, factors)


def test_grs_n_large_relative_to_t_emits_warning() -> None:
    """N > T/3 should emit a UserWarning."""
    assets, factors = _make_assets_factors(seed=7, t=30, k=2, n_assets=12)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        grs_test(assets, factors)
    messages = [str(w.message) for w in caught]
    assert any("N=" in m and "T/3" in m for m in messages)


def test_grs_singular_residual_covariance_uses_pseudoinverse() -> None:
    """When two assets are linearly dependent, Sigma is singular and pinv is used."""
    rng = np.random.default_rng(11)
    t, k = 80, 2
    idx = pd.date_range("2010-01-31", periods=t, freq="ME")
    factors = pd.DataFrame(
        rng.normal(0.005, 0.04, size=(t, k)),
        index=idx,
        columns=["F1", "F2"],
    )
    betas = np.array([[1.0, 1.0, 1.0], [0.5, 0.5, 0.5]])
    eps = rng.normal(0.0, 0.01, size=(t, 1))
    base = factors.to_numpy() @ betas[:, :1] + eps
    # Three perfectly collinear asset columns -> residual cov rank-deficient
    asset = np.column_stack([base, base, base])
    assets = pd.DataFrame(asset, index=idx, columns=["A1", "A2", "A3"])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = grs_test(assets, factors)
    messages = [str(w.message) for w in caught]
    assert any("Residual covariance" in m and "pseudo-inverse" in m for m in messages)
    assert np.isfinite(result.statistic)


def test_grs_singular_factor_covariance_uses_pseudoinverse() -> None:
    """A duplicate factor column makes Omega_f singular -> pinv warning."""
    rng = np.random.default_rng(13)
    t = 240
    n_assets = 5
    idx = pd.date_range("2000-01-31", periods=t, freq="ME")
    f1 = rng.normal(0.005, 0.04, size=t)
    factors = pd.DataFrame({"F1": f1, "F2": f1.copy()}, index=idx)
    eps = rng.normal(0.0, 0.015, size=(t, n_assets))
    asset = factors.to_numpy() @ rng.normal(1.0, 0.2, size=(2, n_assets)) + eps
    assets = pd.DataFrame(
        asset, index=idx, columns=[f"A{j + 1}" for j in range(n_assets)]
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        grs_test(assets, factors)
    messages = [str(w.message) for w in caught]
    assert any("Factor covariance" in m and "pseudo-inverse" in m for m in messages)


def test_grs_result_metadata() -> None:
    assets, factors = _make_assets_factors(seed=42, t=120, k=3, n_assets=4)
    result = grs_test(assets, factors)
    assert isinstance(result, GRSResult)
    assert result.n_assets == 4
    assert result.n_factors == 3
    assert result.n_obs == 120
    assert result.df_numerator == 4
    assert result.df_denominator == 120 - 4 - 3
    assert result.factor_names == ("F1", "F2", "F3")
    assert result.asset_names == ("A1", "A2", "A3", "A4")
    assert isinstance(result.sample_start, pd.Timestamp)
    assert isinstance(result.sample_end, pd.Timestamp)
    assert result.factor_sharpe_sq >= 0.0
    assert 0.0 <= result.pvalue <= 1.0


# ---------------------------------------------------------------------------
# alpha_vector
# ---------------------------------------------------------------------------


def test_alpha_vector_matches_grs_alphas() -> None:
    """alpha_vector should return exactly the alphas reported by grs_test."""
    assets, factors = _make_assets_factors(seed=3, t=120, k=3, n_assets=4)
    alphas = alpha_vector(assets, factors)
    result = grs_test(assets, factors)
    assert isinstance(alphas, pd.Series)
    assert list(alphas.index) == ["A1", "A2", "A3", "A4"]
    assert alphas.name == "alpha"
    np.testing.assert_allclose(alphas.values, result.alphas.values, rtol=1e-10)


def test_alpha_vector_empty_inner_alignment_raises() -> None:
    idx_a = pd.date_range("2000-01-31", periods=30, freq="ME")
    idx_f = pd.date_range("2020-01-31", periods=30, freq="ME")
    assets = pd.DataFrame(np.zeros((30, 2)), index=idx_a, columns=["A1", "A2"])
    factors = pd.DataFrame(np.zeros((30, 1)), index=idx_f, columns=["F1"])
    with pytest.raises(ValueError, match="empty"):
        alpha_vector(assets, factors)


# ---------------------------------------------------------------------------
# max_sharpe_squared
# ---------------------------------------------------------------------------


def test_max_sharpe_squared_positive_for_positive_means() -> None:
    rng = np.random.default_rng(99)
    idx = pd.date_range("2000-01-31", periods=240, freq="ME")
    factors = pd.DataFrame(
        rng.normal(0.01, 0.04, size=(240, 3)),
        index=idx,
        columns=["F1", "F2", "F3"],
    )
    sr_sq = max_sharpe_squared(factors)
    assert sr_sq > 0.0
    assert np.isfinite(sr_sq)


def test_max_sharpe_squared_singular_emits_warning() -> None:
    rng = np.random.default_rng(101)
    idx = pd.date_range("2000-01-31", periods=120, freq="ME")
    f1 = rng.normal(0.005, 0.04, size=120)
    factors = pd.DataFrame({"F1": f1, "F2": f1.copy()}, index=idx)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        value = max_sharpe_squared(factors)
    messages = [str(w.message) for w in caught]
    assert any("singular" in m for m in messages)
    assert np.isfinite(value)


def test_max_sharpe_squared_empty_raises() -> None:
    factors = pd.DataFrame(
        {"F1": [np.nan, np.nan], "F2": [np.nan, np.nan]},
        index=pd.date_range("2024-01-31", periods=2, freq="ME"),
    )
    with pytest.raises(ValueError, match="empty"):
        max_sharpe_squared(factors)


# ---------------------------------------------------------------------------
# GRSResult.summary interpretation tiers
# ---------------------------------------------------------------------------


def _baseline_result() -> GRSResult:
    """Build a real GRSResult once; we mutate it via dataclasses.replace."""
    assets, factors = _make_assets_factors(seed=5, t=120, k=3, n_assets=4)
    return grs_test(assets, factors)


def test_summary_strong_rejection_tier() -> None:
    base = _baseline_result()
    r = replace(base, pvalue=0.001)
    text = r.summary()
    assert isinstance(text, str) and text
    assert "REJECTED" in text
    assert "1%" in text
    assert "F-statistic" in text
    assert "p-value" in text
    assert "df" in text


def test_summary_five_percent_tier() -> None:
    r = replace(_baseline_result(), pvalue=0.03)
    text = r.summary()
    assert "5% level" in text
    assert "F-statistic" in text


def test_summary_ten_percent_tier() -> None:
    r = replace(_baseline_result(), pvalue=0.08)
    text = r.summary()
    assert "Marginal evidence" in text


def test_summary_fail_to_reject_tier() -> None:
    r = replace(_baseline_result(), pvalue=0.5)
    text = r.summary()
    assert "Failed to reject" in text
    # The dof line is present in every tier.
    assert f"({r.df_numerator}, {r.df_denominator})" in text


def test_summary_includes_warning_when_n_large_vs_t() -> None:
    """N > T // 3 path appends a WARNING line in the summary footer."""
    base = _baseline_result()
    # Force the N > T // 3 condition without re-running the test.
    r = replace(base, n_assets=base.n_obs // 2)
    text = r.summary()
    assert "WARNING" in text
    assert "N > T/3" in text


def test_summary_has_no_warning_when_n_small_vs_t() -> None:
    base = _baseline_result()
    r = replace(base, n_assets=1, n_obs=300)
    text = r.summary()
    assert "WARNING" not in text
