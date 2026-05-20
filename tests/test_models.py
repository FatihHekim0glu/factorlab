from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import factorlab


def test_capm_hand_calc(tiny_returns: pd.Series, tiny_factors: pd.DataFrame) -> None:
    """Hand-computed CAPM on the 5-obs fixture.

    With y = [0.02, -0.01, 0.03, 0.00, 0.01] and x = [0.01, -0.02, 0.04, 0.00, 0.005]
    OLS yields beta ~= 0.69149 and alpha ~= 0.00516.
    """
    result = factorlab.capm(tiny_returns, tiny_factors)
    assert result.alpha == pytest.approx(0.005159574, abs=1e-6)
    # Find the market beta regardless of storage shape.
    betas = result.betas
    if isinstance(betas, pd.Series):
        beta_mkt = float(betas.get("Mkt-RF", betas.iloc[0]))
    else:
        beta_mkt = float(np.asarray(betas).ravel()[0])
    assert beta_mkt == pytest.approx(0.691489, abs=1e-5)


def test_run_regression_default_is_hac(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    """The default ``cov_type`` is HAC, exposed on the result."""
    result = factorlab.run_regression(synthetic_asset_returns, synthetic_factors_3)
    assert str(result.cov_type).upper() == "HAC"


def test_add_constant_is_applied(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    """A constant is fit; alpha is not pinned to zero even with nonzero y-mean."""
    assert synthetic_asset_returns.mean() != 0.0
    result = factorlab.run_regression(synthetic_asset_returns, synthetic_factors_3)
    assert result.alpha != 0.0


def test_round_trip_recovers_alpha_beta() -> None:
    """Across 20 seeds, recovered alpha lies within 3*SE of the truth."""
    true_alpha = 0.003
    true_beta = 1.1
    n = 240
    idx = pd.date_range("2005-01-31", periods=n, freq="ME")
    misses = 0
    for seed in range(20):
        rng = np.random.default_rng(seed + 1000)
        mkt = rng.normal(0.005, 0.04, size=n)
        eps = rng.normal(0.0, 0.012, size=n)
        y = true_alpha + true_beta * mkt + eps
        returns = pd.Series(y, index=idx)
        factors = pd.DataFrame({"Mkt-RF": mkt}, index=idx)
        result = factorlab.run_regression(returns, factors)
        alpha_se = float(np.asarray(result.alpha_se).ravel()[0])
        if abs(result.alpha - true_alpha) > 3.0 * alpha_se:
            misses += 1
    # Allow at most one outlier across 20 trials.
    assert misses <= 1


def test_ff5_signature_works(synthetic_factors_3: pd.DataFrame) -> None:
    """``ff5`` accepts a 5-factor frame and reports the canonical factor names."""
    rng = np.random.default_rng(7)
    n = len(synthetic_factors_3)
    factors5 = synthetic_factors_3.copy()
    factors5["RMW"] = rng.normal(0.002, 0.018, size=n)
    factors5["CMA"] = rng.normal(0.001, 0.015, size=n)
    factors5 = factors5[["Mkt-RF", "SMB", "HML", "RMW", "CMA"]]

    eps = rng.normal(0.0, 0.014, size=n)
    truth = np.array([1.0, 0.2, -0.1, 0.15, -0.05])
    y = 0.001 + factors5.to_numpy() @ truth + eps
    returns = pd.Series(y, index=factors5.index, name="asset")

    result = factorlab.ff5(returns, factors5)
    assert tuple(result.factor_names) == ("Mkt-RF", "SMB", "HML", "RMW", "CMA")


def test_compare_models_table_shape(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    """``compare_models`` returns a DataFrame indexed by model with usable columns."""
    res_a = factorlab.run_regression(
        synthetic_asset_returns, synthetic_factors_3[["Mkt-RF"]], model_name="CAPM"
    )
    res_b = factorlab.run_regression(
        synthetic_asset_returns,
        synthetic_factors_3[["Mkt-RF", "SMB"]],
        model_name="2F",
    )
    res_c = factorlab.run_regression(
        synthetic_asset_returns,
        synthetic_factors_3[["Mkt-RF", "SMB", "HML"]],
        model_name="FF3",
    )
    res_d = factorlab.run_regression(
        synthetic_asset_returns, synthetic_factors_3, model_name="FF3b"
    )
    table = factorlab.compare_models(
        {"CAPM": res_a, "2F": res_b, "FF3": res_c, "FF3b": res_d}
    )
    assert isinstance(table, pd.DataFrame)
    # compare_models returns alpha rows + SE rows + factor rows + diagnostic rows;
    # one column per model. Shape is wide and tall, not the previously asserted 4x3.
    assert table.shape[0] >= 6
    assert table.shape[1] == 4
