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
    table = factorlab.compare_models({"CAPM": res_a, "2F": res_b, "FF3": res_c, "FF3b": res_d})
    assert isinstance(table, pd.DataFrame)
    # compare_models returns alpha rows + SE rows + factor rows + diagnostic rows;
    # one column per model. Shape is wide and tall, not the previously asserted 4x3.
    assert table.shape[0] >= 6
    assert table.shape[1] == 4


def test_run_regression_hac_lags_explicit_override(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    """Explicit ``hac_lags`` overrides the Newey-West auto-selection."""
    res_auto = factorlab.run_regression(synthetic_asset_returns, synthetic_factors_3)
    res_forced = factorlab.run_regression(
        synthetic_asset_returns, synthetic_factors_3, hac_lags=12
    )
    auto_lags = res_auto.raw_result.cov_kwds["maxlags"]
    forced_lags = res_forced.raw_result.cov_kwds["maxlags"]
    assert forced_lags == 12
    assert forced_lags != auto_lags
    # Point estimates are identical; only SEs differ between lag choices.
    assert res_forced.alpha == pytest.approx(res_auto.alpha, abs=1e-12)
    assert res_forced.alpha_se != res_auto.alpha_se


@pytest.mark.parametrize("cov_type", ["HC0", "HC1", "HC2", "HC3", "nonrobust"])
def test_run_regression_cov_type_variants(
    cov_type: str,
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    """Every supported ``cov_type`` fits successfully and yields finite SEs."""
    result = factorlab.run_regression(
        synthetic_asset_returns, synthetic_factors_3, cov_type=cov_type
    )
    expected = cov_type if cov_type == "nonrobust" else cov_type.upper()
    assert result.cov_type == expected
    assert np.isfinite(result.alpha_se)
    assert result.alpha_se > 0.0
    assert result.betas_se.gt(0.0).all()


def test_run_regression_invalid_cov_type_raises(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    """Unsupported ``cov_type`` names raise ValueError."""
    with pytest.raises(ValueError, match="cov_type"):
        factorlab.run_regression(
            synthetic_asset_returns, synthetic_factors_3, cov_type="bogus"
        )


def test_capm_missing_factor_raises(synthetic_asset_returns: pd.Series) -> None:
    """``capm`` raises ValueError naming the missing ``Mkt-RF`` column."""
    factors = pd.DataFrame(
        {"SMB": np.linspace(0.0, 0.01, len(synthetic_asset_returns))},
        index=synthetic_asset_returns.index,
    )
    with pytest.raises(ValueError, match="Mkt-RF"):
        factorlab.capm(synthetic_asset_returns, factors)


def test_ff3_missing_factor_raises(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    """``ff3`` raises ValueError when a required factor is missing."""
    factors = synthetic_factors_3.drop(columns=["HML"])
    with pytest.raises(ValueError, match="HML"):
        factorlab.ff3(synthetic_asset_returns, factors)


def test_carhart4_missing_factor_raises(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    """``carhart4`` raises ValueError when ``Mom`` is absent."""
    with pytest.raises(ValueError, match="Mom"):
        factorlab.carhart4(synthetic_asset_returns, synthetic_factors_3)


def test_ff5_missing_factor_raises(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    """``ff5`` raises ValueError when ``RMW``/``CMA`` are absent."""
    with pytest.raises(ValueError, match="RMW|CMA"):
        factorlab.ff5(synthetic_asset_returns, synthetic_factors_3)


def test_ff6_missing_factor_raises(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    """``ff6`` raises ValueError listing the missing factor columns."""
    with pytest.raises(ValueError, match="RMW|CMA|Mom"):
        factorlab.ff6(synthetic_asset_returns, synthetic_factors_3)


def test_carhart4_full_fit(synthetic_asset_returns: pd.Series) -> None:
    """``carhart4`` runs end-to-end when all four factors are present."""
    rng = np.random.default_rng(11)
    n = len(synthetic_asset_returns)
    idx = synthetic_asset_returns.index
    factors = pd.DataFrame(
        {
            "Mkt-RF": rng.normal(0.005, 0.04, size=n),
            "SMB": rng.normal(0.001, 0.025, size=n),
            "HML": rng.normal(0.002, 0.020, size=n),
            "Mom": rng.normal(0.003, 0.030, size=n),
        },
        index=idx,
    )
    eps = rng.normal(0.0, 0.012, size=n)
    truth = np.array([1.0, 0.2, -0.1, 0.4])
    y = pd.Series(0.001 + factors.to_numpy() @ truth + eps, index=idx, name="asset")
    result = factorlab.carhart4(y, factors)
    assert tuple(result.factor_names) == ("Mkt-RF", "SMB", "HML", "Mom")
    assert result.model_name == "Carhart4"


def test_ff6_full_fit() -> None:
    """``ff6`` runs end-to-end when all six factors are present."""
    rng = np.random.default_rng(22)
    n = 240
    idx = pd.date_range("2000-01-31", periods=n, freq="ME")
    factors = pd.DataFrame(
        {
            "Mkt-RF": rng.normal(0.005, 0.04, size=n),
            "SMB": rng.normal(0.001, 0.025, size=n),
            "HML": rng.normal(0.002, 0.020, size=n),
            "RMW": rng.normal(0.002, 0.018, size=n),
            "CMA": rng.normal(0.001, 0.015, size=n),
            "Mom": rng.normal(0.003, 0.030, size=n),
        },
        index=idx,
    )
    eps = rng.normal(0.0, 0.013, size=n)
    truth = np.array([1.0, 0.2, -0.1, 0.15, -0.05, 0.3])
    y = pd.Series(0.0015 + factors.to_numpy() @ truth + eps, index=idx, name="asset")
    result = factorlab.ff6(y, factors)
    assert tuple(result.factor_names) == ("Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom")
    assert result.model_name == "FF6"


def test_compare_models_empty_raises() -> None:
    """``compare_models`` rejects an empty mapping."""
    with pytest.raises(ValueError, match="at least one"):
        factorlab.compare_models({})


def test_compare_models_single_model(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    """A single-model mapping yields a 1-column comparison table."""
    res = factorlab.run_regression(
        synthetic_asset_returns, synthetic_factors_3, model_name="FF3"
    )
    table = factorlab.compare_models({"FF3": res})
    assert table.shape[1] == 1
    assert list(table.columns) == ["FF3"]


def test_regression_result_to_dict_keys(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    """``to_dict`` exposes the documented keys and excludes ``raw_result``."""
    result = factorlab.run_regression(synthetic_asset_returns, synthetic_factors_3)
    payload = result.to_dict()
    expected_keys = {
        "model_name",
        "alpha",
        "alpha_annualized",
        "alpha_se",
        "alpha_tstat",
        "alpha_pvalue",
        "alpha_ci_lower",
        "alpha_ci_upper",
        "betas",
        "betas_se",
        "betas_tstat",
        "betas_pvalue",
        "betas_ci",
        "r_squared",
        "r_squared_adj",
        "f_statistic",
        "f_pvalue",
        "n_obs",
        "df_resid",
        "aic",
        "bic",
        "log_likelihood",
        "cov_type",
        "periods_per_year",
        "factor_names",
        "sample_start",
        "sample_end",
    }
    assert expected_keys.issubset(payload.keys())
    assert "raw_result" not in payload
    assert isinstance(payload["betas"], dict)
    assert isinstance(payload["sample_start"], str)


def test_regression_result_coef_table_shape(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    """``coef_table`` lists alpha first then each factor with the documented columns."""
    result = factorlab.run_regression(synthetic_asset_returns, synthetic_factors_3)
    table = result.coef_table()
    assert list(table.columns) == [
        "Coefficient",
        "SE",
        "t-stat",
        "p-value",
        "lower",
        "upper",
    ]
    assert list(table.index) == ["alpha", "Mkt-RF", "SMB", "HML"]
    assert table.loc["alpha", "Coefficient"] == pytest.approx(result.alpha, abs=1e-12)
    assert table.loc["Mkt-RF", "Coefficient"] == pytest.approx(
        float(result.betas["Mkt-RF"]), abs=1e-12
    )


def test_regression_result_summary_includes_metadata(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    """``summary`` carries the model header, sample range and HAC lags."""
    result = factorlab.run_regression(synthetic_asset_returns, synthetic_factors_3)
    text = result.summary()
    assert "Factor Regression" in text
    assert "Mkt-RF" in text
    assert "HAC" in text
    assert "HAC lags" in text


def test_regression_result_summary_nonrobust(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    """A non-HAC fit omits the ``HAC lags`` header line."""
    result = factorlab.run_regression(
        synthetic_asset_returns, synthetic_factors_3, cov_type="nonrobust"
    )
    text = result.summary()
    assert "HAC lags" not in text
    assert "nonrobust" in text
