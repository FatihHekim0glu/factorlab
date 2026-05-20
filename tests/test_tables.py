from __future__ import annotations

import dataclasses

import pandas as pd
import pytest

import factorlab
from factorlab.tables import (
    ascii_table,
    coefficient_grid,
    compare_table,
    latex_table,
    regression_table,
)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _fit_full(returns: pd.Series, factors: pd.DataFrame):
    """Fit a 3-factor regression on the synthetic fixture."""
    return factorlab.run_regression(returns, factors, model_name="FF3")


def _fit_mkt_only(returns: pd.Series, factors: pd.DataFrame):
    """Fit a single-factor (Mkt-RF) regression."""
    return factorlab.run_regression(
        returns, factors[["Mkt-RF"]], model_name="CAPM"
    )


def _override_alpha_pvalue(result, pvalue: float):
    """Return a copy of result with the alpha p-value swapped."""
    return dataclasses.replace(result, alpha_pvalue=pvalue)


def _override_beta_pvalue(result, factor: str, pvalue: float):
    """Return a copy of result with one factor p-value swapped."""
    new_pvalues = result.betas_pvalue.copy()
    new_pvalues[factor] = pvalue
    return dataclasses.replace(result, betas_pvalue=new_pvalues)


# ---------------------------------------------------------------------------
# regression_table
# ---------------------------------------------------------------------------


def test_regression_table_columns_are_canonical(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    result = _fit_full(synthetic_asset_returns, synthetic_factors_3)
    table = regression_table(result)
    assert list(table.columns) == [
        "Coefficient",
        "SE",
        "t-stat",
        "p-value",
        "95% CI lower",
        "95% CI upper",
        "Stars",
    ]


def test_regression_table_row_order_includes_alpha_then_factors(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    result = _fit_full(synthetic_asset_returns, synthetic_factors_3)
    table = regression_table(result)
    assert list(table.index) == [
        "Alpha (per-period)",
        "Alpha (annualized)",
        "Mkt-RF",
        "SMB",
        "HML",
    ]


def test_regression_table_annualized_row_has_nan_inference(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    result = _fit_full(synthetic_asset_returns, synthetic_factors_3)
    table = regression_table(result)
    row = table.loc["Alpha (annualized)"]
    assert pd.isna(row["SE"])
    assert pd.isna(row["t-stat"])
    assert pd.isna(row["p-value"])
    assert pd.isna(row["95% CI lower"])
    assert pd.isna(row["95% CI upper"])


def test_regression_table_annualized_coefficient_matches_result(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    result = _fit_full(synthetic_asset_returns, synthetic_factors_3)
    table = regression_table(result, decimals=6)
    assert table.loc["Alpha (annualized)", "Coefficient"] == pytest.approx(
        result.alpha_annualized, abs=1e-6
    )


def test_regression_table_decimals_controls_precision(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    result = _fit_full(synthetic_asset_returns, synthetic_factors_3)
    t2 = regression_table(result, decimals=2)
    t6 = regression_table(result, decimals=6)
    # decimals=2 rounds harder than decimals=6 ⇒ values differ.
    assert t2.loc["Mkt-RF", "Coefficient"] != t6.loc["Mkt-RF", "Coefficient"]


def test_regression_table_factor_coefficient_matches_result(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    result = _fit_full(synthetic_asset_returns, synthetic_factors_3)
    table = regression_table(result, decimals=6)
    assert table.loc["Mkt-RF", "Coefficient"] == pytest.approx(
        float(result.betas["Mkt-RF"]), abs=1e-6
    )


# ---------------------------------------------------------------------------
# Significance star buckets — exercises _stars via regression_table
# ---------------------------------------------------------------------------


def test_stars_three_for_pvalue_below_one_percent(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    result = _fit_full(synthetic_asset_returns, synthetic_factors_3)
    forced = _override_alpha_pvalue(result, 0.005)
    table = regression_table(forced)
    assert table.loc["Alpha (per-period)", "Stars"] == "***"


def test_stars_two_for_pvalue_below_five_percent(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    result = _fit_full(synthetic_asset_returns, synthetic_factors_3)
    forced = _override_alpha_pvalue(result, 0.025)
    table = regression_table(forced)
    assert table.loc["Alpha (per-period)", "Stars"] == "**"


def test_stars_one_for_pvalue_below_ten_percent(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    result = _fit_full(synthetic_asset_returns, synthetic_factors_3)
    forced = _override_alpha_pvalue(result, 0.075)
    table = regression_table(forced)
    assert table.loc["Alpha (per-period)", "Stars"] == "*"


def test_stars_empty_for_pvalue_at_or_above_ten_percent(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    result = _fit_full(synthetic_asset_returns, synthetic_factors_3)
    forced = _override_alpha_pvalue(result, 0.50)
    table = regression_table(forced)
    assert table.loc["Alpha (per-period)", "Stars"] == ""


def test_annualized_stars_mirror_per_period_pvalue(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    result = _fit_full(synthetic_asset_returns, synthetic_factors_3)
    forced = _override_alpha_pvalue(result, 0.001)
    table = regression_table(forced)
    assert table.loc["Alpha (annualized)", "Stars"] == "***"


# ---------------------------------------------------------------------------
# compare_table
# ---------------------------------------------------------------------------


def test_compare_table_raises_on_empty_results() -> None:
    with pytest.raises(ValueError, match="at least one"):
        compare_table({})


def test_compare_table_single_model_has_one_column(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    result = _fit_full(synthetic_asset_returns, synthetic_factors_3)
    table = compare_table({"FF3": result})
    assert list(table.columns) == ["FF3"]


def test_compare_table_multi_model_has_all_columns(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    capm = _fit_mkt_only(synthetic_asset_returns, synthetic_factors_3)
    ff3 = _fit_full(synthetic_asset_returns, synthetic_factors_3)
    table = compare_table({"CAPM": capm, "FF3": ff3})
    assert list(table.columns) == ["CAPM", "FF3"]


def test_compare_table_preserves_factor_union_order(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    capm = _fit_mkt_only(synthetic_asset_returns, synthetic_factors_3)
    ff3 = _fit_full(synthetic_asset_returns, synthetic_factors_3)
    table = compare_table({"CAPM": capm, "FF3": ff3})
    # Mkt-RF appears in CAPM first, then SMB and HML come from FF3.
    factor_rows = [r for r in table.index if r in {"Mkt-RF", "SMB", "HML"}]
    assert factor_rows == ["Mkt-RF", "SMB", "HML"]


def test_compare_table_missing_factor_is_empty_string(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    capm = _fit_mkt_only(synthetic_asset_returns, synthetic_factors_3)
    ff3 = _fit_full(synthetic_asset_returns, synthetic_factors_3)
    table = compare_table({"CAPM": capm, "FF3": ff3})
    assert table.loc["SMB", "CAPM"] == ""


def test_compare_table_missing_factor_se_is_empty_string(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    capm = _fit_mkt_only(synthetic_asset_returns, synthetic_factors_3)
    ff3 = _fit_full(synthetic_asset_returns, synthetic_factors_3)
    table = compare_table({"CAPM": capm, "FF3": ff3})
    assert table.loc["(SMB SE)", "CAPM"] == ""


def test_compare_table_alpha_cell_carries_sign(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    result = _fit_full(synthetic_asset_returns, synthetic_factors_3)
    table = compare_table({"FF3": result})
    cell = table.loc["Alpha", "FF3"]
    assert cell.startswith("+") or cell.startswith("-")


def test_compare_table_alpha_se_is_parenthesized(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    result = _fit_full(synthetic_asset_returns, synthetic_factors_3)
    table = compare_table({"FF3": result})
    cell = table.loc["(Alpha SE)", "FF3"]
    assert cell.startswith("(") and cell.endswith(")")


def test_compare_table_factor_se_is_parenthesized(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    result = _fit_full(synthetic_asset_returns, synthetic_factors_3)
    table = compare_table({"FF3": result})
    cell = table.loc["(Mkt-RF SE)", "FF3"]
    assert cell.startswith("(") and cell.endswith(")")


def test_compare_table_diagnostics_rows_present(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    result = _fit_full(synthetic_asset_returns, synthetic_factors_3)
    table = compare_table({"FF3": result})
    for label in ["R²", "Adj R²", "F", "AIC", "BIC", "N"]:
        assert label in table.index


def test_compare_table_n_obs_is_integer_string(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    result = _fit_full(synthetic_asset_returns, synthetic_factors_3)
    table = compare_table({"FF3": result})
    assert table.loc["N", "FF3"] == str(result.n_obs)


def test_compare_table_decimals_changes_alpha_formatting(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    result = _fit_full(synthetic_asset_returns, synthetic_factors_3)
    cell_2 = compare_table({"FF3": result}, decimals=2).loc["Alpha", "FF3"]
    cell_6 = compare_table({"FF3": result}, decimals=6).loc["Alpha", "FF3"]
    assert cell_2 != cell_6


def test_compare_table_stars_appear_on_significant_coef(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    result = _fit_full(synthetic_asset_returns, synthetic_factors_3)
    forced = _override_beta_pvalue(result, "Mkt-RF", 0.001)
    table = compare_table({"FF3": forced})
    assert table.loc["Mkt-RF", "FF3"].endswith("***")


# ---------------------------------------------------------------------------
# coefficient_grid
# ---------------------------------------------------------------------------


def test_coefficient_grid_raises_on_empty_results() -> None:
    with pytest.raises(ValueError, match="at least one"):
        coefficient_grid({})


def test_coefficient_grid_rows_are_factor_union(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    capm = _fit_mkt_only(synthetic_asset_returns, synthetic_factors_3)
    ff3 = _fit_full(synthetic_asset_returns, synthetic_factors_3)
    grid = coefficient_grid({"CAPM": capm, "FF3": ff3})
    assert list(grid.index) == ["Mkt-RF", "SMB", "HML"]


def test_coefficient_grid_columns_match_input_keys(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    capm = _fit_mkt_only(synthetic_asset_returns, synthetic_factors_3)
    ff3 = _fit_full(synthetic_asset_returns, synthetic_factors_3)
    grid = coefficient_grid({"CAPM": capm, "FF3": ff3})
    assert list(grid.columns) == ["CAPM", "FF3"]


def test_coefficient_grid_missing_combo_is_nan(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    capm = _fit_mkt_only(synthetic_asset_returns, synthetic_factors_3)
    ff3 = _fit_full(synthetic_asset_returns, synthetic_factors_3)
    grid = coefficient_grid({"CAPM": capm, "FF3": ff3})
    assert pd.isna(grid.loc["SMB", "CAPM"])


def test_coefficient_grid_present_combo_matches_betas(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    ff3 = _fit_full(synthetic_asset_returns, synthetic_factors_3)
    grid = coefficient_grid({"FF3": ff3})
    assert grid.loc["Mkt-RF", "FF3"] == pytest.approx(
        float(ff3.betas["Mkt-RF"]), abs=1e-12
    )


def test_coefficient_grid_values_are_floats(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    ff3 = _fit_full(synthetic_asset_returns, synthetic_factors_3)
    grid = coefficient_grid({"FF3": ff3})
    assert grid["FF3"].dtype.kind == "f"


# ---------------------------------------------------------------------------
# ascii_table
# ---------------------------------------------------------------------------


def test_ascii_table_returns_string(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    result = _fit_full(synthetic_asset_returns, synthetic_factors_3)
    assert isinstance(ascii_table(result), str)


def test_ascii_table_default_width_horizontal_rules_have_80_chars(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    result = _fit_full(synthetic_asset_returns, synthetic_factors_3)
    out = ascii_table(result)
    assert "=" * 80 in out


def test_ascii_table_width_40_uses_shorter_separators(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    result = _fit_full(synthetic_asset_returns, synthetic_factors_3)
    out = ascii_table(result, width=40)
    assert "=" * 40 in out
    assert "=" * 80 not in out


def test_ascii_table_width_120_uses_longer_separators(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    result = _fit_full(synthetic_asset_returns, synthetic_factors_3)
    out = ascii_table(result, width=120)
    assert "=" * 120 in out


def test_ascii_table_includes_model_name(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    result = _fit_full(synthetic_asset_returns, synthetic_factors_3)
    out = ascii_table(result)
    assert "Factor Regression: FF3" in out


def test_ascii_table_includes_factor_names(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    result = _fit_full(synthetic_asset_returns, synthetic_factors_3)
    out = ascii_table(result)
    assert "Mkt-RF" in out
    assert "SMB" in out
    assert "HML" in out


def test_ascii_table_includes_significance_legend(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    result = _fit_full(synthetic_asset_returns, synthetic_factors_3)
    out = ascii_table(result)
    assert "Significance:" in out


def test_ascii_table_hac_lag_line_present_for_hac(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    # Default cov_type is HAC ⇒ the HAC lags line should appear.
    result = _fit_full(synthetic_asset_returns, synthetic_factors_3)
    out = ascii_table(result)
    assert "HAC lags" in out


def test_ascii_table_hac_lag_absent_for_nonrobust(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    result = factorlab.run_regression(
        synthetic_asset_returns,
        synthetic_factors_3,
        cov_type="nonrobust",
        model_name="FF3-OLS",
    )
    out = ascii_table(result)
    assert "HAC lags" not in out


def test_ascii_table_sample_dates_present(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    result = _fit_full(synthetic_asset_returns, synthetic_factors_3)
    out = ascii_table(result)
    assert str(result.sample_start.date()) in out
    assert str(result.sample_end.date()) in out


def test_ascii_table_uses_only_ascii(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    result = _fit_full(synthetic_asset_returns, synthetic_factors_3)
    out = ascii_table(result)
    assert out.encode("ascii", errors="strict")  # raises if non-ASCII present


# ---------------------------------------------------------------------------
# latex_table
# ---------------------------------------------------------------------------


def test_latex_table_bare_tabular_when_no_label_or_caption(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    result = _fit_full(synthetic_asset_returns, synthetic_factors_3)
    out = latex_table(result)
    assert "\\begin{tabular}" in out
    assert "\\begin{table}" not in out


def test_latex_table_omits_label_and_caption_by_default(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    result = _fit_full(synthetic_asset_returns, synthetic_factors_3)
    out = latex_table(result)
    assert "\\label{" not in out
    assert "\\caption{" not in out


def test_latex_table_with_label_wraps_in_table_env(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    result = _fit_full(synthetic_asset_returns, synthetic_factors_3)
    out = latex_table(result, label="tab:ff3")
    assert "\\begin{table}[ht]" in out
    assert "\\end{table}" in out


def test_latex_table_with_label_includes_label_directive(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    result = _fit_full(synthetic_asset_returns, synthetic_factors_3)
    out = latex_table(result, label="tab:ff3")
    assert "\\label{tab:ff3}" in out


def test_latex_table_with_caption_includes_caption_directive(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    result = _fit_full(synthetic_asset_returns, synthetic_factors_3)
    out = latex_table(result, caption="FF3 fit")
    assert "\\caption{FF3 fit}" in out


def test_latex_table_with_caption_only_still_wraps_in_table(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    result = _fit_full(synthetic_asset_returns, synthetic_factors_3)
    out = latex_table(result, caption="A caption")
    assert "\\begin{table}[ht]" in out


def test_latex_table_with_label_and_caption_includes_both(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    result = _fit_full(synthetic_asset_returns, synthetic_factors_3)
    out = latex_table(result, label="tab:ff3", caption="FF3 fit")
    assert "\\label{tab:ff3}" in out
    assert "\\caption{FF3 fit}" in out


def test_latex_table_escapes_underscores_in_factor_names(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    factors = synthetic_factors_3.rename(columns={"Mkt-RF": "Mkt_RF"})
    result = factorlab.run_regression(synthetic_asset_returns, factors)
    out = latex_table(result)
    assert "Mkt\\_RF" in out
    # The bare unescaped form should not appear as a row name.
    assert " Mkt_RF " not in out


def test_latex_table_contains_diagnostic_rows(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    result = _fit_full(synthetic_asset_returns, synthetic_factors_3)
    out = latex_table(result)
    for marker in ["$R^2$", "Adj $R^2$", "$F$", "AIC", "BIC", "$N$"]:
        assert marker in out


def test_latex_table_contains_alpha_rows(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    result = _fit_full(synthetic_asset_returns, synthetic_factors_3)
    out = latex_table(result)
    assert "Alpha (per-period)" in out
    assert "Alpha (annualized)" in out


def test_latex_table_includes_significance_footnote(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    result = _fit_full(synthetic_asset_returns, synthetic_factors_3)
    out = latex_table(result)
    assert "Significance:" in out
    assert "p<0.01" in out


def test_latex_table_significant_coef_carries_stars(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    result = _fit_full(synthetic_asset_returns, synthetic_factors_3)
    forced = _override_alpha_pvalue(result, 0.001)
    out = latex_table(forced)
    assert "***" in out


def test_latex_table_tabular_spec_is_lrrrr(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    result = _fit_full(synthetic_asset_returns, synthetic_factors_3)
    out = latex_table(result)
    assert "\\begin{tabular}{lrrrr}" in out
