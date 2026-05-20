from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

import factorlab
from factorlab.attribution import attribution_by_period, waterfall_frame


def test_attribution_closes_within_5bps(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    """The attribution residual versus realised return is below 5 basis points."""
    result = factorlab.run_regression(synthetic_asset_returns, synthetic_factors_3)
    attr = factorlab.attribution(
        result,
        asset_returns=synthetic_asset_returns,
        factor_returns=synthetic_factors_3,
    )
    gap = float(getattr(attr, "closure_gap_bps", attr.closure_gap_bps))
    assert abs(gap) < 5.0


def test_attribution_signs_match_factor_directions() -> None:
    """A positive-mean factor with positive beta gives a positive contribution."""
    rng = np.random.default_rng(123)
    n = 200
    idx = pd.date_range("2008-01-31", periods=n, freq="ME")
    mkt = rng.normal(0.012, 0.04, size=n)  # mean clearly > 0
    smb = rng.normal(0.000, 0.025, size=n)
    hml = rng.normal(0.000, 0.020, size=n)
    factors = pd.DataFrame({"Mkt-RF": mkt, "SMB": smb, "HML": hml}, index=idx)
    eps = rng.normal(0.0, 0.012, size=n)
    y = 0.001 + 1.2 * mkt + 0.0 * smb + 0.0 * hml + eps
    returns = pd.Series(y, index=idx, name="asset")

    result = factorlab.run_regression(returns, factors)
    attr = factorlab.attribution(result, asset_returns=returns, factor_returns=factors)
    contribs = attr.contributions
    if isinstance(contribs, pd.DataFrame):
        mkt_contrib = float(contribs["Mkt-RF"].sum())
    else:
        mkt_contrib = float(pd.Series(contribs).loc["Mkt-RF"])
    assert mkt_contrib > 0.0


def test_waterfall_frame_has_required_columns(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    """The waterfall frame exposes the columns the plotter consumes."""
    result = factorlab.run_regression(synthetic_asset_returns, synthetic_factors_3)
    attr = factorlab.attribution(
        result,
        asset_returns=synthetic_asset_returns,
        factor_returns=synthetic_factors_3,
    )
    frame = attr.waterfall_frame()
    assert isinstance(frame, pd.DataFrame)
    required = {"label", "value", "measure"}
    cols = {str(c).lower() for c in frame.columns}
    assert required.issubset(cols)


def test_attribution_with_constant_rf_series(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    """Passing rf as a Series populates the RF bar (regression for align_inner fix).

    A non-zero rf bar by construction widens the closure identity (which only
    closes against the asset's own arithmetic mean); the asset already embeds
    its own implicit rf, so we simply verify the rf-aware branch runs and
    contributes the expected annualised value to the RF bar.
    """
    rf_value = 0.0025
    rf = pd.Series(rf_value, index=synthetic_asset_returns.index, name="rf")
    result = factorlab.run_regression(synthetic_asset_returns, synthetic_factors_3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        attr = factorlab.attribution(
            result,
            asset_returns=synthetic_asset_returns,
            factor_returns=synthetic_factors_3,
            rf=rf,
        )
    contributions = attr.contributions
    assert "RF" in contributions.index
    expected_rf_bar = rf_value * result.periods_per_year
    assert float(contributions.loc["RF"]) == pytest.approx(expected_rf_bar, abs=1e-10)


def test_attribution_without_rf_has_zero_rf_bar(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    """When rf is None the RF contribution is exactly zero."""
    result = factorlab.run_regression(synthetic_asset_returns, synthetic_factors_3)
    attr = factorlab.attribution(
        result,
        asset_returns=synthetic_asset_returns,
        factor_returns=synthetic_factors_3,
        rf=None,
    )
    assert float(attr.contributions.loc["RF"]) == 0.0


def test_attribution_warns_when_closure_gap_exceeds_threshold(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    """Mismatched factor sample inflates the closure gap and triggers a warning."""
    result = factorlab.run_regression(synthetic_asset_returns, synthetic_factors_3)
    # Perturb the factor sample so the betas/sample no longer reconcile.
    perturbed = synthetic_factors_3 + 0.05
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        attr = factorlab.attribution(
            result,
            asset_returns=synthetic_asset_returns,
            factor_returns=perturbed,
        )
    assert any("closure gap" in str(w.message).lower() for w in caught)
    assert abs(attr.closure_gap_bps) > 5.0


def test_attribution_missing_factor_columns_raises(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    """Dropping a required factor column triggers a ValueError listing it."""
    result = factorlab.run_regression(synthetic_asset_returns, synthetic_factors_3)
    partial = synthetic_factors_3.drop(columns=["HML"])
    with pytest.raises(ValueError, match="HML"):
        factorlab.attribution(
            result,
            asset_returns=synthetic_asset_returns,
            factor_returns=partial,
        )


def test_attribution_by_period_missing_factor_columns_raises(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    """``attribution_by_period`` validates required factor columns too."""
    result = factorlab.run_regression(synthetic_asset_returns, synthetic_factors_3)
    partial = synthetic_factors_3.drop(columns=["SMB"])
    with pytest.raises(ValueError, match="SMB"):
        attribution_by_period(
            result,
            asset_returns=synthetic_asset_returns,
            factor_returns=partial,
        )


def test_attribution_empty_after_align_raises(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    """A disjoint rf index empties the aligned sample and raises ValueError.

    Routed through the rf branch (``_align_attribution_inputs``) so that the
    inner ``pd.concat`` returns an empty frame, exercising the n_obs == 0
    guard in :func:`attribution`.
    """
    result = factorlab.run_regression(synthetic_asset_returns, synthetic_factors_3)
    rf = pd.Series(
        0.001,
        index=synthetic_asset_returns.index + pd.DateOffset(years=80),
        name="rf",
    )
    with pytest.raises(ValueError, match="empty"):
        factorlab.attribution(
            result,
            asset_returns=synthetic_asset_returns,
            factor_returns=synthetic_factors_3,
            rf=rf,
        )


def test_waterfall_frame_column_contract_and_total_row(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    """The waterfall frame ends with a ``measure == 'total'`` row labelled 'Total'."""
    result = factorlab.run_regression(synthetic_asset_returns, synthetic_factors_3)
    frame = waterfall_frame(
        result,
        asset_returns=synthetic_asset_returns,
        factor_returns=synthetic_factors_3,
    )
    assert list(frame.columns) == ["label", "value", "measure", "text", "color"]
    last = frame.iloc[-1]
    assert last["label"] == "Total"
    assert last["measure"] == "total"
    # RF anchors the waterfall as an absolute bar.
    assert frame.iloc[0]["label"] == "RF"
    assert frame.iloc[0]["measure"] == "absolute"


def test_waterfall_frame_alpha_significance_stars() -> None:
    """A strong positive alpha produces ``***`` significance stars on the Alpha bar."""
    rng = np.random.default_rng(2024)
    n = 240
    idx = pd.date_range("2000-01-31", periods=n, freq="ME")
    mkt = rng.normal(0.005, 0.04, size=n)
    factors = pd.DataFrame({"Mkt-RF": mkt}, index=idx)
    eps = rng.normal(0.0, 0.005, size=n)
    # Strong alpha relative to noise; t-stat will easily exceed 2.58 (p<0.01).
    y = 0.01 + 1.0 * mkt + eps
    returns = pd.Series(y, index=idx, name="asset")
    result = factorlab.run_regression(returns, factors)
    attr = factorlab.attribution(result, asset_returns=returns, factor_returns=factors)
    frame = attr.waterfall_frame()
    alpha_row = frame.loc[frame["label"] == "Alpha"].iloc[0]
    assert "***" in alpha_row["text"]


def test_as_table_structure_and_components(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    """``as_table`` returns a four-column DataFrame with the expected components."""
    result = factorlab.run_regression(synthetic_asset_returns, synthetic_factors_3)
    attr = factorlab.attribution(
        result,
        asset_returns=synthetic_asset_returns,
        factor_returns=synthetic_factors_3,
    )
    table = attr.as_table()
    assert list(table.columns) == [
        "Component",
        "Loading",
        "Factor avg (ann)",
        "Contribution",
    ]
    components = list(table["Component"])
    assert components == ["RF", "Mkt-RF", "SMB", "HML", "Alpha"]
    # Loadings: NaN for RF and Alpha, finite for factor rows.
    loadings = table.set_index("Component")["Loading"]
    assert np.isnan(loadings.loc["RF"])
    assert np.isnan(loadings.loc["Alpha"])
    assert np.isfinite(loadings.loc["Mkt-RF"])


def test_attribution_by_period_yearly(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    """Yearly resampling yields one row per calendar year with the documented columns."""
    result = factorlab.run_regression(synthetic_asset_returns, synthetic_factors_3)
    by_year = attribution_by_period(
        result,
        asset_returns=synthetic_asset_returns,
        factor_returns=synthetic_factors_3,
        freq="YE",
    )
    expected_columns = [
        "RF",
        "Mkt-RF",
        "SMB",
        "HML",
        "Alpha",
        "Total_geometric",
        "Total_arithmetic",
    ]
    assert list(by_year.columns) == expected_columns
    expected_years = synthetic_asset_returns.index.year.unique()
    assert len(by_year) == len(expected_years)


def test_attribution_by_period_with_rf(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    """Supplying a constant rf series yields a non-zero RF column per period."""
    result = factorlab.run_regression(synthetic_asset_returns, synthetic_factors_3)
    rf = pd.Series(0.001, index=synthetic_asset_returns.index, name="rf")
    by_year = attribution_by_period(
        result,
        asset_returns=synthetic_asset_returns,
        factor_returns=synthetic_factors_3,
        rf=rf,
        freq="YE",
    )
    # Every period's RF entry should equal 0.001 * months_in_period > 0.
    assert (by_year["RF"] > 0.0).all()


def test_attribution_by_period_empty_sample_raises(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    """Disjoint rf index raises ValueError from ``attribution_by_period``."""
    result = factorlab.run_regression(synthetic_asset_returns, synthetic_factors_3)
    rf = pd.Series(
        0.001,
        index=synthetic_asset_returns.index + pd.DateOffset(years=80),
        name="rf",
    )
    with pytest.raises(ValueError):
        attribution_by_period(
            result,
            asset_returns=synthetic_asset_returns,
            factor_returns=synthetic_factors_3,
            rf=rf,
        )


def test_attribution_periods_per_year_override(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    """Passing ``periods_per_year`` overrides the value stored on the result."""
    result = factorlab.run_regression(synthetic_asset_returns, synthetic_factors_3)
    attr_12 = factorlab.attribution(
        result,
        asset_returns=synthetic_asset_returns,
        factor_returns=synthetic_factors_3,
        periods_per_year=12,
    )
    attr_4 = factorlab.attribution(
        result,
        asset_returns=synthetic_asset_returns,
        factor_returns=synthetic_factors_3,
        periods_per_year=4,
    )
    assert attr_4.periods_per_year == 4
    assert attr_12.periods_per_year == 12
    # Alpha bar should scale linearly with periods_per_year.
    ratio = float(attr_12.contributions.loc["Alpha"]) / float(attr_4.contributions.loc["Alpha"])
    assert ratio == pytest.approx(3.0, rel=1e-9)


def test_significance_stars_handles_edge_cases() -> None:
    """``_significance_stars`` covers None, NaN, non-numeric, and each tier."""
    from factorlab.attribution import _pick_color, _significance_stars

    assert _significance_stars(None) == ""
    assert _significance_stars(float("nan")) == ""
    assert _significance_stars("abc") == ""  # type: ignore[arg-type]
    assert _significance_stars(0.005) == "***"
    assert _significance_stars(0.03) == "**"
    assert _significance_stars(0.08) == "*"
    assert _significance_stars(0.5) == ""
    # ``_pick_color`` is_total branch is otherwise inlined.
    assert _pick_color(0.0, is_total=True)
    assert _pick_color(0.01) != _pick_color(-0.01)


def test_attribution_nonpositive_gross_returns_nan_total() -> None:
    """A drawdown that wipes the asset out gives a NaN geometric total."""
    idx = pd.date_range("2020-01-31", periods=24, freq="ME")
    rng = np.random.default_rng(0)
    factors = pd.DataFrame({"Mkt-RF": rng.normal(0.0, 0.01, size=24)}, index=idx)
    returns = pd.Series(rng.normal(0.0, 0.01, size=24), index=idx, name="asset")
    # Force the first month to -100% so (1 + r).prod() == 0.
    returns.iloc[0] = -1.0
    result = factorlab.run_regression(returns, factors)
    attr = factorlab.attribution(
        result,
        asset_returns=returns,
        factor_returns=factors,
    )
    assert np.isnan(attr.total_return)
