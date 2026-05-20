from __future__ import annotations

from dataclasses import fields, is_dataclass

import numpy as np
import pandas as pd
import pytest

import factorlab


def test_diagnose_returns_diagnosticreport(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    """All non-optional fields of ``DiagnosticReport`` are populated."""
    # chow_results is optional (only filled when chow_test runs); skip it.
    optional_fields = {"chow_results"}
    result = factorlab.run_regression(synthetic_asset_returns, synthetic_factors_3)
    report = factorlab.diagnose(result)
    if is_dataclass(report):
        for f in fields(report):
            if f.name in optional_fields:
                continue
            assert getattr(report, f.name) is not None, f.name
    else:
        # Fall back to public attributes.
        for name in dir(report):
            if name.startswith("_"):
                continue
            value = getattr(report, name)
            if callable(value):
                continue
            assert value is not None, name


def test_chow_test_synthetic_break() -> None:
    """A structural break in alpha at obs 100 yields a small p-value."""
    rng = np.random.default_rng(11)
    n = 200
    idx = pd.date_range("2008-01-31", periods=n, freq="ME")
    mkt = rng.normal(0.005, 0.04, size=n)
    eps = rng.normal(0.0, 0.010, size=n)
    alphas = np.where(np.arange(n) < 100, -0.010, 0.015)
    y = alphas + 1.0 * mkt + eps
    returns = pd.Series(y, index=idx)
    factors = pd.DataFrame({"Mkt-RF": mkt}, index=idx)

    break_date = idx[100]
    stat, pval = factorlab.chow_test(returns, factors, break_date)
    assert np.isfinite(stat)
    assert pval < 0.01


def test_vif_independent_factors_near_one() -> None:
    """Independent factors have VIFs at most modestly above 1."""
    rng = np.random.default_rng(42)
    n = 300
    idx = pd.date_range("2000-01-31", periods=n, freq="ME")
    factors = pd.DataFrame(
        {
            "F1": rng.normal(0.0, 0.04, size=n),
            "F2": rng.normal(0.0, 0.04, size=n),
            "F3": rng.normal(0.0, 0.04, size=n),
        },
        index=idx,
    )
    y = pd.Series(rng.normal(0.0, 0.02, size=n), index=idx)
    result = factorlab.run_regression(y, factors)
    report = factorlab.diagnose(result)
    vif = pd.Series(report.vif) if not isinstance(report.vif, pd.Series) else report.vif
    # Drop the constant entry if present.
    vif = vif[[c for c in vif.index if str(c).lower() not in ("const", "intercept")]]
    assert (vif < 1.5).all()


def test_vif_collinear_factors_high() -> None:
    """When one column is a tiny perturbation of another, its VIF is huge."""
    rng = np.random.default_rng(99)
    n = 300
    idx = pd.date_range("2000-01-31", periods=n, freq="ME")
    f1 = rng.normal(0.0, 0.04, size=n)
    factors = pd.DataFrame(
        {
            "F1": f1,
            "F2": f1 + rng.normal(0.0, 0.0005, size=n),
            "F3": rng.normal(0.0, 0.04, size=n),
        },
        index=idx,
    )
    y = pd.Series(rng.normal(0.0, 0.02, size=n), index=idx)
    result = factorlab.run_regression(y, factors)
    report = factorlab.diagnose(result)
    vif = pd.Series(report.vif) if not isinstance(report.vif, pd.Series) else report.vif
    assert float(vif.loc["F2"]) > 10.0


# ---------------------------------------------------------------------------
# Helpers to build crafted DiagnosticReport objects for branch coverage.
# ---------------------------------------------------------------------------
def _make_report(**overrides):
    """Build a :class:`DiagnosticReport` with benign defaults for branch tests."""
    defaults = dict(
        durbin_watson=2.0,
        bp_lm=1.0,
        bp_pvalue=0.5,
        white_lm=1.0,
        white_pvalue=0.5,
        jb_stat=1.0,
        jb_pvalue=0.5,
        jb_skew=0.0,
        jb_kurtosis=3.0,
        vif=pd.Series(dtype=float, name="VIF"),
        condition_number=5.0,
        cooks_top=pd.DataFrame(columns=["date", "cooks_d", "residual"]),
        leverage_threshold=0.1,
        leverage_flagged=pd.Index([]),
    )
    defaults.update(overrides)
    return factorlab.DiagnosticReport(**defaults)


# ---------------------------------------------------------------------------
# DiagnosticReport.report() branch coverage
# ---------------------------------------------------------------------------
def test_report_positive_autocorrelation_branch() -> None:
    rep = _make_report(durbin_watson=1.0)
    text = rep.report()
    assert "positively autocorrelated" in text
    assert "DW = 1.00" in text


def test_report_negative_autocorrelation_branch() -> None:
    rep = _make_report(durbin_watson=2.9)
    assert "negatively autocorrelated" in rep.report()


def test_report_no_autocorrelation_branch() -> None:
    rep = _make_report(durbin_watson=2.0)
    assert "no meaningful residual autocorrelation" in rep.report()


def test_report_bp_significant_branch() -> None:
    rep = _make_report(bp_pvalue=0.01)
    assert "heteroskedastic" in rep.report()


def test_report_white_significant_branch() -> None:
    rep = _make_report(white_pvalue=0.001)
    assert "White test p" in rep.report()


def test_report_jb_significant_branch() -> None:
    rep = _make_report(jb_pvalue=0.001, jb_skew=1.2, jb_kurtosis=6.0)
    text = rep.report()
    assert "non-normal" in text
    assert "excess kurtosis = 3.00" in text


def test_report_jb_normal_branch() -> None:
    rep = _make_report(jb_pvalue=0.5)
    assert "approximately normal" in rep.report()


def test_report_vif_severe_branch() -> None:
    vif_series = pd.Series({"F1": 25.0, "F2": 1.5}, name="VIF")
    rep = _make_report(vif=vif_series)
    text = rep.report()
    assert "severe multicollinearity" in text
    assert "F1" in text


def test_report_vif_moderate_branch() -> None:
    vif_series = pd.Series({"F1": 6.5, "F2": 1.5}, name="VIF")
    rep = _make_report(vif=vif_series)
    text = rep.report()
    assert "multicollinear (VIF > 5)" in text


def test_report_vif_clean_branch() -> None:
    vif_series = pd.Series({"F1": 1.2, "F2": 1.5}, name="VIF")
    rep = _make_report(vif=vif_series)
    assert "no multicollinearity concern" in rep.report()


def test_report_condition_number_branch() -> None:
    rep = _make_report(condition_number=120.0)
    assert "poorly conditioned" in rep.report()


def test_report_cooks_and_leverage_branch() -> None:
    cooks = pd.DataFrame(
        {
            "date": [pd.Timestamp("2020-03-31"), pd.Timestamp("2020-04-30")],
            "cooks_d": [0.31, 0.10],
            "residual": [-0.072, 0.05],
        }
    )
    flagged = pd.Index([pd.Timestamp("2020-03-31"), pd.Timestamp("2020-04-30")])
    rep = _make_report(cooks_top=cooks, leverage_flagged=flagged, leverage_threshold=0.123)
    text = rep.report()
    assert "Most influential month: 2020-03" in text
    assert "leverage threshold 0.123" in text


def test_report_cooks_with_non_timestamp_date() -> None:
    cooks = pd.DataFrame(
        {
            "date": ["not-a-date"],
            "cooks_d": [0.5],
            "residual": [0.01],
        }
    )
    rep = _make_report(cooks_top=cooks)
    assert "Most influential month: not-a-date" in rep.report()


def test_report_chow_significant_and_nonsignificant() -> None:
    rep = _make_report(chow_results={"2008-09": (12.0, 0.001), "2010-01": (0.5, 0.7)})
    text = rep.report()
    assert "coefficients differ across the break" in text
    assert "no evidence of a structural break" in text


def test_report_stability_flag_branch() -> None:
    rep = _make_report(stability_flag=True)
    assert "time-varying" in rep.report()


def test_report_notes_appended() -> None:
    rep = _make_report(notes=["adjusted R^2 low"])
    assert "adjusted R^2 low" in rep.report()


# ---------------------------------------------------------------------------
# diagnose() error path
# ---------------------------------------------------------------------------
def test_diagnose_rejects_non_statsmodels_result() -> None:
    class FakeRaw:
        pass

    class FakeResult:
        def __init__(self):
            self.raw_result = FakeRaw()
            self.residuals = pd.Series([0.1, 0.2], index=pd.RangeIndex(2))

    with pytest.raises(ValueError, match=r"model\.exog"):
        factorlab.diagnose(FakeResult())  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# vif() error paths
# ---------------------------------------------------------------------------
def test_vif_rejects_non_dataframe() -> None:
    with pytest.raises(TypeError, match="DataFrame"):
        factorlab.vif(np.zeros((5, 2)))  # type: ignore[arg-type]


def test_vif_requires_two_columns() -> None:
    df = pd.DataFrame({"A": np.arange(10.0)})
    with pytest.raises(ValueError, match="at least two regressors"):
        factorlab.vif(df)


def test_vif_requires_enough_rows() -> None:
    df = pd.DataFrame({"A": [1.0, 2.0], "B": [3.0, 4.0]})
    with pytest.raises(ValueError, match="k\\+1 observations"):
        factorlab.vif(df)


def test_vif_independent_columns_near_one() -> None:
    rng = np.random.default_rng(1)
    df = pd.DataFrame(
        {"A": rng.normal(0, 1, 200), "B": rng.normal(0, 1, 200), "C": rng.normal(0, 1, 200)}
    )
    v = factorlab.vif(df)
    assert set(v.index) == {"A", "B", "C"}
    assert (v < 1.5).all()


def test_vif_engineered_collinearity_high() -> None:
    rng = np.random.default_rng(2)
    a = rng.normal(0, 1, 200)
    df = pd.DataFrame({"A": a, "B": a + rng.normal(0, 1e-4, 200), "C": rng.normal(0, 1, 200)})
    v = factorlab.vif(df)
    assert v.loc["B"] > 10.0


# ---------------------------------------------------------------------------
# cooks_distance()
# ---------------------------------------------------------------------------
def test_cooks_distance_rejects_non_positive_top(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    fit = factorlab.run_regression(synthetic_asset_returns, synthetic_factors_3)
    with pytest.raises(ValueError, match="positive integer"):
        factorlab.cooks_distance(fit, top=0)
    with pytest.raises(ValueError, match="positive integer"):
        factorlab.cooks_distance(fit, top=-3)


def test_cooks_distance_returns_n_rows_and_expected_columns(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    fit = factorlab.run_regression(synthetic_asset_returns, synthetic_factors_3)
    n = len(synthetic_asset_returns)
    df = factorlab.cooks_distance(fit, top=n)
    assert list(df.columns) == ["date", "cooks_d", "residual", "leverage"]
    assert len(df) == n
    # Sorted by |cooks_d| descending.
    abs_cd = df["cooks_d"].abs().to_numpy()
    assert (abs_cd[:-1] >= abs_cd[1:] - 1e-12).all()


# ---------------------------------------------------------------------------
# chow_test() error paths
# ---------------------------------------------------------------------------
def test_chow_test_break_outside_sample_raises(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    too_early = synthetic_asset_returns.index.min() - pd.Timedelta(days=365)
    with pytest.raises(ValueError, match="outside the aligned sample"):
        factorlab.chow_test(synthetic_asset_returns, synthetic_factors_3, too_early)
    too_late = synthetic_asset_returns.index.max() + pd.Timedelta(days=365)
    with pytest.raises(ValueError, match="outside the aligned sample"):
        factorlab.chow_test(synthetic_asset_returns, synthetic_factors_3, too_late)


def test_chow_test_subsample_too_small_raises(
    synthetic_asset_returns: pd.Series,
    synthetic_factors_3: pd.DataFrame,
) -> None:
    # Break just after the start so the pre-sample is empty (n_pre < k+2).
    near_start = synthetic_asset_returns.index[1]
    with pytest.raises(ValueError, match="sub-sample needs at least"):
        factorlab.chow_test(synthetic_asset_returns, synthetic_factors_3, near_start)


# ---------------------------------------------------------------------------
# rolling_stability_flag()
# ---------------------------------------------------------------------------
def test_rolling_stability_flag_stable_returns_false() -> None:
    idx = pd.date_range("2010-01-31", periods=50, freq="ME")
    # Nearly constant betas -> std is large enough but deviation is tiny.
    rng = np.random.default_rng(5)
    rolling = pd.DataFrame(
        {
            "Mkt-RF": 1.0 + rng.normal(0.0, 0.01, 50),
            "SMB": 0.3 + rng.normal(0.0, 0.01, 50),
        },
        index=idx,
    )
    full = pd.Series({"Mkt-RF": 1.0, "SMB": 0.3})
    assert factorlab.rolling_stability_flag(rolling, full, threshold=3.0) is False


def test_rolling_stability_flag_unstable_returns_true() -> None:
    idx = pd.date_range("2010-01-31", periods=60, freq="ME")
    # Big regime shift halfway through.
    betas = np.concatenate([np.full(30, 1.0), np.full(30, 2.5)])
    rolling = pd.DataFrame({"Mkt-RF": betas, "SMB": np.full(60, 0.3)}, index=idx)
    full = pd.Series({"Mkt-RF": 1.0, "SMB": 0.3})
    assert factorlab.rolling_stability_flag(rolling, full, threshold=0.1) is True


def test_rolling_stability_flag_empty_raises() -> None:
    with pytest.raises(ValueError, match="empty"):
        factorlab.rolling_stability_flag(pd.DataFrame(), pd.Series(dtype=float))


def test_rolling_stability_flag_mismatched_names_raises() -> None:
    idx = pd.date_range("2010-01-31", periods=10, freq="ME")
    rolling = pd.DataFrame({"X": np.linspace(0, 1, 10)}, index=idx)
    full = pd.Series({"Y": 1.0})
    with pytest.raises(ValueError, match="no factor names"):
        factorlab.rolling_stability_flag(rolling, full)


def test_rolling_stability_flag_zero_variance_column_returns_false() -> None:
    """A factor whose rolling beta is perfectly constant skips the SD check."""
    idx = pd.date_range("2010-01-31", periods=30, freq="ME")
    rolling = pd.DataFrame({"X": np.ones(30), "Y": np.ones(30)}, index=idx)
    full = pd.Series({"X": 1.0, "Y": 1.0})
    assert factorlab.rolling_stability_flag(rolling, full) is False
