from __future__ import annotations

from dataclasses import fields, is_dataclass

import numpy as np
import pandas as pd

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
