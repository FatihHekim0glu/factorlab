from __future__ import annotations

import numpy as np
import pandas as pd

import factorlab


def test_resample_to_monthly() -> None:
    """Compounded monthly resampling equals ``(1 + r).resample('ME').prod() - 1``."""
    rng = np.random.default_rng(7)
    idx = pd.date_range("2022-01-03", periods=400, freq="B")
    daily = pd.Series(rng.normal(0.0005, 0.01, size=len(idx)), index=idx, name="r")
    expected = (1.0 + daily).resample("ME").prod() - 1.0
    actual = factorlab.resample_to_monthly(daily)
    common = expected.index.intersection(actual.index)
    assert len(common) > 0
    np.testing.assert_allclose(
        actual.loc[common].to_numpy(),
        expected.loc[common].to_numpy(),
        rtol=1e-10,
        atol=1e-12,
    )


def test_compute_excess_returns_aligns() -> None:
    """Excess returns inner-align on the index and subtract elementwise."""
    idx_a = pd.date_range("2023-01-31", periods=6, freq="ME")
    idx_b = pd.date_range("2023-03-31", periods=6, freq="ME")
    asset = pd.Series([0.01, 0.02, -0.005, 0.015, 0.0, -0.01], index=idx_a, name="A")
    rf = pd.Series([0.002] * 6, index=idx_b, name="rf")
    out = factorlab.compute_excess_returns(asset, rf)
    common = idx_a.intersection(idx_b)
    assert list(out.index) == list(common)
    np.testing.assert_allclose(
        out.to_numpy(),
        (asset.loc[common] - rf.loc[common]).to_numpy(),
        rtol=1e-12,
    )
