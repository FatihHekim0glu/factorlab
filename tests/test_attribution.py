from __future__ import annotations

import numpy as np
import pandas as pd

import factorlab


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
    attr = factorlab.attribution(
        result, asset_returns=returns, factor_returns=factors
    )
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
