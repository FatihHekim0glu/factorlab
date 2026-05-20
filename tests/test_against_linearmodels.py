from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

linearmodels = pytest.importorskip("linearmodels")

import factorlab  # noqa: E402  (after importorskip guard)


def test_coefficients_match_linearmodels_tradedfactormodel() -> None:
    """``run_regression`` matches ``linearmodels.asset_pricing.TradedFactorModel``.

    Both fit OLS time-series regressions with an intercept, so the point
    estimates must agree to numerical precision. Standard errors are *not*
    compared: ``factorlab`` defaults to HAC (Newey-West) whereas
    ``TradedFactorModel`` defaults to a different covariance estimator.
    """
    rng = np.random.default_rng(20240601)
    n = 240
    idx = pd.date_range("2004-01-31", periods=n, freq="ME")
    factors = pd.DataFrame(
        {
            "Mkt-RF": rng.normal(0.006, 0.045, size=n),
            "SMB": rng.normal(0.001, 0.025, size=n),
            "HML": rng.normal(0.002, 0.022, size=n),
        },
        index=idx,
    )
    true_alpha = np.array([0.0015, -0.0010, 0.0005])
    true_betas = np.array(
        [
            [1.10, 0.20, 0.10],
            [0.90, -0.10, 0.25],
            [1.05, 0.30, -0.15],
        ]
    )
    eps = rng.normal(0.0, 0.013, size=(n, 3))
    asset_panel = true_alpha + factors.to_numpy() @ true_betas.T + eps
    portfolios = pd.DataFrame(
        asset_panel, index=idx, columns=["A1", "A2", "A3"]
    )

    from linearmodels.asset_pricing import TradedFactorModel

    lm_res = TradedFactorModel(portfolios=portfolios, factors=factors).fit()
    # Per-asset coefficients live in ``betas`` (rows = assets, cols = factors)
    # and the intercepts in ``alphas``.
    lm_alphas = np.asarray(lm_res.alphas)
    lm_betas = np.asarray(lm_res.betas)

    for i, asset in enumerate(portfolios.columns):
        result = factorlab.run_regression(portfolios[asset], factors, cov_type="nonrobust")
        np.testing.assert_allclose(
            float(result.alpha), float(lm_alphas[i]), rtol=1e-8, atol=1e-10
        )
        betas = np.asarray(
            result.betas.to_numpy() if hasattr(result.betas, "to_numpy") else result.betas
        ).ravel()
        np.testing.assert_allclose(betas, lm_betas[i], rtol=1e-8, atol=1e-10)
