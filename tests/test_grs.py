from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import factorlab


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
