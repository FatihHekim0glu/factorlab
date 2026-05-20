"""Gibbons-Ross-Shanken (1989) joint test of zero alphas across N test assets
given K factors. Implemented from scratch using numpy + scipy.stats; no
linearmodels dependency."""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats as scipy_stats

__all__ = [
    "GRSResult",
    "alpha_vector",
    "grs_test",
    "max_sharpe_squared",
]


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GRSResult:
    """Container for the Gibbons-Ross-Shanken joint test output.

    Stores the F-statistic, its exact-sample p-value, per-asset alpha
    diagnostics and the squared maximum Sharpe ratio of the factor
    portfolio. The result is intentionally immutable so it can be safely
    cached or stored alongside other regression results.
    """

    statistic: float
    pvalue: float
    df_numerator: int
    df_denominator: int
    n_assets: int
    n_factors: int
    n_obs: int
    alphas: pd.Series
    alpha_tstats: pd.Series
    alpha_pvalues: pd.Series
    factor_sharpe_sq: float
    factor_names: tuple[str, ...]
    asset_names: tuple[str, ...]
    sample_start: pd.Timestamp
    sample_end: pd.Timestamp

    # ---- methods ----------------------------------------------------------

    def summary(self) -> str:
        """Return a publication-style ASCII summary of the GRS test.

        The summary reports the F-statistic, its p-value, degrees of
        freedom, the squared maximum Sharpe ratio of the factor
        portfolio, a per-asset table of alphas with t-stats and
        p-values, and a textual interpretation keyed to the standard
        1%/5%/10% significance bands.

        Returns
        -------
        str
            Multi-line ASCII summary suitable for printing.
        """
        header_lines = [
            "=" * 78,
            "Gibbons-Ross-Shanken Joint Test (H0: all alphas = 0)",
            "=" * 78,
            f"Sample           : {self.sample_start.date()} to {self.sample_end.date()}",
            f"Observations (T) : {self.n_obs}",
            f"Test assets (N)  : {self.n_assets}",
            f"Factors (K)      : {self.n_factors}  [{', '.join(self.factor_names)}]",
            "-" * 78,
            f"F-statistic      : {self.statistic:.4f}",
            f"p-value          : {self.pvalue:.4g}",
            f"df               : ({self.df_numerator}, {self.df_denominator})",
            f"Factor Sharpe^2  : {self.factor_sharpe_sq:.4f}",
            "-" * 78,
        ]

        coef_table = pd.DataFrame(
            {
                "alpha": self.alphas,
                "t-stat": self.alpha_tstats,
                "p-value": self.alpha_pvalues,
            }
        )
        table_lines = [
            "Per-asset intercepts:",
            coef_table.to_string(float_format=lambda v: f"{v:>10.4f}"),
            "-" * 78,
        ]

        if self.pvalue < 0.01:
            interpretation = (
                "The model is REJECTED -- alphas are jointly nonzero at the "
                "1% level. A factor is missing."
            )
        elif self.pvalue < 0.05:
            interpretation = "Model rejected at the 5% level."
        elif self.pvalue < 0.10:
            interpretation = "Marginal evidence against the model."
        else:
            interpretation = (
                "Failed to reject the null. The model is consistent with "
                "these test assets (but this is NOT proof of correctness)."
            )

        footer_lines = [f"Interpretation   : {interpretation}"]

        if self.n_assets > self.n_obs // 3:
            footer_lines.append(
                "WARNING          : N is large relative to T (N > T/3); GRS "
                "power is limited and the residual covariance matrix may be "
                "near-singular."
            )

        footer_lines.append("=" * 78)

        return "\n".join(header_lines + table_lines + footer_lines)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def grs_test(
    asset_excess: pd.DataFrame,
    factor_excess: pd.DataFrame,
) -> GRSResult:
    """Run the Gibbons-Ross-Shanken (1989) joint test of zero alphas.

    The GRS test asks whether the intercepts from a system of asset-by-
    asset factor regressions are jointly zero. Under conditional
    homoskedasticity and joint normality of residuals, the statistic

    .. math::

        \\mathrm{GRS} = \\frac{T - N - K}{N}
                       \\frac{1}{1 + \\mu_f' \\Omega_f^{-1} \\mu_f}
                       \\hat{\\alpha}' \\hat{\\Sigma}^{-1} \\hat{\\alpha}

    follows an :math:`F(N, T - N - K)` distribution in finite samples.
    Both ``asset_excess`` and ``factor_excess`` are assumed to be
    already in **excess-return space** (i.e. net of the risk-free
    rate); the function does not subtract anything from the inputs.

    Args
    ----
    asset_excess : pandas.DataFrame
        Excess returns of the N test assets, indexed by date with one
        column per asset.
    factor_excess : pandas.DataFrame
        Excess returns of the K factors, indexed consistently with
        ``asset_excess``.

    Returns
    -------
    GRSResult
        Frozen dataclass with the F-statistic, p-value, degrees of
        freedom, per-asset alpha vector / t-stats / p-values, the
        squared maximum Sharpe of the factor portfolio, and sample
        metadata.

    Raises
    ------
    ValueError
        If the inner-aligned sample has fewer than ``N + K + 2``
        observations or if ``N >= T - K`` (i.e. the F-distribution
        denominator degrees of freedom would be non-positive).

    Warns
    -----
    UserWarning
        If ``N > T / 3`` (limited power, near-singular Sigma) or if
        the residual covariance matrix is numerically singular and a
        pseudo-inverse is used.

    Example
    -------
    >>> result = grs_test(industry_excess_returns, ff_factors)
    >>> result.statistic, result.pvalue
    (1.873, 0.0421)
    >>> print(result.summary())
    """
    assets = asset_excess.copy()
    factors = factor_excess.copy()

    # Inner-align both frames on their indices (align_inner expects Series y;
    # here y is a DataFrame, so we join directly).
    combined = pd.concat([assets, factors], axis=1, join="inner").dropna()
    if combined.empty:
        raise ValueError("Inner-aligned sample is empty after dropping NaN rows.")
    assets = combined.iloc[:, : assets.shape[1]]
    factors = combined.iloc[:, assets.shape[1] :]

    T, N = assets.shape
    K = factors.shape[1]

    if T < N + K + 2:
        raise ValueError(
            f"Sample too small: T={T} observations for N={N} assets and "
            f"K={K} factors; need at least T >= N + K + 2."
        )
    if N >= T - K:
        raise ValueError(
            f"Need T - K > N for the F-distribution to be defined (got T={T}, N={N}, K={K})."
        )
    if N > T // 3:
        warnings.warn(
            f"N={N} > T/3={T // 3}; GRS power is limited and Sigma_hat may be near-singular.",
            stacklevel=2,
        )

    asset_names = tuple(assets.columns)
    factor_names = tuple(factors.columns)

    X = sm.add_constant(factors.values, has_constant="add")
    alphas: list[float] = []
    alpha_tstats: list[float] = []
    alpha_pvalues: list[float] = []
    residuals_list: list[np.ndarray] = []
    for asset_name in asset_names:
        res = sm.OLS(assets[asset_name].values, X).fit()
        alphas.append(float(res.params[0]))
        alpha_tstats.append(float(res.tvalues[0]))
        alpha_pvalues.append(float(res.pvalues[0]))
        residuals_list.append(np.asarray(res.resid))

    alpha_vec = np.asarray(alphas, dtype=float)
    E = np.column_stack(residuals_list)
    # Residual covariance under the canonical GRS convention (Gibbons-Ross-
    # Shanken 1989; Cochrane 2005 eq. 12.4): the MLE estimator Σ = (1/T) E'E.
    # Using the unbiased OLS denominator (T - K - 1) here would scale the
    # F-statistic by T / (T - K - 1) and produce systematically inflated
    # p-values (the test under-rejects).
    Sigma = E.T @ E / T

    mu_f = factors.mean().values
    Omega_f = factors.cov().values
    try:
        Omega_inv = np.linalg.inv(Omega_f)
    except np.linalg.LinAlgError:
        Omega_inv = np.linalg.pinv(Omega_f)
        warnings.warn(
            "Factor covariance matrix is singular; using pseudo-inverse.",
            stacklevel=2,
        )
    sr_sq = float(mu_f @ Omega_inv @ mu_f)

    try:
        Sigma_inv = np.linalg.inv(Sigma)
    except np.linalg.LinAlgError:
        Sigma_inv = np.linalg.pinv(Sigma)
        warnings.warn(
            "Residual covariance matrix is singular; using pseudo-inverse.",
            stacklevel=2,
        )

    grs = ((T - N - K) / N) * (1.0 / (1.0 + sr_sq)) * float(alpha_vec @ Sigma_inv @ alpha_vec)
    df_num = N
    df_den = T - N - K
    pvalue = float(scipy_stats.f.sf(grs, df_num, df_den))

    alphas_series = pd.Series(alpha_vec, index=list(asset_names), name="alpha")
    tstats_series = pd.Series(alpha_tstats, index=list(asset_names), name="t-stat")
    pvalues_series = pd.Series(alpha_pvalues, index=list(asset_names), name="p-value")

    return GRSResult(
        statistic=float(grs),
        pvalue=pvalue,
        df_numerator=int(df_num),
        df_denominator=int(df_den),
        n_assets=int(N),
        n_factors=int(K),
        n_obs=int(T),
        alphas=alphas_series,
        alpha_tstats=tstats_series,
        alpha_pvalues=pvalues_series,
        factor_sharpe_sq=sr_sq,
        factor_names=factor_names,
        asset_names=asset_names,
        sample_start=pd.Timestamp(assets.index.min()),
        sample_end=pd.Timestamp(assets.index.max()),
    )


def alpha_vector(
    asset_excess: pd.DataFrame,
    factor_excess: pd.DataFrame,
) -> pd.Series:
    """Return the N-vector of OLS intercepts (alphas) per test asset.

    Convenience wrapper around the per-asset regressions that
    :func:`grs_test` runs internally; useful when only the alpha
    estimates are required (e.g. for plotting cross-sectional
    dispersion).

    Args
    ----
    asset_excess : pandas.DataFrame
        Excess returns of the N test assets.
    factor_excess : pandas.DataFrame
        Excess returns of the K factors.

    Returns
    -------
    pandas.Series
        Series of length N, indexed by asset name, containing the
        per-asset intercept from ``r_i = alpha_i + beta_i' f + e_i``.

    Raises
    ------
    ValueError
        If the inner-aligned sample is empty.

    Example
    -------
    >>> alpha_vector(industry_excess_returns, ff_factors)
    Food     0.0021
    Beer    -0.0009
    Smoke    0.0034
    Name: alpha, dtype: float64
    """
    assets = asset_excess.copy()
    factors = factor_excess.copy()
    combined = pd.concat([assets, factors], axis=1, join="inner").dropna()
    if combined.empty:
        raise ValueError("Inner-aligned sample is empty after dropping NaN rows.")
    assets = combined.iloc[:, : assets.shape[1]]
    factors = combined.iloc[:, assets.shape[1] :]

    X = sm.add_constant(factors.values, has_constant="add")
    alphas: list[float] = []
    for asset_name in assets.columns:
        res = sm.OLS(assets[asset_name].values, X).fit()
        alphas.append(float(res.params[0]))

    return pd.Series(alphas, index=list(assets.columns), name="alpha")


def max_sharpe_squared(factor_excess: pd.DataFrame) -> float:
    """Return the squared maximum Sharpe ratio of the factor portfolio.

    Computed as :math:`\\mu_f' \\Omega_f^{-1} \\mu_f`, where
    :math:`\\mu_f` is the vector of factor means and
    :math:`\\Omega_f` is the factor covariance matrix. This is the
    quantity that appears in the GRS scaling factor and is also the
    squared Sharpe ratio of the (ex-post) tangency portfolio built
    from the factors.

    Args
    ----
    factor_excess : pandas.DataFrame
        Excess returns of the K factors.

    Returns
    -------
    float
        Squared maximum Sharpe ratio :math:`\\mu_f' \\Omega_f^{-1} \\mu_f`.

    Raises
    ------
    ValueError
        If ``factor_excess`` is empty after dropping NaN rows.

    Warns
    -----
    UserWarning
        If the factor covariance matrix is singular; the
        pseudo-inverse is used in that case.

    Example
    -------
    >>> max_sharpe_squared(ff_factors)
    0.0421
    """
    factors = factor_excess.dropna()
    if factors.empty:
        raise ValueError("`factor_excess` is empty after dropping NaN rows.")

    mu = factors.mean().values
    Omega = factors.cov().values
    try:
        Omega_inv = np.linalg.inv(Omega)
    except np.linalg.LinAlgError:
        Omega_inv = np.linalg.pinv(Omega)
        warnings.warn(
            "Factor covariance matrix is singular; using pseudo-inverse.",
            stacklevel=2,
        )
    return float(mu @ Omega_inv @ mu)
